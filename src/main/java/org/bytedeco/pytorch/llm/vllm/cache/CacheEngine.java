/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.cache;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.kvcache.PagedKvCache;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.Sequence;

/**
 * Thin adapter: wires engine sequences ↔ {@link PagedKvCache}.
 *
 * <p>Per-layer K/V shape is {@code [numHeads, headDim]} per token.
 * The cache stores them as {@code [2, blockSize, numHeads, headDim]} blocks.
 */
public final class CacheEngine implements AutoCloseable {

    private final PagedKvCache cache;
    private final int numLayers;
    private final int numHeads;
    private final int headDim;
    private final int blockSize;
    private final int maxBlocks;
    private final EngineConfig config;
    private volatile boolean closed;

    // Performance metrics
    private long totalCreateSequenceTimeMs;
    private long totalAppendTimeMs;
    private long totalGatherTimeMs;
    private long totalReleaseTimeMs;
    private int sequencesCreated;
    private int sequencesReleased;
    private int tokensAppended;
    private int tokensGathered;

    public CacheEngine(EngineConfig config) {
        this.config = config;
        this.numLayers = config.numLayers;
        this.numHeads = config.numHeads;
        this.headDim = config.headDim;
        this.blockSize = config.blockSize;
        this.maxBlocks = config.maxBlocks;

        // ★ 设备解析：cuda / mps / cpu ★
        //
        // 只有 cuda 走 "cuda:0"；mps 用裸 "mps"（MPS 不接受索引后缀，
        // 写 "mps:0" 会报 "invalid device 0"）。
        Device dev = null;
        String cfgDev = config.device == null ? "" : config.device.toLowerCase(java.util.Locale.ROOT);
        if (cfgDev.startsWith("cuda")) {
            dev = new Device("cuda:0");
        } else if (cfgDev.startsWith("mps")) {
            dev = new Device(torch.kMPS());
        }
        // ★ KV cache 的 dtype 必须与模型一致 ★
        //   bf16 模型 + float32 cache → append 时报
        //   "expected m1 and m2 to have the same dtype, but got: c10::BFloat16 != float"
        //   且显存占用翻倍。
        this.cache = new PagedKvCache(numLayers, numHeads, headDim, blockSize, maxBlocks,
                kvOptions(dev));
        if (System.getProperty("pytorch.debugKv") != null) {
            System.err.println("[KVOPTS] kvDtype=" + config.kvDtype
                    + " blockOptions=" + cache.blockOptions());
        }
    }

    /**
     * 把 {@link EngineConfig#kvDtype} 翻译成 {@link org.bytedeco.pytorch.TensorOptions}。
     */
    private org.bytedeco.pytorch.TensorOptions kvOptions(Device dev) {
        org.bytedeco.pytorch.global.torch.ScalarType st;
        String d = config.kvDtype == null ? "float32"
                : config.kvDtype.toLowerCase(java.util.Locale.ROOT);
        switch (d) {
            case "bfloat16": case "bf16":
                st = org.bytedeco.pytorch.global.torch.ScalarType.BFloat16; break;
            case "float16": case "half": case "fp16":
                st = org.bytedeco.pytorch.global.torch.ScalarType.Half; break;
            case "float64": case "double":
                st = org.bytedeco.pytorch.global.torch.ScalarType.Double; break;
            default:
                st = org.bytedeco.pytorch.global.torch.ScalarType.Float; break;
        }
        // ★★★ 关键：必须用 `new TensorOptions(ScalarType)` 构造 ★★★
        //
        //   `new TensorOptions(new ScalarTypeOptional(st))` 会**静默降级**到
        //   `TensorOptions(Pointer)` 构造器 —— JavaCPP 把它当成裸指针，
        //   把 std::optional<c10::ScalarType> 的内存当成 TensorOptions 结构体
        //   来解释。结果：has_dtype()==false，dtype 根本没设上，
        //   torch.zeros() 全部退化成 **float32**。
        //
        //   于是 bf16 模型 + "bf16" 的 KV cache 实际是 float32，
        //   写回 / gather 出来的 pastK 是 Float，跟 bf16 的 q 相乘就报
        //   "expected m1 and m2 to have the same dtype,
        //    but got: c10::BFloat16 != float"。
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(st);
        if (dev != null) {
            opts = opts.device(new org.bytedeco.pytorch.DeviceOptional(dev));
        }
        if (!opts.has_dtype()) {
            throw new IllegalStateException(
                    "KV cache dtype 未生效（kvDtype=" + config.kvDtype + "）");
        }
        return opts;
    }

    public PagedKvCache cache() { return cache; }
    public int numLayers() { return numLayers; }
    public int numHeads() { return numHeads; }
    public int headDim() { return headDim; }
    public int blockSize() { return blockSize; }
    public int freeBlocks() { return cache.freeBlocks(); }
    public int liveSequences() { return cache.liveSequences(); }

    /** Create a cache entry for a newly-scheduled sequence. */
    public long createSequence(Sequence seq) {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        long start = System.currentTimeMillis();
        long id = cache.createSequence();
        seq.setCacheSeqId(id);
        totalCreateSequenceTimeMs += System.currentTimeMillis() - start;
        sequencesCreated++;
        return id;
    }

    /**
     * 创建一个独立的 cache 条目（不绑定到某个 Sequence）。
     *
     * <p>用于投机解码的 draft 模型 —— 它需要自己的 KV cache，
     * 与 target 的完全隔离。</p>
     */
    public long createSequence() {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        long start = System.currentTimeMillis();
        long id = cache.createSequence();
        totalCreateSequenceTimeMs += System.currentTimeMillis() - start;
        sequencesCreated++;
        return id;
    }

    /**
     * Append K/V tensors for one new token across all layers.
     * kLayers[i] / vLayers[i] each shape {@code [numHeads, headDim]}.
     */
    public void append(long seqId, int tokenId, Tensor[] kLayers, Tensor[] vLayers) {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        long start = System.currentTimeMillis();
        cache.append(seqId, tokenId, kLayers, vLayers);
        totalAppendTimeMs += System.currentTimeMillis() - start;
        tokensAppended++;
    }

    /** Gather full K/V for a sequence at a given layer. Returns [K, V] each [T, numHeads, headDim]. */
    public Tensor[] gather(long seqId, int layer) {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        long start = System.currentTimeMillis();
        Tensor[] result = cache.gather(seqId, layer);
        totalGatherTimeMs += System.currentTimeMillis() - start;
        tokensGathered++;
        return result;
    }

    /**
     * 序列当前已缓存的 token 数。
     *
     * <p>批处理时用于确定每行的历史长度（变长 batch）。</p>
     */
    public int sequenceLength(long seqId) {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        return cache.sequenceLength(seqId);
    }

    /** Release a sequence and return its blocks to the pool. */
    public void releaseSequence(Sequence seq) {
        if (closed) return;
        long start = System.currentTimeMillis();
        if (seq.cacheSeqId() < 0) return;
        cache.releaseSequence(seq.cacheSeqId());
        seq.setCacheSeqId(-1);
        totalReleaseTimeMs += System.currentTimeMillis() - start;
        sequencesReleased++;
    }

    /** Fork a cache entry (prefix sharing). */
    public long fork(long srcSeqId) {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        return cache.fork(srcSeqId);
    }

    /**
     * 回滚序列到指定长度（投机解码用）。
     *
     * <p>投机解码中 draft 提出的候选 token 被拒绝后，其 KV 是无效的，
     * 必须回滚，否则下一次 forward 会基于错误的历史计算。</p>
     */
    public void truncate(long seqId, int newLength) {
        if (closed) throw new IllegalStateException("CacheEngine closed");
        cache.truncate(seqId, newLength);
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        cache.close();
        System.out.printf(
                "[CacheEngine] Closed: sequences=%d/%d, tokens=%d/%d, " +
                "times(create=%.2fs, append=%.2fs, gather=%.2fs, release=%.2fs)%n",
                sequencesCreated, sequencesReleased,
                tokensAppended, tokensGathered,
                totalCreateSequenceTimeMs / 1000.0,
                totalAppendTimeMs / 1000.0,
                totalGatherTimeMs / 1000.0,
                totalReleaseTimeMs / 1000.0);
    }

    public boolean isClosed() { return closed; }

    /**
     * Cache performance statistics.
     */
    public CacheStats getStats() {
        return new CacheStats(
                sequencesCreated, sequencesReleased,
                tokensAppended, tokensGathered,
                totalCreateSequenceTimeMs,
                totalAppendTimeMs,
                totalGatherTimeMs,
                totalReleaseTimeMs,
                cache.allocCount.longValue(),
                cache.evictCount.longValue(),
                cache.cowCount.longValue(),
                cache.prefixHitTokens.longValue()
        );
    }

    /**
     * Cache performance statistics.
     */
    public static final class CacheStats {
        public final int sequencesCreated;
        public final int sequencesReleased;
        public final int tokensAppended;
        public final int tokensGathered;
        public final long createSequenceTimeMs;
        public final long appendTimeMs;
        public final long gatherTimeMs;
        public final long releaseTimeMs;
        public final long blocksAllocated;
        public final long blocksEvicted;
        public final long cowCount;
        public final long prefixHitTokens;

        public CacheStats(int sequencesCreated, int sequencesReleased,
                        int tokensAppended, int tokensGathered,
                        long createSequenceTimeMs, long appendTimeMs,
                        long gatherTimeMs, long releaseTimeMs,
                        long blocksAllocated, long blocksEvicted,
                        long cowCount, long prefixHitTokens) {
            this.sequencesCreated = sequencesCreated;
            this.sequencesReleased = sequencesReleased;
            this.tokensAppended = tokensAppended;
            this.tokensGathered = tokensGathered;
            this.createSequenceTimeMs = createSequenceTimeMs;
            this.appendTimeMs = appendTimeMs;
            this.gatherTimeMs = gatherTimeMs;
            this.releaseTimeMs = releaseTimeMs;
            this.blocksAllocated = blocksAllocated;
            this.blocksEvicted = blocksEvicted;
            this.cowCount = cowCount;
            this.prefixHitTokens = prefixHitTokens;
        }

        public double avgAppendTimeMs() {
            return tokensAppended > 0 ? (double) appendTimeMs / tokensAppended : 0;
        }

        public double avgGatherTimeMs() {
            return tokensGathered > 0 ? (double) gatherTimeMs / tokensGathered : 0;
        }

        @Override
        public String toString() {
            return String.format(
                    "CacheStats{seqs=%d/%d, tokens=%d/%d, " +
                    "times(append=%.2fms, gather=%.2fms), " +
                    "alloc=%d, evict=%d, cow=%d, prefixHits=%d",
                    sequencesCreated, sequencesReleased,
                    tokensAppended, tokensGathered,
                    avgAppendTimeMs(), avgGatherTimeMs(),
                    blocksAllocated, blocksEvicted, cowCount, prefixHitTokens);
        }
    }

    /** Number of blocks needed for a given sequence length (rough upper bound). */
    public int blocksForTokens(int tokens) {
        return (tokens + blockSize - 1) / blockSize;
    }

    public EngineConfig config() { return config; }

    public String stats() {
        return String.format("Cache{kv=%d/%d blocks free, live=%d seqs}",
                freeBlocks(), maxBlocks, liveSequences());
    }
}
