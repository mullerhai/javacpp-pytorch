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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

/** Runtime budget configuration for the engine. */
public final class EngineConfig {

    public final int maxNumSeqs;
    public final int maxNumBatchedTokens;
    public final int blockSize;
    public final int maxBlocks;
    public final String device;
    public final int numLayers;
    public final int numHeads;
    public final int headDim;
    public final int vocabSize;

    /**
     * Chunked prefill 的 chunk 大小（token 数）。
     *
     * <p>&le; 0 表示关闭分块 prefill（整个 prompt 一次 prefill）。
     * &gt; 0 时长 prompt 会被切成多块，与其他请求交错执行，
     * 既控制显存峰值，又避免单个长请求饿死整个 batch。</p>
     */
    public final int chunkedPrefillSize;

    /** 是否启用前缀缓存（跨请求复用 KV）。 */
    public final boolean enablePrefixCaching;

    /** 前缀缓存的最大条目数（0 = 不限制）。 */
    public final int maxPrefixCacheEntries;

    /** KV Cache 物理块总数（分页 KV 的容量上限）。 */
    public final int numKvBlocks;

    /** 每个 KV 块容纳的 token 数。 */
    public final int kvBlockSize;

    /**
     * 前缀缓存感知重排的<b>窗口大小</b>（0 = 关闭）。
     *
     * <p>对齐上游 vLLM v1 的 {@code cache_aware_window}。只在这个窗口内重排等待队列，
     * 保证调度开销与队列总长无关（$O(w \log w)$ 而非 $O(n \log n)$）。</p>
     */
    public final int cacheAwareWindow;

    /**
     * 触发「缓存感知重排」的<b>KV 使用率阈值</b>（0~1）。
     *
     * <p>对齐上游 vLLM v1 的 {@code cache_aware_threshold}：
     * 只有当 KV 池使用率超过这个阈值时，才值得为了提高命中率而打乱队列顺序。
     * 池子空的时候重排没有意义（不会命中任何东西），反而破坏了 FCFS 公平性。</p>
     */
    public final double cacheAwareThreshold;

    /**
     * 长 prefill 阈值（token 数，0 = 关闭）。
     *
     * <p>对齐上游 vLLM v1 的 {@code long_prefill_token_threshold}：
     * 超过这个长度的 prefill 会「让出」预算给其它请求，避免长请求独占预算、
     * 把短请求全部饿死。</p>
     */
    public final int longPrefillTokenThreshold;

    /**
     * 等待队列的<b>硬上限</b>（请求数，&le; 0 = 不限制）。
     *
     * <p><b>企业级背压</b>：调度器内部不可能让等待队列无限增长 ——
     * 百万并发下每个请求都持有 prompt token 数组，几万个就能把堆打爆。
     * 超过上限时 {@link org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler#add}
     * 会抛 {@link SchedulerOverloadedException}，由上层（HTTP 网关 / 准入控制器）
     * 转换成 HTTP 429 / 排队等待，从而形成<b>闭环背压</b>。</p>
     *
     * <p>对齐上游 vLLM 的做法：vLLM v1 的 EngineCore 内部也是靠
     * {@code AsyncLLM} 的请求队列 + API server 的连接数限制来做背压，
     * 超出则返回 429。本实现把这个能力下沉到调度器，
     * 让「直接用 Java API 调引擎」的场景同样受保护。</p>
     */
    public final int maxWaitingRequests;

    /**
     * KV cache 的 dtype（{@code "float32"} / {@code "bfloat16"} / {@code "float16"}）。
     *
     * <p>★ 必须与模型权重 dtype 一致 ★
     *
     * <p>默认 {@code float32} 对 bf16 模型会炸：
     * {@code expected m1 and m2 to have the same dtype, but got: c10::BFloat16 != float}
     * —— 模型算出的是 bf16 的 K/V，写进 float32 的 cache 时 dtype 不匹配。
     * 而且 float32 cache 让显存占用翻倍。</p>
     */
    public final String kvDtype;

    private EngineConfig(Builder b) {
        this.maxNumSeqs = b.maxNumSeqs;
        this.maxNumBatchedTokens = b.maxNumBatchedTokens;
        this.blockSize = b.blockSize;
        this.maxBlocks = b.maxBlocks;
        this.device = b.device;
        this.numLayers = b.numLayers;
        this.numHeads = b.numHeads;
        this.headDim = b.headDim;
        this.vocabSize = b.vocabSize;
        this.chunkedPrefillSize = b.chunkedPrefillSize;
        this.enablePrefixCaching = b.enablePrefixCaching;
        this.maxPrefixCacheEntries = b.maxPrefixCacheEntries;
        this.numKvBlocks = b.numKvBlocks;
        this.kvBlockSize = b.kvBlockSize;
        this.cacheAwareWindow = b.cacheAwareWindow;
        this.cacheAwareThreshold = b.cacheAwareThreshold;
        this.longPrefillTokenThreshold = b.longPrefillTokenThreshold;
        this.maxWaitingRequests = b.maxWaitingRequests;
        this.kvDtype = b.kvDtype;
    }

    public static Builder builder() { return new Builder(); }

    public static Builder fromPretrainedConfig(
            PretrainedConfig cfg) {
        return builder()
                .numLayers(cfg.numHiddenLayers())
                .numHeads(cfg.numAttentionHeads())
                .headDim(cfg.headDim())
                .vocabSize(cfg.vocabSize());
    }

    /** CPU-friendly defaults. */
    public static EngineConfig cpuDefault() {
        return builder()
                .maxNumSeqs(8)
                .maxNumBatchedTokens(512)
                .blockSize(32)
                .maxBlocks(256)
                .device("cpu")
                .build();
    }

    public Builder toBuilder() {
        return builder()
                .maxNumSeqs(maxNumSeqs)
                .maxNumBatchedTokens(maxNumBatchedTokens)
                .blockSize(blockSize)
                .maxBlocks(maxBlocks)
                .device(device)
                .numLayers(numLayers)
                .numHeads(numHeads)
                .headDim(headDim)
                .vocabSize(vocabSize)
                .chunkedPrefillSize(chunkedPrefillSize)
                .enablePrefixCaching(enablePrefixCaching)
                .maxPrefixCacheEntries(maxPrefixCacheEntries)
                .cacheAwareWindow(cacheAwareWindow)
                .cacheAwareThreshold(cacheAwareThreshold)
                .longPrefillTokenThreshold(longPrefillTokenThreshold)
                .maxWaitingRequests(maxWaitingRequests)
                .kvDtype(kvDtype);
    }

    @Override
    public String toString() {
        return "EngineConfig{seqs=" + maxNumSeqs + ", batchTokens=" + maxNumBatchedTokens
                + ", block=" + blockSize + ", blocks=" + maxBlocks
                + ", chunkPrefill=" + chunkedPrefillSize
                + ", prefixCache=" + enablePrefixCaching
                + ", cacheAwareWindow=" + cacheAwareWindow
                + ", longPrefillThreshold=" + longPrefillTokenThreshold
                + ", maxWaiting=" + maxWaitingRequests
                + ", device=" + device + "}";
    }

    public static final class Builder {
        private int maxNumSeqs = 8;
        private int maxNumBatchedTokens = 512;
        private int blockSize = 32;
        private int maxBlocks = 256;
        private String device = "cpu";
        private int numLayers = 0;
        private int numHeads = 0;
        private int headDim = 0;
        private int vocabSize = 0;
        private int chunkedPrefillSize = 0;
        private boolean enablePrefixCaching = true;
        private int maxPrefixCacheEntries = 0;
        private int numKvBlocks = 4096;
        private int kvBlockSize = 16;
        private int cacheAwareWindow = 0;
        private double cacheAwareThreshold = 0.5;
        private int longPrefillTokenThreshold = 0;
        private int maxWaitingRequests = 0;
        private String kvDtype = "float32";

        public Builder numKvBlocks(int v) { this.numKvBlocks = v; return this; }
        public Builder kvBlockSize(int v) { this.kvBlockSize = v; return this; }

        /** 前缀缓存感知重排的窗口大小（0 = 关闭）。 */
        public Builder cacheAwareWindow(int v) { this.cacheAwareWindow = v; return this; }
        /** 触发重排的 KV 使用率阈值（0~1）。 */
        public Builder cacheAwareThreshold(double v) { this.cacheAwareThreshold = v; return this; }
        /** 长 prefill 阈值（0 = 关闭）。 */
        public Builder longPrefillTokenThreshold(int v) {
            this.longPrefillTokenThreshold = v; return this;
        }
        /** 等待队列上限（&le; 0 = 不限制）；用于背压，防止队列无限增长打爆内存。 */
        public Builder maxWaitingRequests(int v) {
            this.maxWaitingRequests = v; return this;
        }

        /**
         * KV cache 的 dtype（{@code "float32"} / {@code "bfloat16"} / {@code "float16"}）。
         *
         * <p>必须与模型权重 dtype 一致，否则 append 时报
         * {@code expected m1 and m2 to have the same dtype}。</p>
         */
        public Builder kvDtype(String v) {
            this.kvDtype = v == null || v.isEmpty() ? "float32" : v;
            return this;
        }

        public Builder maxNumSeqs(int v) { this.maxNumSeqs = v; return this; }
        public Builder maxNumBatchedTokens(int v) { this.maxNumBatchedTokens = v; return this; }
        public Builder blockSize(int v) { this.blockSize = v; return this; }
        public Builder maxBlocks(int v) { this.maxBlocks = v; return this; }
        public Builder device(String v) { this.device = v == null ? "cpu" : v; return this; }
        public Builder numLayers(int v) { this.numLayers = v; return this; }
        public Builder numHeads(int v) { this.numHeads = v; return this; }
        public Builder headDim(int v) { this.headDim = v; return this; }
        public Builder vocabSize(int v) { this.vocabSize = v; return this; }

        /** 分块 prefill 的 chunk 大小；&le; 0 关闭。 */
        public Builder chunkedPrefillSize(int v) { this.chunkedPrefillSize = v; return this; }
        public Builder enablePrefixCaching(boolean v) { this.enablePrefixCaching = v; return this; }
        public Builder maxPrefixCacheEntries(int v) { this.maxPrefixCacheEntries = v; return this; }

        public EngineConfig build() {
            if (maxNumSeqs <= 0) throw new IllegalArgumentException("maxNumSeqs must be > 0");
            if (maxNumBatchedTokens <= 0) throw new IllegalArgumentException("maxNumBatchedTokens must be > 0");
            if (chunkedPrefillSize < 0) throw new IllegalArgumentException("chunkedPrefillSize must be >= 0");
            if (chunkedPrefillSize > 0 && chunkedPrefillSize > maxNumBatchedTokens) {
                throw new IllegalArgumentException(
                        "chunkedPrefillSize (" + chunkedPrefillSize
                        + ") must not exceed maxNumBatchedTokens (" + maxNumBatchedTokens + ")");
            }
            if (cacheAwareWindow < 0) throw new IllegalArgumentException("cacheAwareWindow must be >= 0");
            if (cacheAwareThreshold < 0 || cacheAwareThreshold > 1) {
                throw new IllegalArgumentException("cacheAwareThreshold 必须在 [0, 1] 范围内");
            }
            if (longPrefillTokenThreshold < 0) {
                throw new IllegalArgumentException("longPrefillTokenThreshold must be >= 0");
            }
            if (maxWaitingRequests < 0) {
                throw new IllegalArgumentException("maxWaitingRequests must be >= 0");
            }
            return new EngineConfig(this);
        }
    }
}
