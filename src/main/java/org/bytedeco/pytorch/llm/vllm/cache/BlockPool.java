/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.cache;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * <b>KV Cache 块池 + 前缀缓存（Prefix Cache）</b>。
 *
 * <p>对齐 vLLM v1 的 {@code vllm/v1/core/block_pool.py} 语义，
 * 这是支撑「百万并发 + 千 token/s 吞吐」的两个关键机制：</p>
 *
 * <ol>
 *   <li><b>分块存储</b>：KV Cache 切成固定大小（默认 16 token）的 block，
 *       每个 block 存进「物理页」，请求只持有「逻辑块 → 物理页」的映射。
 *       这样显存按需分配、无碎片。</li>
 *   <li><b>前缀缓存复用</b>：对 block 内容做<b>前缀哈希</b>（chain hash），
 *       相同前缀的请求直接复用已算好的 KV，<b>零 prefill</b>。
 *       多轮对话、few-shot、系统提示词都能命中。</li>
 *   <li><b>LRU 驱逐</b>：显存不足时按「最近最少使用」淘汰缓存块。</li>
 *   <li><b>Copy-On-Write</b>：共享块在被写入前不可写（{@link #isBlockWritable}），
 *       触发时先复制一份私有的。</li>
 * </ol>
 *
 * <h2>前缀哈希算法（与 vLLM 一致）</h2>
 * <pre>
 *   hash(block_0)             = sha256(parent_hash || block_tokens)
 *   hash(block_1)             = sha256(hash(block_0) || block_tokens)
 *   ...
 * </pre>
 * <p>「链式哈希」保证：只有当<b>整条前缀完全一致</b>时哈希才相同，
 * 因此不会出现「前缀部分相同但被误判为完全命中」的错误复用。</p>
 *
 * <h2>线程安全</h2>
 * <p>本类使用 {@link ReentrantLock} 做粗粒度同步。所有公开方法都是线程安全的，
 * 可以被「调度线程 + 多个 HTTP 工作线程」并发调用。</p>
 */
public final class BlockPool implements AutoCloseable {

    /** 单个 block 容纳的 token 数。 */
    public static final int DEFAULT_BLOCK_SIZE = 16;

    /** KV Cache 块。 */
    public static final class KVCacheBlock {
        final int blockId;
        /** 内容哈希（链式前缀哈希）。 */
        long contentHash;
        /** 该块缓存了多少 token（最后一个块可能不满）。 */
        int numTokens;
        /** 引用计数：>1 表示被多个请求共享（copy-on-write）。 */
        int refCount;
        /** 最后一次被使用的时间戳（纳秒），用于 LRU。 */
        long lastAccess;
        /** 是否已缓存完整内容（可被复用）。 */
        boolean cached;
        /** 前一块的哈希（用于验证链完整性）。 */
        long parentHash;
        /** 块所属的分组（多模态 / 不同层等）。 */
        int groupId;

        KVCacheBlock(int blockId) {
            this.blockId = blockId;
        }

        public int blockId() { return blockId; }
        public long contentHash() { return contentHash; }
        public int numTokens() { return numTokens; }
        public int refCount() { return refCount; }
        public boolean isCached() { return cached; }
        public int groupId() { return groupId; }

        @Override
        public String toString() {
            return "Block#" + blockId + "{hash=" + Long.toHexString(contentHash)
                    + ", tokens=" + numTokens + ", refs=" + refCount
                    + (cached ? ", cached" : "") + "}";
        }
    }

    /** 缓存池的统计信息。 */
    public static final class BlockPoolMetrics {
        private long hits;
        private long misses;
        private long evictions;
        private long allocations;
        private long frees;

        public long hits() { return hits; }
        public long misses() { return misses; }
        public long evictions() { return evictions; }
        public long allocations() { return allocations; }
        public long frees() { return frees; }
        public double hitRate() {
            long total = hits + misses;
            return total == 0 ? 0.0 : (double) hits / total;
        }
        public long cachedBlocks() { return cachedBlocks; }
        private long cachedBlocks;

        @Override
        public String toString() {
            return String.format(
                "命中=%d 未命中=%d 命中率=%.2f%% 淘汰=%d 分配=%d 释放=%d 已缓存块=%d",
                hits, misses, hitRate() * 100, evictions, allocations, frees, cachedBlocks);
        }
    }

    /** 缓存命中结果。 */
    public static final class CacheHit {
        /** 命中的块（按顺序）。 */
        public final List<KVCacheBlock> blocks;
        /** 命中的 token 数。 */
        public final int numTokens;
        /** 部分命中（最后一个块可能不完整）。 */
        public final boolean partial;

        CacheHit(List<KVCacheBlock> blocks, int numTokens, boolean partial) {
            this.blocks = blocks;
            this.numTokens = numTokens;
            this.partial = partial;
        }

        public boolean isFull() { return !partial; }
        public int size() { return blocks.size(); }
    }

    /**
     * <b>块事件</b> —— 对齐上游 vLLM v1 的 {@code KVCacheEvent}。
     *
     * <p>上游用事件流把「块被缓存 / 被移除 / 被命中」广播给
     * KV Offloader、指标系统、Prometheus 导出器等订阅者。</p>
     */
    public enum BlockEventType {
        /** 块被缓存（可用于后续复用）。 */
        CACHED,
        /** 块被命中（被某个请求复用）。 */
        HIT,
        /** 块从缓存中移除（被驱逐或被重置）。 */
        REMOVED,
        /** 块被分配。 */
        ALLOCATED,
        /** 块被释放。 */
        FREED
    }

    /** 块事件。 */
    public static final class BlockEvent {
        public final BlockEventType type;
        public final int blockId;
        public final long contentHash;
        public final int numTokens;
        public final int groupId;

        public BlockEvent(BlockEventType type, int blockId, long contentHash,
                          int numTokens, int groupId) {
            this.type = type;
            this.blockId = blockId;
            this.contentHash = contentHash;
            this.numTokens = numTokens;
            this.groupId = groupId;
        }

        @Override
        public String toString() {
            return String.format("块事件{%s block=%d hash=%s tokens=%d group=%d}",
                    type, blockId, Long.toHexString(contentHash), numTokens, groupId);
        }
    }

    private final int blockSize;
    private final int numBlocks;
    private final int groupId;

    /** 全部物理块。 */
    private final List<KVCacheBlock> allBlocks = new ArrayList<>();
    /** 空闲块（LRU 顺序：末尾最久未用）。 */
    private final java.util.ArrayDeque<KVCacheBlock> freeQueue = new java.util.ArrayDeque<>();
    /** 内容哈希 → 块。 */
    private final Map<Long, KVCacheBlock> hashToBlock = new HashMap<>();
    /** 被引用（不可回收）的块。 */
    private final java.util.Set<KVCacheBlock> pinned = new java.util.LinkedHashSet<>();
    /** 回收队列（LRU 淘汰）。 */
    private final java.util.ArrayDeque<KVCacheBlock> evictQueue = new java.util.ArrayDeque<>();
    /** 块事件队列（供订阅者消费）。 */
    private final java.util.ArrayDeque<BlockEvent> eventQueue = new java.util.ArrayDeque<>();

    private final ReentrantLock lock = new ReentrantLock();
    private final AtomicLong clock = new AtomicLong();
    private final BlockPoolMetrics metrics = new BlockPoolMetrics();
    /** KV Cache 驻留指标采集器（上游 kv_cache_metrics.py）。 */
    private final KVCacheMetricsCollector metricsCollector = new KVCacheMetricsCollector();
    private boolean closed;

    /** 构造块池。 */
    public BlockPool(int numBlocks) {
        this(numBlocks, DEFAULT_BLOCK_SIZE, 0);
    }

    /**
     * 构造块池。
     *
     * @param numBlocks  物理块总数（决定 KV Cache 显存上限）
     * @param blockSize  每块 token 数
     * @param groupId    分组 id（多模态 / 多层场景区分缓存域）
     */
    public BlockPool(int numBlocks, int blockSize, int groupId) {
        if (numBlocks <= 0) throw new IllegalArgumentException("numBlocks 必须为正");
        if (blockSize <= 0) throw new IllegalArgumentException("blockSize 必须为正");
        this.numBlocks = numBlocks;
        this.blockSize = blockSize;
        this.groupId = groupId;
        for (int i = 0; i < numBlocks; i++) {
            KVCacheBlock b = new KVCacheBlock(i);
            b.groupId = groupId;
            allBlocks.add(b);
            freeQueue.addLast(b);
        }
    }

    public int numBlocks() { return numBlocks; }
    public int blockSize() { return blockSize; }
    public int numFreeBlocks() {
        lock.lock();
        try { return freeQueue.size(); } finally { lock.unlock(); }
    }
    public double usage() {
        lock.lock();
        try { return 1.0 - (double) freeQueue.size() / numBlocks; } finally { lock.unlock(); }
    }
    public BlockPoolMetrics metrics() {
        lock.lock();
        try {
            metrics.cachedBlocks = hashToBlock.size();
            return metrics;
        } finally { lock.unlock(); }
    }

    /** KV Cache 驻留指标采集器（上游 kv_cache_metrics.py）。 */
    public KVCacheMetricsCollector metricsCollector() { return metricsCollector; }

    /**
     * 取出并清空块事件队列（上游 {@code BlockPool.take_events}）。
     *
     * @return 事件列表（可能为空）
     */
    public List<BlockEvent> takeEvents() {
        lock.lock();
        try {
            List<BlockEvent> out = new ArrayList<>(eventQueue);
            eventQueue.clear();
            return out;
        } finally { lock.unlock(); }
    }

    private void emitEvent(BlockEventType type, KVCacheBlock b) {
        eventQueue.addLast(new BlockEvent(type, b.blockId, b.contentHash, b.numTokens, b.groupId));
    }

    // ---- 前缀哈希 ---------------------------------------------------------

    /**
     * 计算链式前缀哈希。
     *
     * <p>对齐上游 vLLM v1 的 {@code hash_block_tokens}：</p>
     * <pre>
     *   hash(block_0) = H(NONE_HASH || tokens_0 || extra_keys)
     *   hash(block_1) = H(hash(block_0) || tokens_1 || extra_keys)
     * </pre>
     * <p>{@code extra_keys} 用于把「多模态特征」「分组 id」等<b>影响 KV 内容</b>
     * 的因素纳入哈希 —— 否则同一个 token 序列在不同多模态输入下会错误命中同一份 KV。</p>
     *
     * @param parentHash 前一块的哈希（第一块传 0）
     * @param tokens     本块的 token id 序列
     * @return 64 位哈希
     */
    public static long hashBlock(long parentHash, int[] tokens, int offset, int length) {
        return hashBlock(parentHash, tokens, offset, length, null, 0);
    }

    /**
     * 计算链式前缀哈希（含额外键与分组 id）。
     *
     * @param parentHash 前一块的哈希（第一块传 0）
     * @param tokens     本块的 token id 序列
     * @param offset     token 起始偏移
     * @param length     token 数
     * @param extraKeys  额外键（多模态特征等；null 表示无）
     * @param groupId    分组 id（不同分组的 KV 不共享）
     * @return 64 位哈希
     */
    public static long hashBlock(long parentHash, int[] tokens, int offset, int length,
                                 long[] extraKeys, int groupId) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            md.update(longToBytes(parentHash));
            // ★ 每个 token 占 4 字节 ★
            // 缓冲区按「能装多少个 token」来算，而不是按字节数除以 4 来判断循环上界 ——
            // 之前写成 `n < buf.length / 4` 而 n 每次 +4，导致实际只哈希了前 1/4 的 token，
            // 表现为「改动靠后的 token 哈希不变」→ 前缀缓存会错误复用 KV。
            int maxTokens = Math.min(length, 1024);
            byte[] buf = new byte[maxTokens * 4];
            int n = 0;
            for (int i = 0; i < maxTokens; i++) {
                int t = tokens[offset + i];
                buf[n++] = (byte) (t & 0xFF);
                buf[n++] = (byte) ((t >> 8) & 0xFF);
                buf[n++] = (byte) ((t >> 16) & 0xFF);
                buf[n++] = (byte) ((t >> 24) & 0xFF);
            }
            md.update(buf, 0, n);
            // 额外键参与哈希 —— 保证不同多模态输入不会错误命中同一份 KV
            if (extraKeys != null) {
                for (long k : extraKeys) md.update(longToBytes(k));
            }
            // 分组 id 参与哈希 —— 不同 KV 分组（全注意力 / 滑动窗口）互不共享
            md.update(intToBytes(groupId));
            byte[] digest = md.digest();
            long h = 0L;
            for (int i = 0; i < 8; i++) {
                h = (h << 8) | (digest[i] & 0xFFL);
            }
            return h;
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 不可用", e);
        }
    }

    private static byte[] longToBytes(long v) {
        byte[] b = new byte[8];
        for (int i = 0; i < 8; i++) b[i] = (byte) ((v >>> (8 * i)) & 0xFF);
        return b;
    }

    private static byte[] intToBytes(int v) {
        byte[] b = new byte[4];
        for (int i = 0; i < 4; i++) b[i] = (byte) ((v >>> (8 * i)) & 0xFF);
        return b;
    }

    // ---- 核心查询 ---------------------------------------------------------

    /**
     * 查询前缀缓存命中。
     *
     * @param parentHash 前一块的哈希（第一块传 0）
     * @param tokens     完整 token 序列
     * @return 命中结果（可能块数为 0，即完全未命中）
     */
    public CacheHit lookup(long parentHash, int[] tokens) {
        lock.lock();
        try {
            List<KVCacheBlock> hit = new ArrayList<>();
            long h = parentHash;
            int offset = 0;
            boolean partial = false;
            while (offset < tokens.length) {
                int len = Math.min(blockSize, tokens.length - offset);
                h = hashBlock(h, tokens, offset, len, null, groupId);
                KVCacheBlock b = hashToBlock.get(h);
                if (b == null || !b.cached) {
                    partial = offset > 0;
                    break;
                }
                // 完整块要求 token 数一致；最后一块允许不满
                if (b.numTokens != len) {
                    partial = offset > 0;
                    break;
                }
                hit.add(b);
                offset += len;
            }
            if (hit.isEmpty()) {
                metrics.misses++;
                return new CacheHit(Collections.emptyList(), 0, false);
            }
            metrics.hits++;
            // ★ token 数按各块实际缓存的 token 数累加 ★
            // 不能用 hit.size() * blockSize —— 最后一个块可能是「部分填充」
            // （cachePartialBlock 缓存的块 numTokens < blockSize），
            // 那样算出来的 token 数会偏大，导致调用方跳过本该重算的 token。
            int tokenCount = 0;
            for (KVCacheBlock b : hit) {
                tokenCount += b.numTokens;
            }
            // 命中块加引用
            for (KVCacheBlock b : hit) {
                b.refCount++;
                b.lastAccess = clock.incrementAndGet();
                pinned.add(b);
                metricsCollector.onBlockAccessed(b.blockId);
                emitEvent(BlockEventType.HIT, b);
            }
            return new CacheHit(hit, tokenCount, partial);
        } finally {
            lock.unlock();
        }
    }

    /** 释放（取消引用）一批块。 */
    public void freeBlocks(List<KVCacheBlock> blocks) {
        if (blocks == null || blocks.isEmpty()) return;
        lock.lock();
        try {
            for (KVCacheBlock b : blocks) {
                if (b.refCount > 0) b.refCount--;
                if (b.refCount == 0) {
                    pinned.remove(b);
                    b.lastAccess = clock.incrementAndGet();
                    if (b.cached) {
                        evictQueue.addLast(b);
                    } else {
                        freeQueue.addLast(b);
                        metrics.frees++;
                    }
                }
            }
        } finally {
            lock.unlock();
        }
    }

    /**
     * 分配 {@code n} 个新块（用于继续 prefill）。
     *
     * @param n 需要的块数
     * @return 分配的块；不足时返回空列表
     */
    public List<KVCacheBlock> getNewBlocks(int n) {
        lock.lock();
        try {
            // 先尝试从 evict 队列回收
            while (freeQueue.size() < n && !evictQueue.isEmpty()) {
                KVCacheBlock b = evictQueue.pollFirst();
                if (b == null) break;
                if (b.refCount > 0) {
                    // 仍被引用，重新排队
                    evictQueue.addLast(b);
                    continue;
                }
                evictBlock(b);
            }
            if (freeQueue.size() < n) {
                return Collections.emptyList();
            }
            List<KVCacheBlock> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                KVCacheBlock b = freeQueue.pollFirst();
                if (b == null) break;
                b.refCount = 1;
                b.cached = false;
                b.contentHash = 0;
                b.numTokens = 0;
                b.parentHash = 0;
                b.lastAccess = clock.incrementAndGet();
                pinned.add(b);
                out.add(b);
            }
            metrics.allocations += out.size();
            for (KVCacheBlock b : out) {
                metricsCollector.onBlockAllocated(b.blockId);
                emitEvent(BlockEventType.ALLOCATED, b);
            }
            return out;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 把一批块标记为「已缓存」，并登记到前缀哈希表。
     *
     * @param blocks     块列表（顺序即前缀顺序）
     * @param parentHash 起始哈希
     * @param tokens     对应的 token 序列
     */
    public void cacheFullBlocks(List<KVCacheBlock> blocks, long parentHash, int[] tokens) {
        if (blocks == null || blocks.isEmpty()) return;
        lock.lock();
        try {
            long h = parentHash;
            int offset = 0;
            for (KVCacheBlock b : blocks) {
                int len = Math.min(blockSize, tokens.length - offset);
                if (len <= 0) break;
                h = hashBlock(h, tokens, offset, len, null, groupId);
                b.contentHash = h;
                b.parentHash = parentHash;
                b.numTokens = len;
                b.cached = true;
                b.lastAccess = clock.incrementAndGet();
                hashToBlock.put(h, b);
                parentHash = h;
                offset += len;
                emitEvent(BlockEventType.CACHED, b);
            }
        } finally {
            lock.unlock();
        }
    }

    /**
     * 缓存一个<b>不完整</b>（部分填充）的块。
     *
     * <p>对应 vLLM 的 {@code cache_partial_block}：最后一个块可能只填了一半，
     * 后续请求如果前缀完全匹配这一段，可以直接复用这部分 KV。</p>
     */
    public void cachePartialBlock(KVCacheBlock block, long parentHash, int[] tokens,
                                  int startIdx, int endIdx) {
        if (block == null) return;
        lock.lock();
        try {
            int len = endIdx - startIdx;
            if (len <= 0) return;
            long h = hashBlock(parentHash, tokens, startIdx, len, null, groupId);
            block.contentHash = h;
            block.parentHash = parentHash;
            block.numTokens = len;
            block.cached = true;
            block.lastAccess = clock.incrementAndGet();
            hashToBlock.put(h, block);
            emitEvent(BlockEventType.CACHED, block);
        } finally {
            lock.unlock();
        }
    }

    /** 块是否可写（未被共享）。 */
    public boolean isBlockWritable(KVCacheBlock b) {
        lock.lock();
        try { return b.refCount <= 1; } finally { lock.unlock(); }
    }

    /**
     * Copy-On-Write：确保块可写。
     *
     * @param b 目标块
     * @return 可写的块（可能是新分配的副本）
     */
    public KVCacheBlock touch(KVCacheBlock b) {
        lock.lock();
        try {
            if (b.refCount <= 1) {
                b.lastAccess = clock.incrementAndGet();
                return b;
            }
            // 需要复制
            List<KVCacheBlock> nb = getNewBlocksLocked(1);
            if (nb.isEmpty()) return null;
            KVCacheBlock copy = nb.get(0);
            copy.contentHash = b.contentHash;
            copy.numTokens = b.numTokens;
            copy.parentHash = b.parentHash;
            copy.cached = b.cached;
            // 原块解引用
            if (b.refCount > 0) b.refCount--;
            if (b.refCount == 0) {
                pinned.remove(b);
                evictQueue.addLast(b);
            }
            return copy;
        } finally {
            lock.unlock();
        }
    }

    private List<KVCacheBlock> getNewBlocksLocked(int n) {
        while (freeQueue.size() < n && !evictQueue.isEmpty()) {
            KVCacheBlock b = evictQueue.pollFirst();
            if (b == null) break;
            if (b.refCount > 0) { evictQueue.addLast(b); continue; }
            evictBlock(b);
        }
        if (freeQueue.size() < n) return Collections.emptyList();
        List<KVCacheBlock> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            KVCacheBlock b = freeQueue.pollFirst();
            if (b == null) break;
            b.refCount = 1;
            b.cached = false;
            b.contentHash = 0;
            b.numTokens = 0;
            b.lastAccess = clock.incrementAndGet();
            pinned.add(b);
            out.add(b);
        }
        metrics.allocations += out.size();
        for (KVCacheBlock b : out) {
            metricsCollector.onBlockAllocated(b.blockId);
            emitEvent(BlockEventType.ALLOCATED, b);
        }
        return out;
    }

    /**
     * <b>前瞻令牌</b>（对齐上游 {@code BlockPool.get_lookahead_token_ids}）。
     *
     * <p>在<b>投机解码</b>里，draft 模型要基于「块末尾之后的几个 token」继续生成。
     * 但这些 token 还没有算过 KV，所以它们<b>不能</b>被当作可复用的前缀 ——
     * 上游的做法是把它们作为「额外键（extra keys）」参与下一块的哈希，
     * 使得「块 + 前瞻内容」成为缓存键的一部分。</p>
     *
     * <p>本实现返回「块末尾之后的 lookahead 个 token」，并提供
     * {@link #hashBlockWithLookahead} 把它纳入哈希。</p>
     *
     * @param tokens     完整 token 序列
     * @param blockEnd   块的结束偏移（不含）
     * @param lookahead  前瞻 token 数
     * @return 前瞻 token 数组（可能为空）
     */
    public static int[] getLookaheadTokenIds(int[] tokens, int blockEnd, int lookahead) {
        if (tokens == null || lookahead <= 0 || blockEnd >= tokens.length) return new int[0];
        int n = Math.min(lookahead, tokens.length - blockEnd);
        int[] out = new int[n];
        System.arraycopy(tokens, blockEnd, out, 0, n);
        return out;
    }

    /**
     * 带前瞻令牌的链式哈希 —— 把「块内容 + 块之后的前瞻 token」一起哈希。
     *
     * <p>这是上游把投机解码纳入前缀缓存的关键：只有当<b>前瞻内容也相同</b>时，
     * 两个请求才被认为共享同一份 KV。</p>
     *
     * @param parentHash   前一块的哈希
     * @param tokens       完整 token 序列
     * @param offset       本块起始偏移
     * @param length       本块 token 数
     * @param lookaheadIds 前瞻 token（可为 null）
     * @return 64 位哈希
     */
    public static long hashBlockWithLookahead(long parentHash, int[] tokens, int offset,
                                               int length, int[] lookaheadIds) {
        if (lookaheadIds == null || lookaheadIds.length == 0) {
            return hashBlock(parentHash, tokens, offset, length);
        }
        long[] extra = new long[lookaheadIds.length + 1];
        for (int i = 0; i < lookaheadIds.length; i++) extra[i] = lookaheadIds[i] & 0xFFFFFFFFL;
        extra[lookaheadIds.length] = lookaheadIds.length;   // 长度参与哈希，避免歧义
        return hashBlock(parentHash, tokens, offset, length, extra, 0);
    }

    private void evictBlock(KVCacheBlock b) {
        if (b.cached) {
            hashToBlock.remove(b.contentHash);
            b.cached = false;
            metrics.evictions++;
            metricsCollector.onBlockEvicted(b.blockId);
            emitEvent(BlockEventType.REMOVED, b);
        }
        b.contentHash = 0;
        b.numTokens = 0;
        b.refCount = 0;
        pinned.remove(b);
        freeQueue.addLast(b);
        metrics.frees++;
    }

    /**
     * 重置整个前缀缓存（清空所有已缓存的块，但保留正在被引用的块）。
     *
     * @return 是否成功重置（存在仍被引用的块时返回 false）
     */
    public boolean resetPrefixCache() {
        lock.lock();
        try {
            for (KVCacheBlock b : new ArrayList<>(hashToBlock.values())) {
                if (b.refCount > 0) return false;
                b.cached = false;
                b.contentHash = 0;
                b.numTokens = 0;
                evictQueue.addLast(b);
            }
            hashToBlock.clear();
            return true;
        } finally {
            lock.unlock();
        }
    }

    /** 已缓存的块数量。 */
    public int numCachedBlocks() {
        lock.lock();
        try { return hashToBlock.size(); } finally { lock.unlock(); }
    }

    @Override
    public void close() {
        lock.lock();
        try {
            closed = true;
            allBlocks.clear();
            freeQueue.clear();
            evictQueue.clear();
            hashToBlock.clear();
            pinned.clear();
        } finally {
            lock.unlock();
        }
    }

    // ---- 内部辅助类型 -----------------------------------------------------
    /** 快照（只读视图）。 */
    public Map<String, Object> snapshot() {
        lock.lock();
        try {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("numBlocks", numBlocks);
            m.put("blockSize", blockSize);
            m.put("free", freeQueue.size());
            m.put("cached", hashToBlock.size());
            m.put("usage", usage());
            m.put("metrics", metrics.toString());
            return m;
        } finally {
            lock.unlock();
        }
    }
}
