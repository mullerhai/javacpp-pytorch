/*
 * oMLX 1:1 企业级复刻 —— 块感知前缀缓存。
 *
 * 1:1 对齐上游 omlx/cache/prefix_cache.py::BlockAwarePrefixCache。
 *
 * <p>上游的核心能力：</p>
 * <ol>
 *   <li>{@code fetch_cache} —— 为请求找出可复用的前缀块，返回（块表，剩余 token）；</li>
 *   <li>{@code store_cache} —— 计算完成后把 KV 写回缓存；</li>
 *   <li>{@code store_exact_prefix} / {@code fetch_exact_prefix} —— 精确前缀存取
 *       （用于「整个上下文都被缓存」的场景，可跨会话复用）；</li>
 *   <li>块级去重（{@code _maybe_backfill_dedup_block_payload}）。</li>
 * </ol>
 *
 * <p>Java 侧用 {@link OMLXPagedCacheManager} 承载块分配与哈希索引，
 * 本类负责「按请求组织块表 + 精确前缀快照」的编排逻辑。</p>
 */
package org.bytedeco.pytorch.omlx.cache;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 块感知前缀缓存（1:1 对齐上游 {@code BlockAwarePrefixCache}）。
 *
 * <p>前缀缓存的核心价值：<b>相同前缀的请求可以直接复用已算好的 KV</b>，
 * 跳过重复的 prefill 计算。在 oMLX 里这是「连续对话不重复算系统提示」
 * 与「多用户共享 system prompt」场景的性能来源。</p>
 */
public final class OMLXBlockAwarePrefixCache implements AutoCloseable {

    /** 底层分页缓存管理器。 */
    private final OMLXPagedCacheManager pagedCache;
    /** 每块 token 数。 */
    private final int blockSize;

    /** 请求 ID → 块表（当前持有引用的块）。 */
    private final Map<String, BlockTable> requestBlocks = new ConcurrentHashMap<>();
    /** 精确前缀快照：哈希链 → token 数（跨会话复用的精确前缀）。 */
    private final Map<String, ExactPrefix> exactPrefixes = new LinkedHashMap<>(256, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, ExactPrefix> eldest) {
            // LRU 淘汰：限制精确快照数量，避免无界增长
            return size() > 4096;
        }
    };

    private long storeCalls;
    private long fetchCalls;
    private long fetchHits;
    private long fetchMisses;
    private long exactHits;
    private long exactMisses;

    public OMLXBlockAwarePrefixCache(OMLXPagedCacheManager pagedCache) {
        this.pagedCache = pagedCache;
        this.blockSize = pagedCache.blockSize();
    }

    public OMLXPagedCacheManager pagedCache() { return pagedCache; }
    public int blockSize() { return blockSize; }

    // ==================================================================
    // fetch / store
    // ==================================================================

    /**
     * 为请求找出可复用的前缀块（对齐上游 {@code fetch_cache}）。
     *
     * @param requestId 请求唯一标识
     * @param tokens    输入 token 序列
     * @param extraKeys 附加键（LoRA / 多模态图像哈希等）
     * @return 命中结果：块表 + 仍需计算的 token
     */
    public FetchResult fetchCache(String requestId, int[] tokens, Object[] extraKeys) {
        fetchCalls++;
        if (tokens == null || tokens.length == 0) {
            return new FetchResult(null, tokens == null ? new int[0] : tokens, 0);
        }
        OMLXPagedCacheManager.CachedPrefix prefix =
                pagedCache.findCachedPrefix(tokens, extraKeys, Integer.MAX_VALUE);
        if (!prefix.hit()) {
            fetchMisses++;
            return new FetchResult(null, tokens.clone(), 0);
        }
        // 原子取引用（校验哈希仍匹配），避免并发的驱逐/复用插在中间
        List<Integer> blockIds = new ArrayList<>(prefix.blockCount());
        int numTokens = 0;
        OMLXBlockHash parent = null;
        for (OMLXCacheBlock block : prefix.blocks()) {
            OMLXBlockHash expected = block.blockHash();
            OMLXCacheBlock acquired = pagedCache.acquireCachedBlock(block.blockId(), expected);
            if (acquired == null) break;   // 在第一个不匹配处停下，不能跳过
            blockIds.add(acquired.blockId());
            numTokens += acquired.tokenCount();
            parent = expected;
        }
        if (blockIds.isEmpty()) {
            fetchMisses++;
            return new FetchResult(null, tokens.clone(), 0);
        }
        fetchHits++;
        BlockTable table = new BlockTable(requestId);
        table.blockIds.addAll(blockIds);
        table.numTokens = numTokens;
        requestBlocks.put(requestId, table);
        int[] remaining = new int[tokens.length - numTokens];
        System.arraycopy(tokens, numTokens, remaining, 0, remaining.length);
        return new FetchResult(table, remaining, numTokens);
    }

    /**
     * 计算完成后把 KV 写回缓存（对齐上游 {@code store_cache}）。
     *
     * @param requestId   请求唯一标识
     * @param tokens      已计算的 token 序列
     * @param blockIds    该请求持有的块（物理块号）
     * @param extraKeys   附加键
     * @param numComputed 实际计算的 token 数
     */
    public void storeCache(String requestId, int[] tokens, List<Integer> blockIds,
                           Object[] extraKeys, int numComputed) {
        storeCalls++;
        if (tokens == null || blockIds == null || blockIds.isEmpty()) return;
        // ★ 登记该请求的块表 → 请求结束时能正确释放它持有的那份引用
        //   （否则块引用永不归零 → 物理块泄漏）
        BlockTable table = requestBlocks.computeIfAbsent(requestId, BlockTable::new);
        for (int id : blockIds) {
            if (!table.blockIds.contains(id)) table.blockIds.add(id);
        }
        table.numTokens = numComputed;
        int nBlocks = Math.min(blockIds.size(), (numComputed + blockSize - 1) / blockSize);
        if (nBlocks <= 0) return;
        List<OMLXCacheBlock> blocks = new ArrayList<>(nBlocks);
        for (int i = 0; i < nBlocks; i++) {
            OMLXCacheBlock b = pagedCache.getBlockById(blockIds.get(i));
            if (b == null) break;
            blocks.add(b);
        }
        if (blocks.isEmpty()) return;
        // ★ 关键：上游按「token 序列能切出几个完整块」来算，
        // 而不是看块当前的 tokenCount（刚分配的块 tokenCount=0）。
        //   上游 cache_full_blocks: for i in range(num_cached_blocks, num_full_blocks)
        //   其中 num_full_blocks = len(token_ids) // block_size
        int fullCount = Math.min(numComputed / blockSize, blocks.size());
        if (fullCount > 0) {
            int[] fullTokens = new int[fullCount * blockSize];
            System.arraycopy(tokens, 0, fullTokens, 0, fullTokens.length);
            pagedCache.cacheFullBlocks(fullTokens, blocks.subList(0, fullCount), extraKeys);
        }
        // 尾块（未满的最后一个块）
        if (fullCount < blocks.size()) {
            int tailStart = fullCount * blockSize;
            int tailLen = Math.min(blockSize, numComputed - tailStart);
            if (tailLen > 0) {
                int[] tailTokens = new int[tailLen];
                System.arraycopy(tokens, tailStart, tailTokens, 0, tailLen);
                OMLXBlockHash parent = null;
                if (fullCount > 0) {
                    parent = blocks.get(fullCount - 1).blockHash();
                }
                OMLXBlockHash h = OMLXBlockHash.compute(parent, tailTokens, extraKeys, pagedCache.modelName());
                pagedCache.registerTailBlock(h, blocks.get(fullCount), tailLen);
            }
        }
    }

    /**
     * 保存「精确前缀」快照（对齐上游 {@code store_exact_prefix}）。
     *
     * <p>精确前缀用于整个上下文 100% 被缓存的场景：可以直接把 KV 恢复到
     * 新请求，省掉整个 prefill。</p>
     */
    public void storeExactPrefix(int[] tokens, Object[] extraKeys) {
        if (tokens == null || tokens.length == 0) return;
        String key = exactPrefixKey(tokens, extraKeys);
        exactPrefixes.put(key, new ExactPrefix(tokens.length, System.currentTimeMillis()));
    }

    /**
     * 获取「精确前缀」快照（对齐上游 {@code fetch_exact_prefix}）。
     *
     * @return 命中时返回 token 数，未命中返回 0
     */
    public int fetchExactPrefix(int[] tokens, Object[] extraKeys) {
        if (tokens == null || tokens.length == 0) return 0;
        String key = exactPrefixKey(tokens, extraKeys);
        ExactPrefix p = exactPrefixes.get(key);
        if (p != null) {
            exactHits++;
            return p.numTokens;
        }
        exactMisses++;
        return 0;
    }

    /**
     * 释放某请求持有的块引用。
     *
     * <p>对齐上游：请求结束时用 {@code release_for_eviction} 语义 ——
     * 只减引用计数，块仍留在 allocated_blocks 里，前缀查找仍能命中它，
     * 这样后续同前缀请求可以直接复用已算好的 KV。</p>
     */
    public void releaseRequest(String requestId) {
        BlockTable table = requestBlocks.remove(requestId);
        if (table == null) return;
        pagedCache.releaseForEviction(table.blockIds);
    }

    /** 精确前缀的键：整段 token 的链式哈希。 */
    private String exactPrefixKey(int[] tokens, Object[] extraKeys) {
        OMLXBlockHash h = null;
        int i = 0;
        while (i < tokens.length) {
            int end = Math.min(i + blockSize, tokens.length);
            int[] chunk = new int[end - i];
            System.arraycopy(tokens, i, chunk, 0, end - i);
            h = OMLXBlockHash.compute(h, chunk, extraKeys, pagedCache.modelName());
            i = end;
        }
        return h == null ? "" : h.toString();
    }

    // ---- 统计 -------------------------------------------------------------

    public long storeCalls() { return storeCalls; }
    public long fetchCalls() { return fetchCalls; }
    public long fetchHits() { return fetchHits; }
    public long fetchMisses() { return fetchMisses; }
    public long exactHits() { return exactHits; }
    public long exactMisses() { return exactMisses; }

    /** 前缀缓存命中率（0..1）。 */
    public double hitRate() {
        long total = fetchHits + fetchMisses;
        return total == 0 ? 0.0 : (double) fetchHits / total;
    }

    /** 精确前缀命中率（0..1）。 */
    public double exactHitRate() {
        long total = exactHits + exactMisses;
        return total == 0 ? 0.0 : (double) exactHits / total;
    }

    @Override
    public void close() {
        for (String id : new ArrayList<>(requestBlocks.keySet())) {
            releaseRequest(id);
        }
        exactPrefixes.clear();
    }

    @Override
    public String toString() {
        return "OMLXBlockAwarePrefixCache{blockSize=" + blockSize
                + ", hits=" + fetchHits + ", misses=" + fetchMisses
                + ", hitRate=" + String.format("%.2f%%", hitRate() * 100)
                + ", exactHits=" + exactHits + '}';
    }

    // ==================================================================
    // 数据结构
    // ==================================================================

    /**
     * 块表 —— 一个请求持有的物理块序列（对齐上游 {@code BlockTable}）。
     */
    public static final class BlockTable {
        private final String requestId;
        private final List<Integer> blockIds = new ArrayList<>();
        private int numTokens;

        public BlockTable(String requestId) { this.requestId = requestId; }
        public String requestId() { return requestId; }
        public List<Integer> blockIds() { return blockIds; }
        public int numTokens() { return numTokens; }
        public void setNumTokens(int v) { this.numTokens = v; }
        public int numBlocks() { return blockIds.size(); }

        @Override
        public String toString() {
            return "BlockTable{" + requestId + ", blocks=" + blockIds.size()
                    + ", tokens=" + numTokens + '}';
        }
    }

    /**
     * fetch 结果（对齐上游 {@code fetch_cache} 的返回元组）。
     *
     * @param blockTable     命中的块表（未命中时为 null）
     * @param remainingTokens 仍需计算的 token
     * @param matchedTokens  命中的 token 数
     */
    public static final class FetchResult {
        private final BlockTable blockTable;
        private final int[] remainingTokens;
        private final int matchedTokens;

        public FetchResult(BlockTable blockTable, int[] remainingTokens, int matchedTokens) {
            this.blockTable = blockTable;
            this.remainingTokens = remainingTokens;
            this.matchedTokens = matchedTokens;
        }

        public BlockTable blockTable() { return blockTable; }
        public int[] remainingTokens() { return remainingTokens; }
        public int matchedTokens() { return matchedTokens; }
        public boolean hit() { return blockTable != null && matchedTokens > 0; }
    }

    /** 精确前缀快照。 */
    private static final class ExactPrefix {
        final int numTokens;
        final long timestampMs;
        ExactPrefix(int numTokens, long timestampMs) {
            this.numTokens = numTokens;
            this.timestampMs = timestampMs;
        }
    }
}
