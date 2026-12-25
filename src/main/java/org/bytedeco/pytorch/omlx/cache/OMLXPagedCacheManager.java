/*
 * oMLX 1:1 企业级复刻 —— 分页 KV 缓存管理器。
 *
 * 1:1 对齐上游 omlx/cache/paged_cache.py::PagedCacheManager。
 *
 * <p>这是 oMLX 的 KV 缓存核心，职责：</p>
 * <ol>
 *   <li>块的分配 / 释放（引用计数，LRU 驱逐）；</li>
 *   <li>内容哈希 → 块的索引（{@code BlockHashToBlockMap}），支撑前缀缓存；</li>
 *   <li>按块哈希查找已缓存内容（{@code find_cached_block}）；</li>
 *   <li>块级缓存写入（{@code cache_full_blocks}）；</li>
 *   <li>动态扩容（{@code _grow_blocks}）。</li>
 * </ol>
 */
package org.bytedeco.pytorch.omlx.cache;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;

/**
 * 分页 KV 缓存管理器（1:1 对齐上游 {@code PagedCacheManager}）。
 *
 * <p>线程安全：内部用 {@link ReentrantLock} 保护所有状态变更，
 * 与上游的 {@code with self._lock:} 语义一致。</p>
 */
public final class OMLXPagedCacheManager implements AutoCloseable {

    /** 缓存块的最大数量（硬上限）。 */
    private final int maxBlocks;
    /** 每块 token 数。 */
    private final int blockSize;
    /** 模型名 —— 参与块哈希，隔离不同模型的缓存。 */
    private final String modelName;
    /** 是否启用缓存索引（上游 {@code enable_caching}）。 */
    private final boolean enableCaching;
    /** 动态扩容的步长（上游 {@code _grow_blocks} 的初始批量）。 */
    private final int growStep;

    private final ReentrantLock lock = new ReentrantLock();

    /** 全部块（含未分配的），按下标索引。 */
    private final List<OMLXCacheBlock> allBlocks = new ArrayList<>();
    /** 空闲块队列（LRU）。 */
    private OMLXFreeBlockQueue freeBlockQueue;
    /** 已分配块：blockId → 块。 */
    private final Map<Integer, OMLXCacheBlock> allocatedBlocks = new HashMap<>();
    /**
     * 内容哈希 → 块（LRU 序）。
     *
     * <p>对齐上游 {@code cached_block_hash_to_block}。这里存的是
     * <b>仍被前缀缓存持有引用</b>的块：请求结束时它自己的引用会释放，
     * 但缓存索引仍持有 +1 的引用，块因此不会被回收，可被后续请求复用。</p>
     */
    private final Map<OMLXBlockHash, OMLXCacheBlock> hashToBlock =
            new LinkedHashMap<>(1024, 0.75f, true);

    /** 当前已分配块数。 */
    private int currentAllocatedCount;

    // ---- 统计 -------------------------------------------------------------

    private long allocatedBlocksStat;
    private long freeBlocksStat;
    private long sharedBlocksStat;
    private long totalTokensCached;
    private long hits;
    private long misses;
    private long evictions;

    /** 哈希被丢弃时的回调（对应上游 {@code on_block_hash_dropped}）。 */
    private java.util.function.Consumer<OMLXBlockHash> onBlockHashDropped;

    public OMLXPagedCacheManager(int blockSize, int initialBlocks, int maxBlocks,
                                 String modelName, boolean enableCaching) {
        this.blockSize = blockSize;
        this.maxBlocks = Math.max(maxBlocks, initialBlocks);
        this.modelName = modelName == null ? "" : modelName;
        this.enableCaching = enableCaching;
        this.growStep = 256;
        for (int i = 0; i < initialBlocks; i++) {
            allBlocks.add(new OMLXCacheBlock(i));
        }
        this.freeBlockQueue = new OMLXFreeBlockQueue(new ArrayList<>(allBlocks));
        this.freeBlocksStat = initialBlocks;
    }

    public int blockSize() { return blockSize; }
    public int maxBlocks() { return maxBlocks; }
    public int currentAllocatedCount() { return currentAllocatedCount; }
    public String modelName() { return modelName; }
    public boolean enableCaching() { return enableCaching; }

    public void setOnBlockHashDropped(java.util.function.Consumer<OMLXBlockHash> cb) {
        this.onBlockHashDropped = cb;
    }

    /**
     * 设置哈希索引的容量上限（0 = 不限制）。
     *
     * <p>超出上限时按 LRU 淘汰最冷的块（对齐上游的缓存容量约束）。</p>
     */
    public void setMaxCachedHashes(int max) {
        lock.lock();
        try {
            this.maxCachedHashes = Math.max(0, max);
        } finally {
            lock.unlock();
        }
    }

    public int maxCachedHashes() { return maxCachedHashes; }

    // ==================================================================
    // 分配 / 释放
    // ==================================================================

    /**
     * 分配一个块。
     *
     * @return 分配到的块；池已满（无法扩容）时返回 {@code null}
     */
    public OMLXCacheBlock allocateBlock() {
        lock.lock();
        try {
            if (freeBlockQueue.numFreeBlocks() == 0) {
                int grown = growBlocks(Math.min(growStep, maxBlocks - currentAllocatedCount));
                if (grown == 0) {
                    System.out.println("[OMLX 分页缓存] 块池已耗尽（上限 " + maxBlocks + "）");
                    return null;
                }
            }
            OMLXCacheBlock block = freeBlockQueue.popleft();
            if (enableCaching) maybeEvictCachedBlock(block);
            block.incrementRef();
            block.touch();
            allocatedBlocks.put(block.blockId(), block);
            allocatedBlocksStat++;
            freeBlocksStat--;
            currentAllocatedCount++;
            return block;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 批量分配 {@code numBlocks} 个块（vLLM 风格）。
     *
     * @throws IllegalStateException 扩容后仍不足时
     */
    public List<OMLXCacheBlock> getNewBlocks(int numBlocks) {
        if (numBlocks == 0) return List.of();
        lock.lock();
        try {
            if (numBlocks > freeBlockQueue.numFreeBlocks()) {
                int needed = numBlocks - freeBlockQueue.numFreeBlocks();
                growBlocks(needed + growStep);
            }
            if (numBlocks > freeBlockQueue.numFreeBlocks()) {
                throw new IllegalStateException("无法分配 " + numBlocks + " 个块，只有 "
                        + freeBlockQueue.numFreeBlocks() + " 个可用（上限 " + maxBlocks + "）");
            }
            List<OMLXCacheBlock> blocks = freeBlockQueue.popleftN(numBlocks);
            for (OMLXCacheBlock block : blocks) {
                if (enableCaching) maybeEvictCachedBlock(block);
                block.incrementRef();
                block.touch();
                allocatedBlocks.put(block.blockId(), block);
            }
            allocatedBlocksStat += numBlocks;
            freeBlocksStat -= numBlocks;
            currentAllocatedCount += numBlocks;
            return blocks;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 释放一个块（引用计数 -1，归零时真正回收）。
     *
     * <p><b>1:1 对齐上游 {@code free_block}</b>：</p>
     * <pre>{@code
     * block.ref_count -= 1
     * if block.ref_count <= 0:
     *     if block.block_hash is not None:
     *         self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
     *         self._notify_hash_dropped(block.block_hash)
     *     block.reset_hash()
     *     self.stats.total_tokens_cached -= block.token_count
     *     block.token_count = 0
     *     del self.allocated_blocks[block_id]
     *     self.free_block_queue.append(block)
     *     return True
     * }</pre>
     *
     * <p>注意：<b>请求正常结束走的是 {@link #releaseForEviction} 而不是本方法</b>
     * —— 前者只减计数、保留块在表里（供后续请求复用前缀），
     * 本方法是「硬释放」：哈希索引里的关联一起清掉。</p>
     *
     * @return true 表示块已被真正释放；false 表示仍被引用
     */
    public boolean freeBlock(int blockId) {
        lock.lock();
        try {
            OMLXCacheBlock block = allocatedBlocks.get(blockId);
            if (block == null) {
                System.out.println("[OMLX 分页缓存] 试图释放未知的块: " + blockId);
                return false;
            }
            if (block.isNull()) return false;
            if (block.refCount() <= 0) {
                // 已经没有任何持有者 → 无事可做（避免重复减导致下溢）
                return false;
            }
            block.decrementRef();
            if (block.refCount() <= 0) {
                // 从哈希索引里摘掉（上游：pop + notify_hash_dropped）
                if (block.blockHash() != null) {
                    hashToBlock.remove(block.blockHash(), block);
                    notifyHashDropped(block.blockHash());
                }
                totalTokensCached -= block.tokenCount();
                block.resetHash();
                block.setTokenCount(0);
                block.setCached(false);
                allocatedBlocks.remove(blockId);
                freeBlockQueue.append(block);
                allocatedBlocksStat--;
                freeBlocksStat++;
                currentAllocatedCount--;
                return true;
            }
            return false;
        } finally {
            lock.unlock();
        }
    }

    /** 引用计数 -1（{@code freeBlock} 的别名）。 */
    public boolean decrementRef(int blockId) { return freeBlock(blockId); }

    /**
     * 为驱逐而释放块（1:1 对齐上游 {@code release_for_eviction}）。
     *
     * <p>上游语义：引用计数减 1（使其可被驱逐），但<b>仍留在
     * {@code allocated_blocks} 里</b>，这样缓存查找仍能命中它。</p>
     *
     * <p>与 {@link #freeBlock(int)} 的区别：后者在引用归零时会把块移出
     * allocated_blocks 并放回空闲队列；本方法只减计数，不动表结构。</p>
     *
     * @return 实际释放的块数
     */
    public int releaseForEviction(List<Integer> blockIds) {
        if (blockIds == null || blockIds.isEmpty()) return 0;
        lock.lock();
        try {
            int released = 0;
            for (int blockId : blockIds) {
                OMLXCacheBlock block = allocatedBlocks.get(blockId);
                if (block == null || block.isNull()) continue;
                if (block.refCount() > 0) {
                    block.decrementRef();
                    released++;
                    if (block.refCount() == 1) {
                        sharedBlocksStat = Math.max(0, sharedBlocksStat - 1);
                    }
                }
            }
            return released;
        } finally {
            lock.unlock();
        }
    }

    /** 引用计数 +1。 */
    public boolean incrementRef(int blockId) {
        lock.lock();
        try {
            OMLXCacheBlock block = allocatedBlocks.get(blockId);
            if (block == null) return false;
            block.incrementRef();
            block.touch();
            if (block.refCount() == 2) sharedBlocksStat++;
            return true;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 原子地获取引用 —— 仅当该块仍持有预期哈希时才成功。
     *
     * <p>前缀索引项可能比它指向的块活得更久（块被释放后复用给了别的内容）。
     * 在同一把锁里「校验哈希 + 取引用」，可避免并发的驱逐插在两步之间。</p>
     */
    public OMLXCacheBlock acquireCachedBlock(int blockId, OMLXBlockHash expectedHash) {
        lock.lock();
        try {
            OMLXCacheBlock block = allocatedBlocks.get(blockId);
            if (block == null || block.isNull() || !expectedHash.equals(block.blockHash())) {
                return null;
            }
            block.incrementRef();
            block.touch();
            if (block.refCount() == 2) sharedBlocksStat++;
            return block;
        } finally {
            lock.unlock();
        }
    }

    /**
     * touch 一批块 —— 防止被驱逐（缓存命中时用）。
     *
     * <p>引用计数为 0 的块说明在空闲队列里，需要先摘出来再计数。</p>
     */
    public void touch(List<OMLXCacheBlock> blocks) {
        if (blocks == null) return;
        lock.lock();
        try {
            for (OMLXCacheBlock block : blocks) {
                if (block.refCount() == 0 && !block.isNull()) {
                    try {
                        freeBlockQueue.remove(block);
                        freeBlocksStat--;
                        allocatedBlocksStat++;
                        allocatedBlocks.put(block.blockId(), block);
                        currentAllocatedCount++;
                    } catch (IllegalStateException ignored) {
                        // 块不在空闲队列中
                    }
                }
                block.incrementRef();
                block.touch();
            }
        } finally {
            lock.unlock();
        }
    }

    // ==================================================================
    // 内容哈希索引
    // ==================================================================

    /** 登记块哈希 → 块的映射（缓存持有一份独立引用）。 */
    public void registerBlockHash(OMLXBlockHash hash, OMLXCacheBlock block) {
        if (hash == null || block == null) return;
        lock.lock();
        try {
            hashToBlock.put(hash, block);
            block.setBlockHash(hash);
            // ★ 上游 insert() 不改变引用计数 —— 哈希索引不持有额外引用
            evictIfNeeded();
        } finally {
            lock.unlock();
        }
    }

    /** 按哈希查找块（不改变引用计数）。 */
    public OMLXCacheBlock getCachedBlock(OMLXBlockHash hash) {
        if (hash == null) return null;
        lock.lock();
        try {
            return hashToBlock.get(hash);
        } finally {
            lock.unlock();
        }
    }

    /** 按物理块号查找块（不改变引用计数）。 */
    public OMLXCacheBlock getBlockById(int blockId) {
        lock.lock();
        try {
            return allocatedBlocks.get(blockId);
        } finally {
            lock.unlock();
        }
    }

    /** 移除哈希映射。 */
    public OMLXCacheBlock popCachedBlock(OMLXBlockHash hash) {
        if (hash == null) return null;
        lock.lock();
        try {
            OMLXCacheBlock b = hashToBlock.remove(hash);
            notifyHashDropped(hash);
            return b;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 查找与给定 token 前缀链匹配的已缓存块。
     *
     * <p>对齐上游 {@code find_cached_block}：沿链式哈希逐块比对，
     * 返回匹配到的块列表与命中 token 数。</p>
     *
     * @param tokens     待查找的 token 序列
     * @param extraKeys  附加键（LoRA / 多模态）
     * @param maxBlocks  最多返回多少块
     * @return 命中结果
     */
    public CachedPrefix findCachedPrefix(int[] tokens, Object[] extraKeys, int maxBlocks) {
        lock.lock();
        try {
            List<OMLXCacheBlock> matched = new ArrayList<>();
            OMLXBlockHash parent = null;
            int matchedTokens = 0;
            int limit = Math.min(maxBlocks, (tokens.length + blockSize - 1) / blockSize);
            for (int b = 0; b < limit; b++) {
                int start = b * blockSize;
                int end = Math.min(start + blockSize, tokens.length);
                int[] chunk = new int[end - start];
                System.arraycopy(tokens, start, chunk, 0, end - start);
                OMLXBlockHash h = OMLXBlockHash.compute(parent, chunk, extraKeys, modelName);
                OMLXCacheBlock block = hashToBlock.get(h);
                if (block == null) {
                    misses++;
                    break;
                }
                matched.add(block);
                parent = h;
                matchedTokens += chunk.length;
                hits++;
                // 块未填满 → 前缀到此为止（后续 token 不可复用）
                if (!block.isFull(blockSize)) break;
            }
            if (matched.isEmpty()) {
                return new CachedPrefix(List.of(), 0);
            }
            return new CachedPrefix(matched, matchedTokens);
        } finally {
            lock.unlock();
        }
    }

    /**
     * 把一批「已填满的块」登记进哈希索引（对齐上游 {@code cache_full_blocks}）。
     *
     * @param tokens  完整 token 序列
     * @param blocks  与 tokens 分块对应的块列表
     */
    public void cacheFullBlocks(int[] tokens, List<OMLXCacheBlock> blocks, Object[] extraKeys) {
        if (blocks == null || blocks.isEmpty()) return;
        lock.lock();
        try {
            OMLXBlockHash parent = null;
            int n = Math.min(blocks.size(), (tokens.length + blockSize - 1) / blockSize);
            for (int b = 0; b < n; b++) {
                int start = b * blockSize;
                int end = Math.min(start + blockSize, tokens.length);
                int[] chunk = new int[end - start];
                System.arraycopy(tokens, start, chunk, 0, end - start);
                OMLXCacheBlock block = blocks.get(b);
                // ★ 上游 cache_full_blocks：已缓存过的块直接沿用其哈希，
                //   不重复计算、不重复登记（保持链式哈希连续）。
                if (block.blockHash() != null) {
                    parent = block.blockHash();
                    continue;
                }
                OMLXBlockHash h = OMLXBlockHash.compute(parent, chunk, extraKeys, modelName);
                block.setBlockHash(h);
                block.setTokenCount(chunk.length);
                // ★ 上游语义：哈希索引<b>不持有</b>额外引用。
                //   块的生命周期完全由「请求引用」计数决定，
                //   请求结束用 release_for_eviction 减计数（块留在表里可被复用），
                //   真正回收走 evict_block_permanently。
                hashToBlock.put(h, block);
                totalTokensCached += chunk.length;
                parent = h;
            }
            evictIfNeeded();
        } finally {
            lock.unlock();
        }
    }

    /** 登记「尾块」（未填满的最后一个块）。 */
    public void registerTailBlock(OMLXBlockHash hash, OMLXCacheBlock block, int tokenCount) {
        if (hash == null || block == null) return;
        lock.lock();
        try {
            block.setBlockHash(hash);
            block.setTokenCount(tokenCount);
            hashToBlock.put(hash, block);
            totalTokensCached += tokenCount;
            evictIfNeeded();
        } finally {
            lock.unlock();
        }
    }

    // ==================================================================
    // 扩容与统计
    // ==================================================================

    /**
     * 动态扩容块池。
     *
     * @param additionalBlocks 期望增加的数量（负数按 0 处理）
     * @return 实际增加的块数
     */
    public int growBlocks(int additionalBlocks) {
        lock.lock();
        try {
            int want = Math.max(0, additionalBlocks);
            int room = maxBlocks - allBlocks.size();
            int add = Math.min(want, room);
            if (add <= 0) return 0;
            List<OMLXCacheBlock> newBlocks = new ArrayList<>(add);
            for (int i = 0; i < add; i++) {
                OMLXCacheBlock b = new OMLXCacheBlock(allBlocks.size());
                allBlocks.add(b);
                newBlocks.add(b);
            }
            // 把新块追加到空闲队列尾部
            freeBlockQueue.appendN(newBlocks);
            freeBlocksStat += add;
            return add;
        } finally {
            lock.unlock();
        }
    }

    /** 把块池扩到上限（用于自动定容）。 */
    public void growToMax() {
        lock.lock();
        try {
            growBlocks(maxBlocks - allBlocks.size());
        } finally {
            lock.unlock();
        }
    }

    /**
     * 把块从哈希索引里摘掉（1:1 对齐上游 {@code _maybe_evict_cached_block}）。
     *
     * <p>上游语义：只解除「哈希 → 块」的关联并清空块的哈希，
     * <b>不</b>动引用计数、<b>不</b>把块放回空闲队列
     * （块本身的回收由 {@link #evictBlockPermanently} 负责）。</p>
     *
     * @return true 表示确实从索引里摘掉了
     */
    private boolean maybeEvictCachedBlock(OMLXCacheBlock block) {
        if (block == null || block.blockHash() == null) return false;
        OMLXBlockHash h = block.blockHash();
        boolean evicted = hashToBlock.remove(h, block);
        notifyHashDropped(h);
        if (evicted) {
            block.resetHash();
            evictions++;
        }
        return evicted;
    }

    /**
     * LRU 驱逐：哈希索引超过上限时，淘汰最久未访问且无人持有的条目。
     *
     * <p>对齐上游的缓存容量约束：缓存装不下时，把最冷的块从索引里踢掉
     * （物理块随之回收）。仍被请求持有的块不会被驱逐。</p>
     */
    private void evictIfNeeded() {
        if (maxCachedHashes <= 0) return;
        while (hashToBlock.size() > maxCachedHashes) {
            // LinkedHashMap 是 accessOrder=true 的 LRU 序 → 第一个就是最冷的
            Map.Entry<OMLXBlockHash, OMLXCacheBlock> eldest =
                    hashToBlock.entrySet().iterator().next();
            OMLXCacheBlock victim = eldest.getValue();
            if (victim.refCount() > 0) {
                // 仍被请求持有 → 不能驱逐，跳过（避免死循环）
                hashToBlock.remove(eldest.getKey());
                continue;
            }
            if (!evictBlockPermanently(victim.blockId())) {
                hashToBlock.remove(eldest.getKey());
            }
        }
    }

    /** 哈希索引的容量上限（0 = 不限制）。 */
    private int maxCachedHashes;

    /**
     * 找出可驱逐的块（1:1 对齐上游 {@code get_evictable_blocks}）。
     *
     * <p>上游语义：先扫空闲队列（LRU 序）找 {@code ref_count == 0} 的块，
     * 不够再从 {@code allocated_blocks} 里按 {@code last_access} 排序补齐。</p>
     *
     * <p>注意「已释放待驱逐」的块（ref=0 但仍在 allocated_blocks 与哈希索引里）
     * 正是前缀缓存跨请求复用的载体 —— 驱逐它们会丢掉已缓存的前缀。</p>
     */
    public List<OMLXCacheBlock> getEvictableBlocks(int count) {
        if (count <= 0) return List.of();
        lock.lock();
        try {
            List<OMLXCacheBlock> candidates = new ArrayList<>();
            // 1) 空闲队列里的 ref==0 块
            for (OMLXCacheBlock b : freeBlockQueue.snapshot()) {
                if (candidates.size() >= count) break;
                if (!b.isNull() && b.refCount() == 0) candidates.add(b);
            }
            // 2) allocated_blocks 里 ref==0 的块（按 LRU 排序）
            if (candidates.size() < count) {
                List<OMLXCacheBlock> remaining = new ArrayList<>();
                for (OMLXCacheBlock b : allocatedBlocks.values()) {
                    if (!b.isNull() && b.refCount() == 0 && !candidates.contains(b)) {
                        remaining.add(b);
                    }
                }
                remaining.sort((x, y) -> Long.compare(x.lastAccessNs(), y.lastAccessNs()));
                candidates.addAll(remaining.subList(0, Math.min(remaining.size(), count - candidates.size())));
            }
            return candidates;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 永久驱逐一个块（1:1 对齐上游 {@code evict_block_permanently}）。
     *
     * <p>把块从哈希索引和 allocated_blocks 里移除，并放回空闲队列。</p>
     *
     * @return true 表示成功驱逐
     */
    public boolean evictBlockPermanently(int blockId) {
        lock.lock();
        try {
            OMLXCacheBlock block = allocatedBlocks.get(blockId);
            if (block == null || block.isNull()) return false;
            if (block.refCount() > 0) return false;   // 仍被请求持有 → 不能驱逐
            if (block.blockHash() != null) {
                hashToBlock.remove(block.blockHash(), block);
                notifyHashDropped(block.blockHash());
            }
            totalTokensCached -= block.tokenCount();
            block.resetHash();
            block.setTokenCount(0);
            block.setCached(false);
            allocatedBlocks.remove(blockId);
            if (!block.inFreeList()) freeBlockQueue.append(block);
            allocatedBlocksStat = Math.max(0, allocatedBlocksStat - 1);
            freeBlocksStat++;
            currentAllocatedCount = Math.max(0, currentAllocatedCount - 1);
            evictions++;
            return true;
        } finally {
            lock.unlock();
        }
    }

    /**
     * 批量驱逐（内存压力下调用）。
     *
     * @return 实际驱逐的块数
     */
    public int evictBlocks(int count) {
        int evicted = 0;
        for (OMLXCacheBlock b : getEvictableBlocks(count)) {
            if (evictBlockPermanently(b.blockId())) evicted++;
        }
        return evicted;
    }

    private void notifyHashDropped(OMLXBlockHash hash) {
        if (hash == null || onBlockHashDropped == null) return;
        // 与上游一致：只有当该哈希彻底映射不到任何块时才通知
        if (!hashToBlock.containsKey(hash)) {
            onBlockHashDropped.accept(hash);
        }
    }

    // ---- 统计访问 ---------------------------------------------------------

    public long allocatedBlocksStat() { return allocatedBlocksStat; }
    public long freeBlocksStat() { return freeBlocksStat; }
    public long sharedBlocksStat() { return sharedBlocksStat; }
    public long totalTokensCached() { return totalTokensCached; }
    public long hits() { return hits; }
    public long misses() { return misses; }
    public long evictions() { return evictions; }
    public int totalBlocks() { return allBlocks.size(); }

    /** 命中率（0..1）。 */
    public double hitRate() {
        long total = hits + misses;
        return total == 0 ? 0.0 : (double) hits / total;
    }

    @Override
    public void close() {
        lock.lock();
        try {
            allocatedBlocks.clear();
            hashToBlock.clear();
            allBlocks.clear();
            freeBlockQueue = new OMLXFreeBlockQueue(List.of());
            currentAllocatedCount = 0;
        } finally {
            lock.unlock();
        }
    }

    @Override
    public String toString() {
        return "OMLXPagedCacheManager{blockSize=" + blockSize
                + ", total=" + allBlocks.size()
                + ", allocated=" + currentAllocatedCount
                + ", free=" + freeBlockQueue.numFreeBlocks()
                + ", hitRate=" + String.format("%.2f%%", hitRate() * 100)
                + '}';
    }

    /**
     * 前缀缓存命中结果。
     *
     * @param blocks        命中的块（按顺序）
     * @param matchedTokens 命中的 token 数
     */
    public static final class CachedPrefix {
        private final List<OMLXCacheBlock> blocks;
        private final int matchedTokens;

        public CachedPrefix(List<OMLXCacheBlock> blocks, int matchedTokens) {
            this.blocks = blocks;
            this.matchedTokens = matchedTokens;
        }

        public List<OMLXCacheBlock> blocks() { return blocks; }
        public int matchedTokens() { return matchedTokens; }
        public boolean hit() { return !blocks.isEmpty() && matchedTokens > 0; }
        public int blockCount() { return blocks.size(); }
    }
}
