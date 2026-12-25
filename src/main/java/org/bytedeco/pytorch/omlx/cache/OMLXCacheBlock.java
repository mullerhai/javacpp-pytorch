/*
 * oMLX 1:1 企业级复刻 —— KV 缓存块元数据。
 *
 * 1:1 对齐上游 omlx/cache/paged_cache.py::CacheBlock。
 */
package org.bytedeco.pytorch.omlx.cache;

/**
 * KV 缓存块元数据（1:1 对齐上游 {@code CacheBlock}）。
 *
 * <p>每个块代表固定数量（{@code block_size}）的 token 的 KV 缓存数据。
 * 通过引用计数在多个请求间共享（前缀缓存），引用计数归零即可被驱逐。</p>
 */
public final class OMLXCacheBlock {

    /** 物理块索引（0 .. numBlocks-1）。 */
    private final int blockId;
    /** 引用计数（0 = 可被驱逐）。 */
    private int refCount;
    /** 内容哈希（前缀缓存 + SSD 存储的 key）。 */
    private OMLXBlockHash blockHash;
    /** 空指针块标记。 */
    private boolean isNull;
    /** 本块已存的 token 数。 */
    private int tokenCount;
    /** 是否被前缀缓存索引持有（缓存持有一份独立引用）。 */
    private boolean cached;
    /** 最后访问时间（纳秒）。 */
    private long lastAccessNs;

    // 空闲块双向链表指针（对齐上游 prev_free_block / next_free_block）
    private OMLXCacheBlock prevFreeBlock;
    private OMLXCacheBlock nextFreeBlock;
    /** 是否已在空闲链表中（防重复入链）。 */
    private boolean inFreeList;

    public OMLXCacheBlock(int blockId) {
        this.blockId = blockId;
        this.lastAccessNs = System.nanoTime();
    }

    public int blockId() { return blockId; }
    public int refCount() { return refCount; }
    public OMLXBlockHash blockHash() { return blockHash; }
    public void setBlockHash(OMLXBlockHash h) { this.blockHash = h; }
    public boolean isNull() { return isNull; }
    public void setNull(boolean v) { this.isNull = v; }
    public int tokenCount() { return tokenCount; }
    public void setTokenCount(int v) { this.tokenCount = v; }
    public long lastAccessNs() { return lastAccessNs; }

    /** 引用计数 +1，返回新值。 */
    public int incrementRef() { return ++refCount; }

    /** 引用计数 -1，返回新值。 */
    public int decrementRef() { return --refCount; }

    /** 块是否已满（对齐上游 {@code is_full}）。 */
    public boolean isFull(int blockSize) { return tokenCount >= blockSize; }

    /** 块是否被共享（对齐上游 {@code is_shared}）。 */
    public boolean isShared() { return refCount > 1; }

    /**
     * 块是否被前缀缓存索引持有。
     *
     * <p>缓存持有一份独立于请求的引用：请求结束后块不会被回收，
     * 可被后续请求复用前缀。</p>
     */
    public boolean isCached() { return cached; }
    public void setCached(boolean v) { this.cached = v; }

    /** 强制设置引用计数（用于纠正计数下溢）。 */
    public void setRefCount(int v) { this.refCount = v; }

    /** 清空哈希（对齐上游 {@code reset_hash}）。 */
    public void resetHash() { this.blockHash = null; }

    /** 刷新访问时间（对齐上游 {@code touch}）。 */
    public void touch() { this.lastAccessNs = System.nanoTime(); }

    // ---- 空闲链表 --------------------------------------------------------

    public OMLXCacheBlock prevFreeBlock() { return prevFreeBlock; }
    public void setPrevFreeBlock(OMLXCacheBlock b) { this.prevFreeBlock = b; }
    public OMLXCacheBlock nextFreeBlock() { return nextFreeBlock; }
    public void setNextFreeBlock(OMLXCacheBlock b) { this.nextFreeBlock = b; }
    public boolean inFreeList() { return inFreeList; }
    public void setInFreeList(boolean v) { this.inFreeList = v; }

    @Override
    public String toString() {
        return "OMLXCacheBlock{id=" + blockId
                + ", ref=" + refCount
                + ", tokens=" + tokenCount
                + ", hash=" + (blockHash == null ? "null" : blockHash.toString().substring(0, 8))
                + '}';
    }
}
