/*
 * oMLX 1:1 企业级复刻 —— 空闲 KV 块队列（双向链表，LRU 序）。
 *
 * 1:1 对齐上游 omlx/cache/paged_cache.py::FreeKVCacheBlockQueue。
 *
 * <p>上游采用 vLLM 的设计：双向链表 + 头尾哨兵节点，所有操作都是 $O(1)$：</p>
 * <ul>
 *   <li>{@code popleft()} —— 从队首（最久未用）分配；</li>
 *   <li>{@code remove()} —— 从链表中摘除（前缀命中时被「touch」出来的块）；</li>
 *   <li>{@code append()} —— 释放时放回队尾（最近使用）。</li>
 * </ul>
 */
package org.bytedeco.pytorch.omlx.cache;

import java.util.ArrayList;
import java.util.List;

/**
 * 空闲 KV 块队列（1:1 对齐上游 {@code FreeKVCacheBlockQueue}）。
 *
 * <p>LRU 顺序：队首 = 最久未使用（优先驱逐），队尾 = 最近使用。</p>
 */
public final class OMLXFreeBlockQueue {

    /** 头哨兵（blockId = -1）。 */
    private final OMLXCacheBlock fakeHead = new OMLXCacheBlock(-1);
    /** 尾哨兵（blockId = -2）。 */
    private final OMLXCacheBlock fakeTail = new OMLXCacheBlock(-2);

    private int numFreeBlocks;

    /** 用给定块列表初始化队列（全部为空闲）。 */
    public OMLXFreeBlockQueue(List<OMLXCacheBlock> blocks) {
        this.numFreeBlocks = blocks.size();
        int n = blocks.size();
        for (int i = 0; i < n; i++) {
            if (i > 0) blocks.get(i).setPrevFreeBlock(blocks.get(i - 1));
            if (i < n - 1) blocks.get(i).setNextFreeBlock(blocks.get(i + 1));
            blocks.get(i).setInFreeList(true);
        }
        if (n > 0) {
            fakeHead.setNextFreeBlock(blocks.get(0));
            blocks.get(0).setPrevFreeBlock(fakeHead);
            fakeTail.setPrevFreeBlock(blocks.get(n - 1));
            blocks.get(n - 1).setNextFreeBlock(fakeTail);
        } else {
            fakeHead.setNextFreeBlock(fakeTail);
            fakeTail.setPrevFreeBlock(fakeHead);
        }
    }

    /** 空闲块数量。 */
    public int numFreeBlocks() { return numFreeBlocks; }

    /**
     * 从队首（LRU）取出一个块。
     *
     * @throws IllegalStateException 没有空闲块时
     */
    public OMLXCacheBlock popleft() {
        OMLXCacheBlock block = fakeHead.nextFreeBlock();
        if (block == null || block == fakeTail) {
            throw new IllegalStateException("没有空闲的 KV 块");
        }
        unlink(block);
        numFreeBlocks--;
        block.setInFreeList(false);
        return block;
    }

    /**
     * 从队首一次取出 {@code n} 个块。
     *
     * @throws IllegalStateException 空闲块不足时
     */
    public List<OMLXCacheBlock> popleftN(int n) {
        if (n == 0) return List.of();
        if (numFreeBlocks < n) {
            throw new IllegalStateException("需要 " + n + " 个空闲 KV 块，但只有 " + numFreeBlocks + " 个");
        }
        List<OMLXCacheBlock> result = new ArrayList<>(n);
        OMLXCacheBlock curr = fakeHead.nextFreeBlock();
        for (int i = 0; i < n; i++) {
            if (curr == null || curr == fakeTail) {
                throw new IllegalStateException("空闲 KV 块不足");
            }
            result.add(curr);
            OMLXCacheBlock last = curr;
            curr = curr.nextFreeBlock();
            last.setPrevFreeBlock(null);
            last.setNextFreeBlock(null);
            last.setInFreeList(false);
        }
        fakeHead.setNextFreeBlock(curr);
        if (curr != null) curr.setPrevFreeBlock(fakeHead);
        numFreeBlocks -= n;
        return result;
    }

    /**
     * 从链表中间摘除一个块（前缀命中时被复用）。
     *
     * @throws IllegalStateException 该块不在空闲队列中
     */
    public void remove(OMLXCacheBlock block) {
        if (block.prevFreeBlock() == null || block.nextFreeBlock() == null) {
            throw new IllegalStateException("块 " + block.blockId() + " 不在空闲队列中");
        }
        unlink(block);
        numFreeBlocks--;
        block.setInFreeList(false);
    }

    /** 把块放回队尾（MRU 位置）。 */
    public void append(OMLXCacheBlock block) {
        OMLXCacheBlock last = fakeTail.prevFreeBlock();
        if (last == null) {
            throw new IllegalStateException("空闲队列已损坏：尾哨兵没有前驱");
        }
        last.setNextFreeBlock(block);
        block.setPrevFreeBlock(last);
        block.setNextFreeBlock(fakeTail);
        fakeTail.setPrevFreeBlock(block);
        block.setInFreeList(true);
        numFreeBlocks++;
    }

    /** 批量把块放回队尾（保持顺序）。 */
    public void appendN(List<OMLXCacheBlock> blocks) {
        if (blocks == null || blocks.isEmpty()) return;
        OMLXCacheBlock last = fakeTail.prevFreeBlock();
        for (OMLXCacheBlock block : blocks) {
            block.setPrevFreeBlock(last);
            last.setNextFreeBlock(block);
            last = block;
            block.setInFreeList(true);
        }
        last.setNextFreeBlock(fakeTail);
        fakeTail.setPrevFreeBlock(last);
        numFreeBlocks += blocks.size();
    }

    /** 取全部空闲块（测试用）。 */
    public List<OMLXCacheBlock> getAllFreeBlocks() {
        List<OMLXCacheBlock> result = new ArrayList<>(numFreeBlocks);
        OMLXCacheBlock curr = fakeHead.nextFreeBlock();
        while (curr != null && curr != fakeTail) {
            result.add(curr);
            curr = curr.nextFreeBlock();
        }
        return result;
    }

    /** 取全部空闲块（{@code getAllFreeBlocks} 的别名，用于 LRU 扫描）。 */
    public List<OMLXCacheBlock> snapshot() { return getAllFreeBlocks(); }

    /** 从链表中摘除（不调整计数）。 */
    private void unlink(OMLXCacheBlock block) {
        OMLXCacheBlock prev = block.prevFreeBlock();
        OMLXCacheBlock next = block.nextFreeBlock();
        prev.setNextFreeBlock(next);
        if (next != null) next.setPrevFreeBlock(prev);
        block.setPrevFreeBlock(null);
        block.setNextFreeBlock(null);
    }
}
