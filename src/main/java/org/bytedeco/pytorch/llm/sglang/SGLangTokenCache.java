/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.llm.sglang;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.LongAdder;

/**
 * <b>SGLang 分页 Token 缓存</b> —— 管理 KV Cache 的物理页分配。
 *
 * <p>这是 SGLang 的「内存管理层」：请求的 token 序列被切成固定大小的
 * <b>page</b>（默认 16 token），每个 page 对应一份 KV 存储。
 * 好处：</p>
 *
 * <ul>
 *   <li><b>无碎片</b> —— 页大小固定，分配/释放是 O(1)；</li>
 *   <li><b>前缀共享</b> —— 相同前缀的请求可以<b>共用同一批物理页</b>
 *       （refcount 管理），这是 RadixAttention 能省算力的物理基础；</li>
 *   <li><b>按需增长</b> —— 只有真正用到的 token 才占显存。</li>
 * </ul>
 *
 * <h2>引用计数模型</h2>
 * <p>一个物理页可能同时被多方引用：</p>
 * <ul>
 *   <li>某个正在运行的请求（它「拥有」这一页）；</li>
 *   <li>RadixAttention 前缀树（它持有前缀的页映射）；</li>
 *   <li>另一个借用该前缀的请求。</li>
 * </ul>
 * <p>页只有在 refcount 归零时才真正回到空闲池。本类的
 * {@link #retainPage} / {@link #releasePage} 就是这个原语。</p>
 */
public final class SGLangTokenCache implements AutoCloseable {

    private final SGLangConfig config;
    private final int pageSize;

    /** 空闲物理页（栈式复用，优先复用最近释放的页，提升局部性）。 */
    private final List<Integer> freePages = new ArrayList<>();
    /** 已分配的物理页总数（= maxPages - freePages.size()）。 */
    private int allocatedPages = 0;
    /** 请求 id → 它的页号列表。 */
    private final Map<Long, List<Integer>> requestPages = new HashMap<>();
    /** 请求 id → 前缀复用的页数（不归本请求所有，只是借用）。 */
    private final Map<Long, Integer> borrowedPages = new HashMap<>();
    /** 物理页 → 引用计数（含 Radix 树持有的一份）。 */
    private final Map<Integer, Integer> refCounts = new HashMap<>();
    /** 请求 id → 已计入的 token 数（用于幂等的容量计算）。 */
    private final Map<Long, Integer> accountedTokens = new HashMap<>();
    /** 已经「分配过」的物理页集合（防止重复计数）。 */
    private final Set<Integer> allocatedSet = new HashSet<>();

    private final LongAdder allocCount = new LongAdder();
    private final LongAdder freeCount = new LongAdder();
    private final LongAdder shareCount = new LongAdder();

    private volatile boolean closed;

    public SGLangTokenCache(SGLangConfig config) {
        this.config = config;
        this.pageSize = config.pageSize;
        for (int i = config.maxPages - 1; i >= 0; i--) {
            freePages.add(i);
        }
    }

    public int pageSize() { return pageSize; }
    public int maxPages() { return config.maxPages; }
    public int freePages() { return freePages.size(); }
    public int usedPages() { return allocatedPages; }
    public long allocCount() { return allocCount.sum(); }
    public long freeCount() { return freeCount.sum(); }
    public long shareCount() { return shareCount.sum(); }

    /**
     * 保证请求有足够的页来容纳 {@code totalTokens} 个 token。
     *
     * <p>幂等：重复调用不会重复分配。已借用的前缀页算在内。</p>
     *
     * @return 新分配的页号（可能为空 —— 表示内存不足）
     */
    public List<Integer> ensureCapacity(SGLangRequest req, int totalTokens) {
        if (closed) throw new IllegalStateException("token cache closed");
        if (totalTokens <= 0) return List.of();

        List<Integer> pages = requestPages.computeIfAbsent(req.requestId(),
                k -> new ArrayList<>());

        int need = pagesNeeded(totalTokens);
        int borrow = borrowedPages.getOrDefault(req.requestId(), 0);
        // 借用页已经占位，所以本请求还需要自己拥有 (need - borrow) 页
        int target = Math.max(0, need - borrow);

        List<Integer> fresh = new ArrayList<>();
        for (int i = pages.size() - borrow; i < target; i++) {
            if (freePages.isEmpty()) {
                break;   // 内存不足
            }
            int p = freePages.remove(freePages.size() - 1);
            allocatedPages++;
            allocatedSet.add(p);
            allocCount.increment();
            pages.add(p);
            refCounts.merge(p, 1, Integer::sum);
            fresh.add(p);
        }
        return fresh;
    }

    /**
     * 为请求分配 {@code numTokens} 个 token 的空间。
     *
     * <p>不足一整页时也占一整页（页是最小分配单元）。</p>
     *
     * @return 新分配的页号（可能为空 —— 表示内存不足）
     */
    public List<Integer> allocateFor(SGLangRequest req, int numTokens) {
        if (closed) throw new IllegalStateException("token cache closed");
        if (numTokens <= 0) return List.of();
        int already = accountedTokens.getOrDefault(req.requestId(), 0);
        accountedTokens.put(req.requestId(), already + numTokens);
        return ensureCapacity(req, already + numTokens);
    }

    /** 需要多少页才能装下 {@code numTokens}。 */
    public int pagesNeeded(int numTokens) {
        return (numTokens + pageSize - 1) / pageSize;
    }

    /**
     * 挂上「前缀借用」的页（RadixAttention 命中时）。
     *
     * <p>借用的页<b>不增加</b>本请求的所有权计数，但会增加物理页的
     * refcount（这样页不会在借用期间被释放）。</p>
     */
    public void setPrefixPages(SGLangRequest req, List<Integer> pages) {
        if (pages == null || pages.isEmpty()) return;
        List<Integer> mine = requestPages.computeIfAbsent(req.requestId(),
                k -> new ArrayList<>());
        for (int p : pages) {
            mine.add(p);
            retainPage(p);
        }
        borrowedPages.put(req.requestId(), pages.size());
        shareCount.add(pages.size());
    }

    /** 请求当前持有的页号。 */
    public List<Integer> pagesFor(SGLangRequest req) {
        List<Integer> pages = requestPages.get(req.requestId());
        return pages == null ? List.of() : pages;
    }

    /** 释放请求的页。借用的前缀页也一并归还引用。 */
    public void release(SGLangRequest req) {
        List<Integer> pages = requestPages.remove(req.requestId());
        borrowedPages.remove(req.requestId());
        accountedTokens.remove(req.requestId());
        if (pages == null) return;
        for (int p : pages) {
            releasePage(p);
        }
    }

    /**
     * 增加物理页的引用计数。
     *
     * <p>RadixAttention 持有前缀页时必须调用它 —— 否则请求一结束，
     * 页就被回收了，前缀缓存形同虚设。</p>
     */
    public void retainPage(int pageId) {
        refCounts.merge(pageId, 1, Integer::sum);
    }

    /**
     * 减少物理页的引用计数；归零时回收进空闲池。
     *
     * @return 是否真正回收了（refcount 归零）
     */
    public boolean releasePage(int pageId) {
        Integer cur = refCounts.get(pageId);
        if (cur == null) return false;
        if (cur <= 1) {
            refCounts.remove(pageId);
            if (!closed && allocatedSet.remove(pageId)) {
                freePages.add(pageId);
                allocatedPages--;
                freeCount.increment();
            }
            return true;
        }
        refCounts.put(pageId, cur - 1);
        return false;
    }

    /** 物理页的引用计数。 */
    public int refCount(int pageId) {
        return refCounts.getOrDefault(pageId, 0);
    }

    /** 内存占用率（0–1）。 */
    public double usedRatio() {
        return config.maxPages == 0 ? 0 : (double) allocatedPages / config.maxPages;
    }

    /** 内存不足时的驱逐回调（由引擎设置）。 */
    public interface Evictor {
        /** 需要腾出至少 {@code pages} 页；返回实际腾出的页数。 */
        int evict(int pages);
    }

    private volatile Evictor evictor;

    public void setEvictor(Evictor e) { this.evictor = e; }

    /**
     * 申请一页；内存不足时先驱逐，再重试。
     *
     * @return 页号；仍然失败返回 -1
     */
    public int allocateOne() {
        if (!freePages.isEmpty()) {
            int p = freePages.remove(freePages.size() - 1);
            allocatedPages++;
            allocatedSet.add(p);
            allocCount.increment();
            refCounts.merge(p, 1, Integer::sum);
            return p;
        }
        Evictor e = evictor;
        if (e != null) {
            e.evict(1);
        }
        if (!freePages.isEmpty()) {
            int p = freePages.remove(freePages.size() - 1);
            allocatedPages++;
            allocatedSet.add(p);
            allocCount.increment();
            refCounts.merge(p, 1, Integer::sum);
            return p;
        }
        return -1;
    }

    @Override
    public void close() {
        closed = true;
        requestPages.clear();
        borrowedPages.clear();
        accountedTokens.clear();
        refCounts.clear();
        allocatedSet.clear();
        freePages.clear();
        allocatedPages = 0;
    }

    @Override
    public String toString() {
        return "SGLangTokenCache{pages=" + usedPages() + "/" + maxPages()
                + ", free=" + freePages() + ", ratio=" + String.format("%.1f%%", usedRatio() * 100)
                + ", alloc=" + allocCount() + ", freed=" + freeCount()
                + ", shared=" + shareCount() + "}";
    }
}
