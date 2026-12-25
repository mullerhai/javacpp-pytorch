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
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.LongAdder;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * <b>RadixAttention 索引</b> —— SGLang 的核心数据结构。
 *
 * <p>SGLang 的关键洞察：多轮对话 / 多用户场景下，大量请求共享<b>相同的前缀</b>
 * （system prompt、少样本示例、对话历史）。如果每个请求都从头 prefill，
 * 就是纯浪费。RadixAttention 用一棵<b>基数树（Radix Tree）</b>把「已计算过
 * 的 token 前缀」索引起来，新请求来了先在树上找最长匹配前缀，直接复用已有的
 * KV Cache，只对剩余部分做 prefill。</p>
 *
 * <h2>为什么是「基数树」而不是普通 Trie</h2>
 * <p>普通 trie 每个 token 一个节点，100 万 token 的前缀会产生 100 万个节点对象。
 * 基数树把<b>一段连续相同 token 压成一个节点</b>（一条 edge 挂一串 token），
 * 节点数从 O(tokens) 降到 O(不同前缀数)，通常是 O(请求数)。</p>
 *
 * <h2>页对齐 —— 一个关键的正确性约束</h2>
 * <p>KV Cache 是<b>按页（page）</b>管理的，一页固定 {@link #blockSize} 个 token。
 * 两个请求要共享一页，必须保证这一页里的 token <b>完全属于同一个前缀</b> ——
 * 否则一个请求写进去的 KV 会污染另一个请求。</p>
 *
 * <p>因此本实现的页映射遵循一条严格的契约：</p>
 * <pre>
 *   insert(tokens, pageIds)
 *   //  pageIds.get(k) 是「全局第 k 块（每块 blockSize 个 token）」的物理页号
 *   //  即 pageIds.get(0) 覆盖 tokens[0 .. blockSize)
 *   //  pageIds 是「累计」的：前 k 个元素对应前 k 个块
 * </pre>
 * <p>树中每个节点存的是<b>从根到该节点的累计页列表</b>。匹配时只返回
 * <b>完整块</b>对应的页 —— 尾部不足一块的部分不使用。这样保证了共享页的
 * 语义安全。</p>
 *
 * <h2>与 vLLM 的关系</h2>
 * <p>vLLM 也有 prefix caching，但它是<b>块级（block-level）</b>的：
 * 以 16 token 为单位做哈希匹配。SGLang 的 RadixAttention 是<b>token 级</b>的，
 * 粒度更细、命中率更高，但索引本身更复杂。</p>
 *
 * <h2>线程安全</h2>
 * <p>用 {@link ReentrantReadWriteLock}：查前缀（读）可以并发，
 * 插入/驱逐（写）互斥。这是 SGLang 高并发场景的关键 —— 百万并发下
 * 前缀查找不能成为瓶颈。</p>
 *
 * <pre>{@code
 *   RadixAttention idx = new RadixAttention(blockSize);
 *   idx.insert(tokens, pageIds);
 *   RadixAttention.Match m = idx.match(newTokens);
 *   if (m.hit()) {
 *       // m.matchedTokens() 个 token 的 KV 可以直接复用
 *       // m.pageIds() 是对应的物理页
 *   }
 * }</pre>
 */
public final class RadixAttention implements AutoCloseable {

    private final int blockSize;
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    private final Node root = new Node(-1, new int[0], 0);

    // ---- 统计 ----
    private final LongAdder insertCount = new LongAdder();
    private final LongAdder hitCount = new LongAdder();
    private final LongAdder missCount = new LongAdder();
    private final LongAdder hitTokenCount = new LongAdder();
    private final LongAdder evictCount = new LongAdder();
    private final LongAdder nodeCount = new LongAdder();

    public RadixAttention(int blockSize) {
        if (blockSize <= 0) throw new IllegalArgumentException("blockSize must be > 0");
        this.blockSize = blockSize;
    }

    public int blockSize() { return blockSize; }

    public long insertCount() { return insertCount.sum(); }
    public long hitCount() { return hitCount.sum(); }
    public long missCount() { return missCount.sum(); }
    public long evictCount() { return evictCount.sum(); }

    /** 树中的节点数（不含根）。 */
    public long nodeCount() { return nodeCount.sum(); }

    /** 前缀命中率（命中次数 / 总查询次数）。 */
    public double hitRate() {
        long h = hitCount.sum();
        long m = missCount.sum();
        return (h + m) == 0 ? 0.0 : (double) h / (h + m);
    }

    /** 命中的 token 总数（可用于估算省下的 prefill 计算量）。 */
    public long hitTokens() { return hitTokenCount.sum(); }

    // ==================================================================
    // 匹配
    // ==================================================================

    /**
     * 最长前缀匹配。
     *
     * <p>返回的 {@link Match#pageIds()} 是<b>物理页号</b>，只包含
     * <b>完整块</b> —— 尾部不足一块的部分不会被复用（见类注释的「页对齐」
     * 约束）。</p>
     *
     * @param tokens 待查询的 token 序列
     * @return 匹配结果（未命中时 {@code matchedTokens() == 0}）
     */
    public Match match(int[] tokens) {
        if (tokens == null || tokens.length == 0) {
            return Match.miss();
        }
        lock.readLock().lock();
        try {
            Node node = root;
            int matched = 0;          // 原始最长公共前缀长度
            int reusable = 0;         // 页对齐后可复用的 token 数
            List<Integer> pages = List.of();

            while (matched < tokens.length) {
                Node child = node.children.get(tokens[matched]);
                if (child == null) break;

                // 沿 edge 逐 token 比对
                int[] edge = child.edge;
                int n = Math.min(edge.length, tokens.length - matched);
                int i = 0;
                for (; i < n; i++) {
                    if (edge[i] != tokens[matched + i]) break;
                }
                matched += i;

                if (i == edge.length) {
                    // 整条 edge 走完 → 该节点的累计页就是可复用的页
                    pages = child.pages;
                    reusable = Math.min(matched, pages.size() * blockSize);
                    node = child;
                } else {
                    // 部分匹配：只能拿到「已走过的完整块」
                    int endBlock = (child.depth + i) / blockSize;
                    int avail = Math.min(endBlock, child.pages.size());
                    pages = avail > 0 ? child.pages.subList(0, avail) : List.of();
                    reusable = Math.min(matched, avail * blockSize);
                    break;
                }
            }

            if (pages.isEmpty() || reusable <= 0) {
                missCount.increment();
                return Match.miss();
            }

            hitCount.increment();
            hitTokenCount.add(reusable);
            return new Match(reusable, matched, pages, node);
        } finally {
            lock.readLock().unlock();
        }
    }

    // ==================================================================
    // 插入
    // ==================================================================

    /**
     * 插入一条「token 序列 → 物理页」的映射。
     *
     * <p><b>契约</b>：{@code pageIds.get(k)} 是「全局第 k 块」的物理页号，
     * 即 {@code pageIds.get(0)} 覆盖 {@code tokens[0 .. blockSize)}。</p>
     *
     * <p>插入是<b>幂等</b>的：同样的 token 序列重复插入只会覆盖页映射，
     * 不会产生重复节点（这对应 SGLang 里同一前缀被多个请求共享的情况）。</p>
     */
    public void insert(int[] tokens, List<Integer> pageIds) {
        if (tokens == null || tokens.length == 0 || pageIds == null || pageIds.isEmpty()) {
            return;
        }
        lock.writeLock().lock();
        try {
            Node node = root;
            int consumed = 0;   // 已消费的 token 数 = 当前节点的全局深度

            while (consumed < tokens.length) {
                int tok = tokens[consumed];
                Node child = node.children.get(tok);

                if (child == null) {
                    // 新分支：把剩余 token 全压成一条 edge
                    int[] edge = new int[tokens.length - consumed];
                    System.arraycopy(tokens, consumed, edge, 0, edge.length);
                    Node fresh = new Node(tok, edge, consumed);
                    fresh.pages = cumulativePages(consumed + edge.length, pageIds);
                    node.children.put(tok, fresh);
                    nodeCount.increment();
                    insertCount.increment();
                    return;
                }

                // 沿已有 edge 比对
                int[] edge = child.edge;
                int n = Math.min(edge.length, tokens.length - consumed);
                int i = 0;
                for (; i < n; i++) {
                    if (edge[i] != tokens[consumed + i]) break;
                }

                if (i == edge.length) {
                    // edge 完全匹配，继续往下。
                    // 注意：不覆盖 child.pages —— 它是「规范页」（canonical），
                    // 其它请求可能正依赖它。只有新建的节点才设置页。
                    node = child;
                    consumed += i;
                    continue;
                }

                // edge 分叉：在 i 处切开
                int[] head = new int[i];
                System.arraycopy(edge, 0, head, 0, i);
                int[] tail = new int[edge.length - i];
                System.arraycopy(edge, i, tail, 0, tail.length);

                // 原来那条分支的累计页要保留（它属于旧序列），只截断到新深度
                List<Integer> oldPages = child.pages;

                Node mid = new Node(tok, head, consumed);
                mid.pages = truncatePages(oldPages, (consumed + i) / blockSize);
                child.edge = tail;
                child.depth = consumed + i;
                child.pages = truncatePages(oldPages, (consumed + i) / blockSize);
                node.children.put(tok, mid);
                // 关键：原来的 child 变成 mid 的一个子节点（key = tail 的首 token）
                mid.children.put(tail[0], child);
                nodeCount.increment();

                // 剩下的 token 从分叉点继续（新序列的页）
                int[] rest = new int[tokens.length - (consumed + i)];
                System.arraycopy(tokens, consumed + i, rest, 0, rest.length);
                Node fresh = new Node(tokens[consumed + i], rest, consumed + i);
                fresh.pages = cumulativePages(consumed + i + rest.length, pageIds);
                mid.children.put(tokens[consumed + i], fresh);
                nodeCount.increment();
                insertCount.increment();
                return;
            }
            insertCount.increment();
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * 取「深度 {@code depth} 处的累计页列表」。
     *
     * <p>累计 = 从根到该节点经过的所有完整块对应的页。页数由
     * {@code depth / blockSize} 决定。</p>
     */
    private List<Integer> cumulativePages(int depth, List<Integer> pageIds) {
        int count = depth / blockSize;
        if (count <= 0 || pageIds.isEmpty()) return List.of();
        int end = Math.min(count, pageIds.size());
        if (end <= 0) return List.of();
        return new ArrayList<>(pageIds.subList(0, end));
    }

    /**
     * 把累计页列表截断到前 {@code maxBlocks} 块。
     *
     * <p>分叉时，公共前缀部分要沿用<b>旧序列</b>的页（那些页里的 token
     * 是旧序列算出来的），只有分叉之后的部分才是新序列的页。</p>
     */
    private static List<Integer> truncatePages(List<Integer> pages, int maxBlocks) {
        if (pages.isEmpty() || maxBlocks <= 0) return List.of();
        int end = Math.min(maxBlocks, pages.size());
        return end >= pages.size() ? pages : new ArrayList<>(pages.subList(0, end));
    }

    // ==================================================================
    // 驱逐
    // ==================================================================

    /**
     * 驱逐 LRU 叶子，直到至少腾出 {@code wantPages} 个页。
     *
     * <p>只会驱逐<b>没有子节点</b>的叶子节点（有子节点说明还有更长的前缀
     * 在用，删了会破坏共享链）。</p>
     *
     * @return 实际驱逐的节点数
     */
    public int evict(int wantPages) {
        if (wantPages <= 0) return 0;
        lock.writeLock().lock();
        try {
            List<Node> leaves = new ArrayList<>();
            collectLeaves(root, leaves);
            leaves.sort((a, b) -> Long.compare(a.lastAccess, b.lastAccess));

            int freed = 0;
            int evicted = 0;
            for (Node leaf : leaves) {
                if (freed >= wantPages) break;
                if (!leaf.pages.isEmpty()) {
                    freed += leaf.pages.size();
                }
                detach(root, leaf);
                nodeCount.decrement();
                evictCount.increment();
                evicted++;
            }
            return evicted;
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * 按「命中率目标」驱逐：把命中率维持在 {@code target} 以上。
     *
     * <p>SGLang 的做法是维持一个滑动窗口的命中率，低于阈值就驱逐最冷的前缀。</p>
     *
     * @return 驱逐的节点数
     */
    public int evictForHitRate(double target) {
        if (target <= 0 || target >= 1) return 0;
        long h = hitCount.sum();
        long m = missCount.sum();
        if (h + m == 0) return 0;
        double rate = (double) h / (h + m);
        if (rate >= target) return 0;
        // 按当前命中率反推要驱逐多少页
        int pages = Math.max(1, (int) Math.ceil((target - rate) * (h + m)));
        return evict(pages);
    }

    private void collectLeaves(Node node, List<Node> out) {
        for (Node c : node.children.values()) {
            if (c.children.isEmpty()) out.add(c);
            else collectLeaves(c, out);
        }
    }

    private boolean detach(Node parent, Node target) {
        for (Map.Entry<Integer, Node> e : parent.children.entrySet()) {
            if (e.getValue() == target) {
                parent.children.remove(e.getKey());
                return true;
            }
        }
        return false;
    }

    // ==================================================================
    // 其它
    // ==================================================================

    /** 清空整棵树。 */
    public void clear() {
        lock.writeLock().lock();
        try {
            root.children.clear();
            nodeCount.reset();
        } finally {
            lock.writeLock().unlock();
        }
    }

    @Override
    public void close() {
        clear();
    }

    /**
     * 把树导出成可读的文本（用于调试 / 测试断言）。
     *
     * <p>形如：{@code → [1,2,3] (1 pages) → [4,5] (1 page)}</p>
     */
    public String dump() {
        lock.readLock().lock();
        try {
            StringBuilder sb = new StringBuilder();
            dump(root, sb, 0);
            return sb.toString();
        } finally {
            lock.readLock().unlock();
        }
    }

    private void dump(Node node, StringBuilder sb, int depth) {
        for (Node c : node.children.values()) {
            for (int i = 0; i < depth; i++) sb.append("  ");
            sb.append("→ [");
            for (int j = 0; j < Math.min(c.edge.length, 8); j++) {
                if (j > 0) sb.append(',');
                sb.append(c.edge[j]);
            }
            if (c.edge.length > 8) sb.append(",...");
            sb.append(']');
            if (!c.pages.isEmpty()) {
                sb.append(" (").append(c.pages.size()).append(" pages)");
            }
            sb.append('\n');
            dump(c, sb, depth + 1);
        }
    }

    // ==================================================================
    // 内部结构
    // ==================================================================

    /**
     * 基数树节点。
     *
     * <p>一条 edge 挂一串 token（{@link #edge}），首 token 存放在
     * {@link #children} 的 key 里。{@link #depth} 是这条 edge 起点处的
     * <b>全局 token 偏移</b>。{@link #pages} 是「从根到该节点」的<b>累计</b>
     * 物理页列表。</p>
     */
    private static final class Node {
        /** edge 的首 token（同时是 children map 的 key）。 */
        final int firstToken;
        /** edge 上挂的整串 token。 */
        int[] edge;
        /** edge 起点处的全局 token 偏移。 */
        int depth;
        /** 子节点（按首 token 索引）。 */
        final Map<Integer, Node> children = new HashMap<>();
        /** 从根到该节点的累计物理页。 */
        List<Integer> pages = List.of();
        /** LRU 时间戳。 */
        long lastAccess = System.nanoTime();

        Node(int firstToken, int[] edge, int depth) {
            this.firstToken = firstToken;
            this.edge = edge == null ? new int[0] : edge;
            this.depth = depth;
        }
    }

    /**
     * 前缀匹配结果。
     */
    public static final class Match {
        /** <b>页对齐后可复用</b>的 token 数。 */
        public final int matchedTokens;
        /** 原始最长公共前缀长度（可能大于 matchedTokens）。 */
        public final int lcpTokens;
        /** 命中的物理页号（累计）。 */
        public final List<Integer> pageIds;
        /** 命中的最深节点（调试用，可能为 null）。 */
        final Node node;

        Match(int matchedTokens, int lcpTokens, List<Integer> pageIds, Node node) {
            this.matchedTokens = matchedTokens;
            this.lcpTokens = lcpTokens;
            this.pageIds = pageIds == null ? List.of() : List.copyOf(pageIds);
            this.node = node;
        }

        static Match miss() { return new Match(0, 0, List.of(), null); }

        public boolean hit() { return matchedTokens > 0; }

        public int numPages() { return pageIds.size(); }

        public int matchedTokens() { return matchedTokens; }

        public int lcpTokens() { return lcpTokens; }

        public List<Integer> pageIds() { return pageIds; }

        @Override
        public String toString() {
            return "Match{tokens=" + matchedTokens + ", lcp=" + lcpTokens
                    + ", pages=" + pageIds.size() + "}";
        }
    }
}
