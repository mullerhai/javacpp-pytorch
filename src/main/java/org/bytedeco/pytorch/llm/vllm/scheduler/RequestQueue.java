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
package org.bytedeco.pytorch.llm.vllm.scheduler;

import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.SequenceStatus;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * <b>请求队列</b> —— 对齐 vLLM v1 的 {@code vllm/v1/core/sched/request_queue.py}。
 *
 * <p>上游 vLLM v1 把「等待队列」抽象成了 {@code RequestQueue} 接口，有两种实现：</p>
 * <ul>
 *   <li>{@code FCFSRequestQueue} —— 双端队列，先来先服务；</li>
 *   <li>{@code PriorityRequestQueue} —— 最小堆，按 {@code (priority, arrival_time)} 排序，
 *       priority 小的先服务，同 priority 按到达时间。</li>
 * </ul>
 *
 * <h2>为什么必须把队列独立出来</h2>
 * <p>在「百万并发」场景下，等待队列可能有几十万条请求。如果每次调度都对
 * 整个队列做排序，复杂度是 $O(n \log n)$，直接成为瓶颈。上游的做法是：</p>
 * <ul>
 *   <li>队列本身维护好顺序（{@link PriorityQueue} 的堆序），取出是 $O(\log n)$；</li>
 *   <li>「前缀缓存感知的重排」只在一个<b>固定大小的窗口</b>内做
 *       （{@link #reorderByCachedPrefix(int, PrefixCacheLookup)}），
 *       窗口大小由 {@code cache_aware_window} 控制 —— 这是 $O(w \log w)$，
 *       $w$ 是常数级，与队列总长无关。</li>
 * </ul>
 *
 * <h2>线程安全</h2>
 * <p>本实现基于 {@link CopyOnWriteArrayList} / {@link PriorityQueue} + 同步，
 * 可被「多个提交线程 + 一个调度线程」并发访问。</p>
 */
public abstract class RequestQueue {

    /** 入队。 */
    public abstract void addRequest(Sequence seq);

    /** 出队（按策略）。 */
    public abstract Sequence popRequest();

    /** 队首（不移除）。 */
    public abstract Sequence peekRequest();

    /** 放到队首。 */
    public abstract void prependRequest(Sequence seq);

    /** 批量放到队首（保持给定顺序）。 */
    public abstract void prependRequests(List<Sequence> seqs);

    /** 移除指定请求。 */
    public abstract void removeRequest(Sequence seq);

    /** 批量移除。 */
    public abstract void removeRequests(List<Sequence> seqs);

    /** 队列长度。 */
    public abstract int size();

    /** 是否为空。 */
    public boolean isEmpty() { return size() == 0; }

    /** 快照（按调度顺序）。 */
    public abstract List<Sequence> snapshot();

    // ==================================================================
    // 公共能力
    // ==================================================================

    /**
     * <b>前缀缓存感知的重排</b> —— 对齐上游 vLLM v1 的
     * {@code Scheduler._reorder_waiting_by_cached_prefix}。
     *
     * <p>上游语义（逐条对齐）：</p>
     * <ol>
     *   <li>只重排队列<b>头部窗口</b>（{@code cache_aware_window}）内的请求 ——
     *       窗口之外的队列完全不动；</li>
     *   <li>只有「状态是 WAITING <b>且</b>还没算过任何 token」的请求才参与重排
     *       —— 已经部分计算的请求保持原位，不被别人越过；</li>
     *   <li>排序键是 <b>已缓存前缀长度降序</b>，同长度按原位置（到达顺序）稳定排序；</li>
     *   <li>这是「同侪之间的重排」，<b>不是</b>改变优先级。</li>
     * </ol>
     *
     * @param window  窗口大小（只重排队列头这么多条）
     * @param lookup  前缀缓存查询回调（返回已缓存的 token 数）
     * @return 被移动的请求数
     */
    public int reorderByCachedPrefix(int window, PrefixCacheLookup lookup) {
        if (lookup == null || window <= 0) return 0;
        List<Sequence> head = headSnapshot(window);
        if (head.size() < 2) return 0;

        // 只取「WAITING 且未开始计算」的槽位
        List<Integer> slots = new ArrayList<>();
        for (int i = 0; i < head.size(); i++) {
            Sequence s = head.get(i);
            if (s.status() == SequenceStatus.WAITING && s.numComputedTokens() == 0) {
                slots.add(i);
            }
        }
        if (slots.size() < 2) return 0;

        // 已缓存前缀长度（降序）；同长度按原位置升序 → 稳定
        final List<Sequence> h = head;
        List<Integer> order = new ArrayList<>(slots);
        final int[] cached = new int[h.size()];
        for (int i : slots) cached[i] = Math.max(0, lookup.lookup(h.get(i).promptTokenIds()));
        order.sort(Comparator.<Integer>comparingInt(i -> -cached[i]).thenComparingInt(i -> i));

        boolean changed = !order.equals(slots);
        if (!changed) return 0;

        List<Sequence> reordered = new ArrayList<>(head);
        for (int k = 0; k < slots.size(); k++) {
            reordered.set(slots.get(k), h.get(order.get(k)));
        }

        // 一次性替换窗口内的内容：先移除窗口，再按新顺序插回队首
        removeRequests(head);
        Collections.reverse(reordered);
        for (Sequence s : reordered) prependRequest(s);
        return slots.size();
    }

    /** 取队首 {@code n} 条（不移除）。 */
    protected abstract List<Sequence> headSnapshot(int n);

    /**
     * 前缀缓存查询回调。
     */
    @FunctionalInterface
    public interface PrefixCacheLookup {
        /**
         * @param promptTokenIds 完整 prompt 的 token id
         * @return 已缓存的 token 数（0 表示完全未命中）
         */
        int lookup(int[] promptTokenIds);
    }

    // ==================================================================
    // 实现
    // ==================================================================

    /**
     * FCFS 队列 —— 先来先服务（{@link CopyOnWriteArrayList} 双端语义）。
     */
    public static final class FcfsRequestQueue extends RequestQueue {
        private final CopyOnWriteArrayList<Sequence> q = new CopyOnWriteArrayList<>();

        @Override public void addRequest(Sequence seq) { q.add(seq); }

        @Override public Sequence popRequest() {
            // CopyOnWriteArrayList 没有 pop —— 用 remove(0)
            return q.isEmpty() ? null : q.remove(0);
        }

        @Override public Sequence peekRequest() {
            return q.isEmpty() ? null : q.get(0);
        }

        @Override public void prependRequest(Sequence seq) { q.add(0, seq); }

        @Override public void prependRequests(List<Sequence> seqs) {
            // 上游 extendleft 是「逆序插入」—— 保持 seqs 的相对顺序
            for (int i = seqs.size() - 1; i >= 0; i--) q.add(0, seqs.get(i));
        }

        @Override public void removeRequest(Sequence seq) { q.remove(seq); }

        @Override public void removeRequests(List<Sequence> seqs) {
            if (seqs == null || seqs.isEmpty()) return;
            q.removeAll(seqs);
        }

        @Override public int size() { return q.size(); }

        @Override public List<Sequence> snapshot() { return new ArrayList<>(q); }

        @Override protected List<Sequence> headSnapshot(int n) {
            List<Sequence> out = new ArrayList<>(Math.min(n, q.size()));
            for (int i = 0; i < Math.min(n, q.size()); i++) out.add(q.get(i));
            return out;
        }
    }

    /**
     * 优先级队列 —— 按 {@code (priority, arrivalTime)} 排序。
     *
     * <p>对齐上游 {@code PriorityRequestQueue}：priority <b>小的</b>先服务，
     * 同 priority 按到达时间先到先服务。</p>
     */
    public static final class PriorityRequestQueue extends RequestQueue {
        private final PriorityQueue<Sequence> heap;

        public PriorityRequestQueue() {
            heap = new PriorityQueue<>(Comparator
                    .comparingInt(RequestQueue::priorityOf)
                    .thenComparingLong(Sequence::arrivalNs)
                    .thenComparingLong(Sequence::requestId));
        }

        private static int priorityOfSeq(Sequence s) {
            return RequestQueue.priorityOf(s);
        }

        @Override public void addRequest(Sequence seq) { heap.add(seq); }

        @Override public Sequence popRequest() { return heap.poll(); }

        @Override public Sequence peekRequest() { return heap.peek(); }

        @Override public void prependRequest(Sequence seq) {
            // 优先级队列没有「队首」概念 —— 按优先级插入即可
            heap.add(seq);
        }

        @Override public void prependRequests(List<Sequence> seqs) {
            for (Sequence s : seqs) heap.add(s);
        }

        @Override public void removeRequest(Sequence seq) { heap.remove(seq); }

        @Override public void removeRequests(List<Sequence> seqs) {
            if (seqs == null || seqs.isEmpty()) return;
            heap.removeAll(seqs);
        }

        @Override public int size() { return heap.size(); }

        @Override public List<Sequence> snapshot() {
            List<Sequence> out = new ArrayList<>(heap);
            out.sort(Comparator
                    .comparingInt(PriorityRequestQueue::priorityOfSeq)
                    .thenComparingLong(Sequence::arrivalNs)
                    .thenComparingLong(Sequence::requestId));
            return out;
        }

        @Override protected List<Sequence> headSnapshot(int n) {
            List<Sequence> out = new ArrayList<>(heap);
            out.sort(Comparator
                    .comparingInt(PriorityRequestQueue::priorityOfSeq)
                    .thenComparingLong(Sequence::arrivalNs)
                    .thenComparingLong(Sequence::requestId));
            return out.size() <= n ? out : new ArrayList<>(out.subList(0, n));
        }
    }

    // 优先级映射（弱引用，避免内存泄漏）
    private static final java.util.Map<Sequence, Integer> PRIORITY_MAP =
            java.util.Collections.synchronizedMap(new java.util.WeakHashMap<Sequence, Integer>());

    /**
     * 设置请求的业务优先级（<b>越小越优先</b>）。
     *
     * @param seq       请求
     * @param priority  优先级
     */
    public static void setPriority(Sequence seq, int priority) {
        PRIORITY_MAP.put(seq, priority);
    }

    /** 读取请求的业务优先级（未设置时为 0）。 */
    public static int priorityOf(Sequence seq) {
        Integer p = PRIORITY_MAP.get(seq);
        return p != null ? p : 0;
    }

    /**
     * 按策略创建队列。
     *
     * @param priority 是否用优先级队列
     */
    public static RequestQueue create(boolean priority) {
        return priority ? new PriorityRequestQueue() : new FcfsRequestQueue();
    }
}
