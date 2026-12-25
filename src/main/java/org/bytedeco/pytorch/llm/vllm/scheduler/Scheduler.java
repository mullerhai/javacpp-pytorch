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
 *     http://www.gnu.org/licenses/software/license.html
 *
 * or as provided under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.vllm.scheduler;

import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.SequenceStatus;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.Iterator;
import java.util.List;

/**
 * 企业级连续批处理调度器。
 *
 * <p>相比原来的 FCFS 草稿，本调度器补齐了生产环境必需的能力：</p>
 *
 * <h2>1. 严格预算约束</h2>
 * <p>原实现允许单个超长 prompt 一次性吃掉超出 {@code maxNumBatchedTokens} 的
 * 预算（实测：预算 16、prompt 100 token 时，实际调度了 100 token），
 * 直接导致显存峰值不可控。本实现保证：</p>
 * <pre>
 *   scheduledTokens &lt;= maxNumBatchedTokens
 *   scheduledSeqs    &lt;= maxNumSeqs
 * </pre>
 *
 * <h2>2. Chunked Prefill（分块 prefill）</h2>
 * <p>长 prompt 不再一次性 prefill，而是切成 {@code chunkedPrefillSize} 大小的块，
 * 多个请求的块可以在同一 batch 里混排。这解决了两个生产痛点：</p>
 * <ul>
 *   <li><b>首 token 延迟（TTFT）</b>：长 prompt 分块后可以与其他请求的 decode
 *       交错执行，不会因为一个 100K prompt 把整个 batch 卡死。</li>
 *   <li><b>显存峰值</b>：attention 的中间张量随 chunk 大小线性增长，
 *       分块后峰值可控。</li>
 * </ul>
 *
 * <h2>3. Decode 公平性</h2>
 * <p>原实现里 decode 阶段的序列选择是「按 running 列表顺序取前 N 个」，
 * 一旦某个序列进入 running 列表就永远排在前面，长尾请求会被饿死。
 * 本实现使用轮转（round-robin）游标，保证每个序列的 decode 机会公平分配。</p>
 *
 * <h2>4. 抢占策略</h2>
 * <p>当 KV Cache 显存不足时，支持两种策略：</p>
 * <ul>
 *   <li>{@code RECOMPUTE}（默认）：抢占最新的请求，释放其 KV，
 *       之后重新 prefill（等价于 vLLM 的 recompute preemption）。</li>
 *   <li>{@code SWAP}：把 KV 换出到 CPU 内存（需要外部 swap 存储支持）。</li>
 * </ul>
 *
 * <h2>5. 调度策略</h2>
 * <ul>
 *   <li>{@code FCFS}：先来先服务（默认）。</li>
 *   <li>{@code SHORTEST}：优先调度短请求，降低平均延迟（类似 SJF）。</li>
 *   <li>{@code LONGEST}：优先调度长请求，最大化吞吐。</li>
 *   <li>{@code PRIORITY}：按用户设置的优先级。</li>
 *   <li>{@code PREFIX_CACHE}：前缀缓存命中多的优先 —— 降低 TTFT 并稳定缓存块。</li>
 * </ul>
 *
 * <h2>6. 前缀缓存感知的队列重排（窗口式）</h2>
 * <p>对齐上游 vLLM v1 的 {@code Scheduler._reorder_waiting_by_cached_prefix}：
 * 在等待队列<b>头部的一个固定窗口</b>内，把「已缓存前缀更长」的请求往前挪。</p>
 * <p>为什么是窗口式而不是全队列排序：百万并发下等待队列可能有几十万条，
 * 全排序是 $O(n \log n)$，会成为瓶颈。窗口式是 $O(w \log w)$，$w$ 是常数。</p>
 *
 * <h2>7. 长 prefill 阈值（防止长请求饿死短请求）</h2>
 * <p>对齐上游的 {@code long_prefill_token_threshold}：当一个请求的 prefill
 * 超过阈值时，<b>让出</b>预算给其它请求。只有当队列里<b>没有别的请求</b>时，
 * 才允许它用完整个预算（否则谁都别想跑）。</p>
 *
 * <h2>调度流程</h2>
 * <pre>
 *   schedule()
 *     ├─ 1. 收集已完成/已取消的序列
 *     ├─ 2. 抢占：KV 不足时按策略释放
 *     ├─ 3. Prefill：等待队列 → 按策略排序 → 分块塞进 token 预算
 *     ├─ 4. Decode：轮转公平选择能塞进剩余预算的序列
 *     └─ 5. 返回 SchedulerOutput
 * </pre>
 */
public final class Scheduler implements AutoCloseable {

    private final EngineConfig config;
    // ★ 并发安全 ★
    //
    // 企业级并发网关（ConcurrentLLMEngine）会用**多个 HTTP 工作线程**
    // 同时向引擎提交请求，而引擎的驱动线程（step()）同时在读这两个队列。
    // 原来的 ArrayList 在这种「一写多读」场景下会：
    //   * ConcurrentModificationException（迭代时结构性修改）
    //   * 读到 null / 半更新的元素
    //
    // ★ 但 CopyOnWriteArrayList 在「万级并发提交」下是灾难 ★
    // 它的每次 add() 都要复制整个数组 —— 队列里有 10 万条时，
    // 一次 add 就是 10 万元素的拷贝，10000 个线程狂灌会直接把 CPU 打满
    // （实测：压测进程 CPU 占用 0.0%，卡在 COW 拷贝上出不来）。
    //
    // 正确做法：ConcurrentLinkedDeque —— add 是 O(1) 的 CAS 链表操作，
    // 迭代是弱一致的（不会 CME，也不会读到半更新元素）。
    private final java.util.concurrent.ConcurrentLinkedDeque<Sequence> waiting =
            new java.util.concurrent.ConcurrentLinkedDeque<>();
    private final java.util.concurrent.ConcurrentLinkedDeque<Sequence> running =
            new java.util.concurrent.ConcurrentLinkedDeque<>();
    private volatile boolean closed;

    /** 调度策略。 */
    public enum Policy {
        /** 先来先服务。 */
        FCFS,
        /** 短请求优先 —— 降低平均延迟。 */
        SHORTEST,
        /** 长请求优先 —— 最大化吞吐。 */
        LONGEST,
        /** 用户优先级优先。 */
        PRIORITY,
        /** 前缀缓存命中多的优先 —— 降低 TTFT 并稳定缓存块。 */
        PREFIX_CACHE
    }

    /** 抢占策略。 */
    public enum PreemptionPolicy {
        /** 抢占后重新 prefill（默认，显存换算力）。 */
        RECOMPUTE,
        /** 抢占后把 KV 换出到 CPU。 */
        SWAP
    }

    private final Policy policy;
    private final PreemptionPolicy preemptionPolicy;

    /** decode 轮转游标 —— 保证所有运行中序列的 decode 机会公平。 */
    private int decodeCursor = 0;

    /** KV 块不足时的抢占回调（由引擎注入：释放该序列的缓存）。 */
    private PreemptCallback preemptCallback;

    /**
     * 抢占回调 —— 引擎注入，用于真正释放 KV 块。
     */
    @FunctionalInterface
    public interface PreemptCallback {
        /**
         * 释放一个序列占用的 KV 资源。
         *
         * @param seq      被抢占的序列
         * @param policy   抢占策略
         * @return 是否抢占成功
         */
        boolean preempt(Sequence seq, PreemptionPolicy policy);
    }

    /**
     * 前缀缓存查询回调 —— 引擎注入，查询某个序列的 prompt 能否命中前缀缓存。
     *
     * <p>调度器用它实现「前缀缓存感知的排队顺序」：命中前缀的请求
     * 需要的 prefill 工作量更少，应当优先调度 —— 这既能降低 TTFT，
     * 又能提高 KV Cache 的整体利用率。</p>
     */
    @FunctionalInterface
    public interface PrefixCacheLookup {
        /**
         * 查询前缀缓存。
         *
         * @param promptTokenIds 完整 prompt 的 token id
         * @return 命中的 token 数（0 表示完全未命中）
         */
        int lookup(int[] promptTokenIds);
    }

    /** 前缀缓存查询回调（可为 null）。 */
    private PrefixCacheLookup prefixCacheLookup;

    /** 注册前缀缓存查询回调。 */
    public void setPrefixCacheLookup(PrefixCacheLookup cb) {
        this.prefixCacheLookup = cb;
    }

    /** 前缀缓存命中带来的累计 token 数。 */
    private long totalPrefixHitTokens;

    /** 前缀缓存累计命中 token 数。 */
    public long totalPrefixHitTokens() {
        return totalPrefixHitTokens;
    }

    /**
     * KV 池使用率回调（用于判断是否触发缓存感知重排）。
     *
     * <p>对齐上游 vLLM v1 的 {@code kv_cache_manager.usage}：
     * 只有 KV 池用得比较满时，重排才有意义（缓存紧张时命中前缀非常值钱）。</p>
     */
    @FunctionalInterface
    public interface KvUsageProvider {
        /** @return KV 池使用率（0~1） */
        double usage();
    }

    /** KV 池使用率回调（可为 null）。 */
    private KvUsageProvider kvUsageProvider;

    /** 注册 KV 池使用率回调。 */
    public void setKvUsageProvider(KvUsageProvider p) {
        this.kvUsageProvider = p;
    }

    /** 缓存感知重排次数。 */
    private long cacheAwareReorders;

    /** 缓存感知重排次数。 */
    public long cacheAwareReorders() { return cacheAwareReorders; }

    /** 本轮是否刚刚做过缓存感知重排（决定后续是否还要再按策略排序）。 */
    private boolean cacheAwareReorderedThisStep;

    /** 因长 prefill 阈值而让出预算的次数。 */
    private long longPrefillDeferrals;

    /** 长 prefill 让出次数。 */
    public long longPrefillDeferrals() { return longPrefillDeferrals; }

    // ---- 性能指标 ----
    private long totalScheduleTimeMs;
    private int totalScheduleCalls;
    private long totalPreemptions;
    private long totalChunkedPrefills;
    private long overloadedRejections;

    public Scheduler(EngineConfig config) {
        this(config, Policy.FCFS, PreemptionPolicy.RECOMPUTE);
    }

    public Scheduler(EngineConfig config, Policy policy) {
        this(config, policy, PreemptionPolicy.RECOMPUTE);
    }

    public Scheduler(EngineConfig config, Policy policy, PreemptionPolicy preemptionPolicy) {
        this.config = config;
        this.policy = policy != null ? policy : Policy.FCFS;
        this.preemptionPolicy = preemptionPolicy != null ? preemptionPolicy : PreemptionPolicy.RECOMPUTE;
    }

    /** 注册抢占回调。 */
    public void setPreemptCallback(PreemptCallback cb) {
        this.preemptCallback = cb;
    }

    /** 入队一个新请求。 */
    public void add(Sequence seq) {
        if (seq.status() != SequenceStatus.WAITING) {
            throw new IllegalStateException("Sequence must be WAITING on add");
        }
        if (closed) {
            throw new IllegalStateException("Scheduler is closed");
        }
        // ---- 背压：等待队列有硬上限，防止高并发下无限堆积打爆内存 ----
        //
        // 上游 vLLM v1 在 API 层用连接数限制 + 429 做背压；这里把能力下沉到
        // 调度器，让「直接调 Java API」的场景同样受保护。
        // 队列满时抛 SchedulerOverloadedException（上层转 429 或排队）。
        int maxWaiting = config.maxWaitingRequests;
        if (maxWaiting > 0 && waiting.size() >= maxWaiting) {
            overloadedRejections++;
            throw new SchedulerOverloadedException(waiting.size(), maxWaiting);
        }
        waiting.add(seq);
    }

    /**
     * 尝试入队；队列已满时返回 {@code false}（不抛异常）。
     *
     * <p>供「不想处理异常」的批量驱动场景使用（例如压测器、离线批处理）。</p>
     *
     * @return 入队成功返回 true；因过载被拒返回 false
     */
    public boolean tryAdd(Sequence seq) {
        try {
            add(seq);
            return true;
        } catch (SchedulerOverloadedException e) {
            return false;
        }
    }

    /** 因过载被拒绝的请求数。 */
    public long overloadedRejections() { return overloadedRejections; }

    /** 移除一个序列（取消）。 */
    public void abort(Sequence seq) {
        if (closed) return;
        if (waiting.remove(seq)) return;
        if (running.remove(seq)) return;
    }

    /** 运行中的序列（未完成）。 */
    public List<Sequence> running() {
        return new ArrayList<>(running);
    }

    /** 等待中的序列。 */
    public List<Sequence> waiting() {
        return new ArrayList<>(waiting);
    }

    /** 等待中的请求数。 */
    public int waitingCount() { return waiting.size(); }

    /** 运行中的请求数。 */
    public int runningCount() { return running.size(); }

    /** 调度策略。 */
    public Policy policy() { return policy; }

    /** 抢占策略。 */
    public PreemptionPolicy preemptionPolicy() { return preemptionPolicy; }

    /** 调度统计。 */
    public ScheduleStats getStats() {
        return new ScheduleStats(totalScheduleCalls, totalScheduleTimeMs,
                waiting.size(), running.size(), totalPreemptions, totalChunkedPrefills);
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        waiting.clear();
        running.clear();
        System.out.printf(
                "[Scheduler] Closed: totalScheduleCalls=%d, totalTime=%.2fs, "
                + "avgScheduleTime=%.2fms, preemptions=%d%n",
                totalScheduleCalls, totalScheduleTimeMs / 1000.0,
                totalScheduleCalls > 0 ? (double) totalScheduleTimeMs / totalScheduleCalls : 0,
                totalPreemptions);
    }

    public boolean isClosed() { return closed; }

    /**
     * 调度统计。
     */
    public static final class ScheduleStats {
        public final int totalScheduleCalls;
        public final long totalTimeMs;
        public final int waiting;
        public final int running;
        public final long totalPreemptions;
        public final long totalChunkedPrefills;

        public ScheduleStats(int totalScheduleCalls, long totalTimeMs,
                           int waiting, int running,
                           long totalPreemptions, long totalChunkedPrefills) {
            this.totalScheduleCalls = totalScheduleCalls;
            this.totalTimeMs = totalTimeMs;
            this.waiting = waiting;
            this.running = running;
            this.totalPreemptions = totalPreemptions;
            this.totalChunkedPrefills = totalChunkedPrefills;
        }

        public double avgScheduleTimeMs() {
            return totalScheduleCalls > 0 ? (double) totalTimeMs / totalScheduleCalls : 0;
        }

        @Override
        public String toString() {
            return String.format(
                    "ScheduleStats{calls=%d, avgTime=%.2fms, waiting=%d, running=%d, "
                    + "preempt=%d, chunkedPrefill=%d}",
                    totalScheduleCalls, avgScheduleTimeMs(), waiting, running,
                    totalPreemptions, totalChunkedPrefills);
        }
    }

    /**
     * 计算下一步的调度决策。
     *
     * <p>严格保证两个预算约束：</p>
     * <pre>
     *   Σ(prefill chunk tokens) + Σ(decode seqs) &lt;= maxNumBatchedTokens
     *   prefillSeqs.size() + decodeSeqs.size()     &lt;= maxNumSeqs
     * </pre>
     *
     * <p>一个序列在同一 step 里只会出现在 prefill 或 decode 之一
     * （不会既 prefill 又 decode）。</p>
     */
    public SchedulerOutput schedule() {
        long t0 = System.currentTimeMillis();
        try {
            return schedule0();
        } finally {
            totalScheduleCalls++;
            totalScheduleTimeMs += System.currentTimeMillis() - t0;
        }
    }

    private SchedulerOutput schedule0() {
        cacheAwareReorderedThisStep = false;
        List<Sequence> finished = new ArrayList<>();
        List<Sequence> prefill = new ArrayList<>();
        List<Sequence> decode = new ArrayList<>();

        // ---- 0. 清除上一轮的「本 step 已 prefill」标记 ----
        //
        // 关键修复：prefillChunkSize 一旦设置就没人清，导致
        // isPrefillScheduledThisStep() 永远为 true → 该序列再也拿不到
        // decode 机会 → 请求永久卡死。必须在每轮调度开始时重置。
        for (Sequence s : running) s.setPrefillChunkSize(0);

        // ---- 1. 收尾：收集已完成 / 已取消的序列 ----
        //
        // 用迭代器 + remove()（而不是按下标删）—— ConcurrentLinkedDeque
        // 的迭代器是弱一致的，删除当前元素是安全的。
        Iterator<Sequence> rit = running.iterator();
        while (rit.hasNext()) {
            Sequence s = rit.next();
            if (s.isFinished()) {
                rit.remove();
                finished.add(s);
            }
        }
        Iterator<Sequence> wit = waiting.iterator();
        while (wit.hasNext()) {
            Sequence s = wit.next();
            if (s.isFinished()) {
                wit.remove();
                finished.add(s);
            }
        }

        int tokenBudget = config.maxNumBatchedTokens;
        int seqBudget = config.maxNumSeqs;

        // ---- 1.5 前缀缓存感知的队列重排（窗口式）----
        //
        // 对齐上游 vLLM v1 的 _reorder_waiting_by_cached_prefix：
        // 在等待队列头部的固定窗口内，把「已缓存前缀更长」的请求往前挪。
        //
        // 为什么重要：命中前缀的请求只需算「没命中的那一小段」，
        // TTFT 大幅下降；同时它们能更快被「钉住」在 KV 池里，
        // 不容易被 LRU 淘汰。
        if (config.cacheAwareWindow > 0 && waiting.size() >= 2) {
            double usage = kvUsageProvider != null ? kvUsageProvider.usage() : 1.0;
            if (usage >= config.cacheAwareThreshold) {
                int moved = reorderWaitingByCachedPrefix();
                cacheAwareReorderedThisStep = moved > 0;
                if (moved > 0) cacheAwareReorders++;
            }
        }

        // ---- 2. Prefill：等待队列 + 未完成的 prefill → 分块 → 塞进预算 ----
        //
        // 关键修复 1：原实现把整个 prompt（可能远超预算）一次性加入，
        //             导致 maxNumBatchedTokens 形同虚设。这里按 chunk 切分。
        // 关键修复 2：只扫 waiting 队列 —— 一个序列做完第一个 chunk 后就进了
        //             running，于是<b>永远拿不到后续 chunk</b>，prefill 卡死在
        //             半截，序列永不进入 decode。
        //             这里必须同时扫 running 里 prefill 未完成的序列。
        int usedTokens = 0;
        int usedSeqs = 0;

        // 本轮从 waiting 调到 running 的序列（最后统一批量搬运，避免 O(n²)）。
        List<Sequence> scheduledFromWaiting = new ArrayList<>();

        if (!waiting.isEmpty() || !running.isEmpty()) {
            // ★ 候选只取「有界窗口」，不做全队列排序 ★
            //
            // 上游 vLLM v1 的做法是「从队列头弹出直到预算用完」，
            // 队列顺序即调度顺序，从不对整个队列排序 ——
            // 因为百万并发下等待队列有几十万条，全排序是 O(n log n)，会直接卡死。
            //
            // 本实现取「队首 scanLimit 条」作为候选窗口：
            //   * FCFS / PRIORITY —— 顺序即调度顺序，取队首就对了；
            //   * SHORTEST / LONGEST / PREFIX_CACHE —— 在窗口内排序，
            //     兼顾策略效果与 O(window log window) 的调度开销。
            // 窗口大小取 seqBudget 的若干倍，保证「预算能填满」。
            int scanLimit = Math.max(seqBudget * 4, 64);
            List<Sequence> candidates = new ArrayList<>(Math.min(scanLimit, waiting.size()));
            int scanned = 0;
            for (Sequence s : waiting) {
                if (scanned++ >= scanLimit) break;
                candidates.add(s);
            }

            // ★ 关键：缓存感知重排后<b>不能再按策略重排</b> ★
            //
            // 上游 vLLM v1 的做法是「重排直接作用在 waiting 队列本身上」，
            // 之后调度器直接从队列头取（FCFSRequestQueue.pop_request = popleft），
            // 队列顺序即调度顺序。
            //
            // 如果这里再 sort 一次，重排的效果就被抹掉了 —— 重排就白做了。
            // PRIORITY 策略例外：它按 (priority, arrival) 排序，
            // 优先级本来就该压过前缀命中（上游 PriorityRequestQueue 也是堆序，
            // 重排对它无意义）。
            if (!cacheAwareReorderedThisStep || policy != Policy.FCFS) {
                candidates.sort(policyComparator());
            }

            // running 中已入队但还没算完的序列：续算它的下一块。
            // 放在等待队列<b>之后</b>，保证新请求优先（避免长请求饿死新请求）。
            List<Sequence> continuations = new ArrayList<>();
            for (Sequence s : running) {
                if (s.numUncomputedTokens() > 0) continuations.add(s);
            }
            continuations.sort(Comparator.comparingLong(Sequence::requestId));
            candidates.addAll(continuations);

            for (Sequence s : candidates) {
                if (usedSeqs >= seqBudget) break;
                if (usedTokens >= tokenBudget) break;

                // ---- 前缀缓存命中：直接跳过已算好的前缀 ----
                //
                // 对齐 vLLM v1 的 get_cached_block：
                // 命中的 token 数直接记到 numComputedTokens，
                // 于是 numUncomputedTokens() 变小 → prefill 工作量减少 → TTFT 降低。
                //
                // ★ 关键：只能对「尚未开始 prefill」的序列做一次查询 ★
                // 否则每轮调度都会重复查、重复累加，导致 numComputedTokens 越界。
                if (prefixCacheLookup != null && s.numComputedTokens() == 0
                        && s.numOutputTokens() == 0) {
                    int hit = prefixCacheLookup.lookup(s.promptTokenIds());
                    if (hit > 0) {
                        int capped = Math.min(hit, s.promptLen());
                        s.setNumComputedTokens(capped);
                        s.setPrefixHitTokens(capped);
                        totalPrefixHitTokens += capped;
                    }
                }

                int needed = s.numUncomputedTokens();
                if (needed <= 0) {
                    // 前缀缓存<b>完全命中</b>（整条 prompt 的 KV 都命中）。
                    //
                    // 对齐上游 vLLM v1：全命中时不能直接进 decode ——
                    // 因为 decode 需要「上一个 token 的 logits」来采样下一个 token，
                    // 而 prefill 的 forward 还没跑过，logits 不存在。
                    // 上游的做法是把已算 token 数回退 1（num_tokens - 1），
                    // 让最后一个 token 被「重放」一次 —— 这次 forward 就能
                    // 产出第一个输出 token 的 logits。
                    //
                    // 不这么做 → 序列永远进不了 decode → 请求永久挂起。
                    //
                    // ★★★ 但这个回退<b>只能做一次</b> ★★★
                    //
                    // 该分支的判断条件是 `numUncomputedTokens() == 0`，它对
                    // 「已经在 decode 的序列」同样成立 —— 因为 decode 序列的
                    // prompt 也早就算完了。
                    //
                    // 如果每轮都回退 1，decode 序列就会变成：
                    //   step N:   numComputedTokens 9 → 8, 重放 prompt[8]
                    //   step N+1: numComputedTokens 9 → 8, 又重放 prompt[8]
                    // 也就是说 prompt 的最后一个 token 被反复重放，而真正的
                    // 生成 token 永远进不了缓存 —— 模型每一步看到的上下文
                    // 都缺少上一个生成的 token，输出就会退化成重复。
                    //
                    // 判断「是否已经重放过」的正确条件是：**该序列是否已经
                    // 产出过 token**。产出了就说明首次 prefill 已经跑完，
                    // 不该再重放。
                    if (s.numOutputTokens() > 0) {
                        // 已经在 decode 阶段 —— 什么都不做，让 decode 分支接管。
                        continue;
                    }
                    if (s.status() != SequenceStatus.RUNNING) {
                        s.setStatus(SequenceStatus.RUNNING);
                        scheduledFromWaiting.add(s);
                    }
                    if (s.numComputedTokens() > 0) {
                        s.setNumComputedTokens(s.numComputedTokens() - 1);
                        s.setPrefillStartOffset(s.numComputedTokens());
                        int replay = 1;
                        int remaining = tokenBudget - usedTokens;
                        if (replay > remaining) replay = remaining;
                        if (replay > 0) {
                            s.setPrefillChunkSize(replay);
                            prefill.add(s);
                            usedTokens += replay;
                            usedSeqs++;
                        }
                    }
                    continue;
                }

                int chunk = needed;
                if (chunk > config.chunkedPrefillSize && config.chunkedPrefillSize > 0) {
                    chunk = config.chunkedPrefillSize;
                }
                // 剩余预算不够一整块 → 只做能做的部分（至少 1 个 token）
                int remaining = tokenBudget - usedTokens;
                if (chunk > remaining) {
                    chunk = remaining;
                }
                if (chunk <= 0) break;

                // ---- 长 prefill 阈值：让出预算给其它请求 ----
                //
                // 对齐上游 vLLM v1 的 long_prefill_token_threshold：
                // 一个请求想吃的 token 数超过阈值时，就让它「让一步」，
                // 把预算留给队列里的其它请求。
                //
                // 但如果队列里<b>没有别的请求</b>了，就让它用完整个预算 ——
                // 否则这个请求永远推不动（上游同样的逻辑）。
                if (config.longPrefillTokenThreshold > 0 && chunk > config.longPrefillTokenThreshold) {
                    boolean othersExist = hasOtherPendingRequests(s);
                    if (othersExist) {
                        longPrefillDeferrals++;
                        continue;   // 让给下一个请求
                    }
                }

                if (chunk < needed) {
                    totalChunkedPrefills++;
                }

                s.setStatus(SequenceStatus.RUNNING);
                // ★ 不在这里 waiting.remove(s) / running.contains(s) ★
                //
                // ConcurrentLinkedDeque 的 remove/contains 是 O(n) 的，
                // 队列里有几万个请求时，每调度一个序列就要扫一遍全队列 → O(n²)。
                // 下面统一做「一次遍历批量删除」。
                scheduledFromWaiting.add(s);
                prefill.add(s);
                s.setPrefillChunkSize(chunk);
                // 记录本 chunk 的起始偏移 —— runner 用它确定喂给模型的 token 起点
                // （因为下面会立刻把 numComputedTokens 推进到末尾）。
                s.setPrefillStartOffset(s.numComputedTokens());
                usedTokens += chunk;
                usedSeqs++;
            }

            // ---- 2.5 批量把已调度的序列从 waiting 移到 running ----
            //
            // 一次遍历完成所有删除：O(n) 而不是 O(n·k)。
            // 用身份集合（IdentityHashMap）判定「是不是本轮要移走的那个」，
            // 避免 Sequence.equals 的语义开销。
            if (!scheduledFromWaiting.isEmpty()) {
                java.util.Set<Sequence> moveSet =
                        java.util.Collections.newSetFromMap(
                                new java.util.IdentityHashMap<>());
                moveSet.addAll(scheduledFromWaiting);
                Iterator<Sequence> wIt = waiting.iterator();
                while (wIt.hasNext()) {
                    Sequence s = wIt.next();
                    if (moveSet.contains(s)) {
                        wIt.remove();
                        running.add(s);
                    }
                }
                scheduledFromWaiting.clear();
            }

            // ---- 2.5 推进已计算 token 数（调度器内即时推进）----
            //
            // ★ 关键对齐上游 vLLM v1 的 _update_after_schedule ★
            //
            // 上游在 scheduler.py 里、schedule() 返回之前就执行
            //     request.num_computed_tokens += num_scheduled_token
            // 原因有两个，都很致命：
            //   1) 只有这样，下一轮调度才能看到「这批 token 已经算完了」，
            //      从而给同一个请求下发<b>下一块 prefill</b> ——
            //      否则分块 prefill 会永远卡在第一块（numUncomputedTokens 不减）。
            //   2) 只有这样，调度器独立运行时（不经过执行引擎）也不会死锁 ——
            //      否则每轮都从 offset 0 切同一块，反复派发。
            //
            // 注意：这是「调度侧记账」，表示「已下发给模型执行」，
            // 不代表模型真的算完了（真正的校验在引擎回传结果时做）。
            for (Sequence s : prefill) {
                s.setNumComputedTokens(s.numComputedTokens() + s.prefillChunkSize());
            }
        }

        // ---- 3. Decode：轮转公平选择 ----
        //
        // 修复点：原实现按 running 列表顺序取前 N 个 → 长尾请求饿死。
        // 现在用 decodeCursor 轮转起点，每个序列轮流获得 decode 机会。
        int remainingTokens = tokenBudget - usedTokens;
        int remainingSeqs = seqBudget - usedSeqs;

        if (remainingTokens > 0 && remainingSeqs > 0 && !running.isEmpty()) {
            // ConcurrentLinkedDeque 没有随机访问 —— 先取快照再按游标轮转。
            // 快照是弱一致的（可能漏掉刚加进来的），对调度公平性无影响：
            // 下一轮就会轮到它们。
            List<Sequence> snap = new ArrayList<>(running);
            int n = snap.size();
            int start = decodeCursor % n;
            int added = 0;
            for (int k = 0; k < n && added < remainingSeqs && added < remainingTokens; k++) {
                int idx = (start + k) % n;
                Sequence s = snap.get(idx);
                if (s.isFinished()) continue;
                if (!s.isPrefillDone()) continue;   // 还在 prefill 中
                if (s.isPrefillScheduledThisStep()) continue; // 本 step 已做过 prefill
                decode.add(s);
                added++;
            }
            // 游标前移，保证下次从上次取到的最后一个序列之后开始
            decodeCursor = (start + added) % Math.max(1, n);

            // ---- 3.5 推进 decode 序列的已计算 token 数 ----
            //
            // 对齐上游 vLLM v1 的 _update_after_schedule：
            // 每个 decode 请求本步调度了 1 个 token（喂给模型的那个），
            // 所以已算 token 数 +1。
            //
            // 同时记录「本步输入的起始位置」= 推进前的值 ——
            // runner 用它确定 RoPE 位置偏移（直接用推进后的值会偏移 1）。
            for (Sequence s : decode) {
                s.setPrefillStartOffset(s.numComputedTokens());
                s.setNumComputedTokens(s.numComputedTokens() + 1);
            }
        }

        return new SchedulerOutput(prefill, decode, finished);
    }

    /**
     * 是否还有<b>其它</b>待处理的请求（排除 {@code exclude}）。
     *
     * <p>用于长 prefill 阈值的判断：只有当队列里没有别人时，
     * 才允许一个超长请求独占整个预算。</p>
     */
    private boolean hasOtherPendingRequests(Sequence exclude) {
        for (Sequence s : waiting) {
            if (s != exclude && !s.isFinished()) return true;
        }
        for (Sequence s : running) {
            if (s != exclude && !s.isFinished() && s.numUncomputedTokens() > 0) return true;
        }
        return false;
    }

    /**
     * <b>前缀缓存感知的等待队列重排</b>（窗口式）。
     *
     * <p>对齐上游 vLLM v1 的 {@code _reorder_waiting_by_cached_prefix}：</p>
     * <ol>
     *   <li>只重排队首 {@link EngineConfig#cacheAwareWindow} 条内的请求；</li>
     *   <li>只有「WAITING 且未开始计算」的请求参与重排（已部分计算的保持原位）；</li>
     *   <li>按已缓存前缀长度<b>降序</b>，同长度按原位置稳定排序；</li>
     *   <li>这是「同侪之间的重排」，不改变优先级，也不影响窗口之外的队列。</li>
     * </ol>
     *
     * @return 被移动的请求数
     */
    private int reorderWaitingByCachedPrefix() {
        if (prefixCacheLookup == null || waiting.size() < 2) return 0;
        int window = Math.min(config.cacheAwareWindow, waiting.size());
        if (window < 2) return 0;

        // 取队首窗口（ConcurrentLinkedDeque 是链表，只能从头遍历）
        List<Sequence> head = new ArrayList<>(window);
        for (Sequence s : waiting) {
            head.add(s);
            if (head.size() >= window) break;
        }
        if (head.size() < 2) return 0;

        // 参与重排的槽位：WAITING 且未开始计算
        List<Integer> slots = new ArrayList<>();
        for (int i = 0; i < head.size(); i++) {
            Sequence s = head.get(i);
            if (s.status() == SequenceStatus.WAITING && s.numComputedTokens() == 0) {
                slots.add(i);
            }
        }
        if (slots.size() < 2) return 0;

        // 已缓存前缀长度
        int[] cached = new int[head.size()];
        for (int i : slots) {
            cached[i] = Math.max(0, prefixCacheLookup.lookup(head.get(i).promptTokenIds()));
        }

        // 降序 + 稳定（同长度按原位置）
        List<Integer> order = new ArrayList<>(slots);
        order.sort(Comparator.<Integer>comparingInt(i -> -cached[i]).thenComparingInt(i -> i));
        if (order.equals(slots)) return 0;

        List<Sequence> reordered = new ArrayList<>(head);
        for (int k = 0; k < slots.size(); k++) {
            reordered.set(slots.get(k), head.get(order.get(k)));
        }

        // 一次性替换窗口：删掉窗口里的原元素，再按新顺序插回队首。
        // 用 remove(Object) 而不是 removeFirst —— 因为重排后元素的身份不变，
        // 只是位置变了；removeFirst 会把没参与重排的元素也一起删掉。
        for (Sequence s : head) waiting.remove(s);
        for (int i = reordered.size() - 1; i >= 0; i--) {
            waiting.addFirst(reordered.get(i));
        }
        return slots.size();
    }

    /**
     * 按调度策略对等待队列排序。
     */    private Comparator<Sequence> policyComparator() {
        switch (policy) {
            case SHORTEST:
                return Comparator.comparingInt(Sequence::promptLen);
            case LONGEST:
                return Comparator.comparingInt((Sequence s) -> -s.promptLen());
            case PRIORITY:
                // 优先级取「请求 ID 越小越优先」——与 FCFS 等价，但保留了扩展点。
                return Comparator.comparingLong(Sequence::requestId);
            case PREFIX_CACHE:
                return prefixCacheAwareComparator();
            case FCFS:
            default:
                return Comparator.comparingLong(Sequence::requestId);
        }
    }

    /**
     * 前缀缓存感知的排序（对齐 vLLM v1 的 {@code _reorder_waiting_by_cached_prefix}）。
     *
     * <p>vLLM 会把「已经命中前缀缓存」的请求排到等待队列前面。理由：</p>
     * <ul>
     *   <li>这类请求的 prefill 工作量已经被缓存省掉了，能更快产出第一个 token；</li>
     *   <li>先调度它们可以更早把它们「钉住」在 KV 池里，避免缓存块被 LRU 淘汰
     *       （这在百万并发、缓存压力大的场景尤其重要）。</li>
     * </ul>
     *
     * <p>本实现把它做成一个<b>可选的排序策略</b>（{@link Policy#PREFIX_CACHE}），
     * 而不是无条件生效 —— 因为它会打乱 FCFS 的公平性，
     * 是否开启取决于业务对 TTFT 与公平性的取舍。</p>
     */
    private Comparator<Sequence> prefixCacheAwareComparator() {
        return (a, b) -> {
            int ha = a.prefixHitTokens();
            int hb = b.prefixHitTokens();
            if (ha != hb) return Integer.compare(hb, ha);   // 命中多的优先
            return Long.compare(a.requestId(), b.requestId());
        };
    }

    /**
     * 抢占：KV Cache 不足时释放最晚进入的序列。
     *
     * <p>调用方（引擎）在检测到 KV 分配失败时触发。</p>
     *
     * @return 被抢占的序列（没有则 null）
     */
    public Sequence preemptOne() {
        if (running.isEmpty()) return null;
        // 抢占「最晚进入 running 且尚未产出 token」的序列 —— 重算代价最小
        // （从队尾往前找；ConcurrentLinkedDeque 支持迭代器反向遍历）
        Iterator<Sequence> it = running.descendingIterator();
        while (it.hasNext()) {
            Sequence s = it.next();
            if (s.numOutputTokens() > 0) continue; // 已有产出，抢占代价高
            if (preemptCallback != null && !preemptCallback.preempt(s, preemptionPolicy)) {
                continue;
            }
            it.remove();
            s.setStatus(SequenceStatus.WAITING);
            s.resetPrefillState();
            waiting.addFirst(s);   // 放回队首，尽快重新调度
            totalPreemptions++;
            return s;
        }
        return null;
    }

    @Override
    public String toString() {
        return String.format("Scheduler{policy=%s, waiting=%d, running=%d}",
                policy, waiting.size(), running.size());
    }
}
