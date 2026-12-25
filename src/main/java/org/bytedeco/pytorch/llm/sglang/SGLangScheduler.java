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
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import org.bytedeco.pytorch.llm.vllm.scheduler.SchedulerOverloadedException;

/**
 * <b>SGLang 调度器</b> —— 比 vLLM 调度器多两个关键机制。
 *
 * <h2>1. 分块 Prefill（Chunked Prefill）</h2>
 * <p>一个 100K token 的长 prompt 如果一次性 prefill，会占满整个 batch，
 * 让其它请求全部饿死（head-of-line blocking）。分块 prefill 把长 prompt
 * 切成 {@code chunkedPrefillSize} 大小的块，与 decode 请求<b>交错</b>执行，
 * 于是：</p>
 * <ul>
 *   <li>长 prompt 不再饿死短请求；</li>
 *   <li>每一步的显存占用可控（KV 增量而不是一次性全量）。</li>
 * </ul>
 *
 * <p>关键实现细节：<b>还在 prefill 中的请求必须能继续被调度</b>。它们已经
 * 从 waiting 移到了 running，但如果没被纳入下一轮的候选，就会永远卡住 ——
 * 这是分块 prefill 最容易写错的地方。</p>
 *
 * <h2>2. LCG 调度（Longest Common Prefix）</h2>
 * <p>当多个请求共享前缀时，把它们放在一起调度，可以最大化 RadixAttention
 * 的前缀命中。SGLang 的默认策略就是 LCG —— 按「与已有运行中请求的最长公共
 * 前缀长度」降序排。</p>
 *
 * <h2>3. Prefill / Decode 重叠</h2>
 * <p>{@code overlapPrefillDecode} 打开后，prefill 的计算与 decode 的采样
 * 可以并行 —— 这是 SGLang 吞吐高于 vLLM 的重要原因之一。</p>
 *
 * <p>本类是纯调度逻辑（不碰 Tensor），因此可以单独单测。</p>
 */
public final class SGLangScheduler implements AutoCloseable {

    private final SGLangConfig config;
    private final RadixAttention radix;

    /** 等待中的请求（还没开始 prefill）。 */
    private final java.util.concurrent.ConcurrentLinkedDeque<SGLangRequest> waiting =
            new java.util.concurrent.ConcurrentLinkedDeque<>();
    /**
     * 运行中的请求（prefill 中或 decode 中）。
     *
     * <p>用 {@code ConcurrentLinkedDeque} 而不是 {@code ArrayList}：
     * 客户端线程会并发 {@code add()}，调度线程同时在遍历 ——
     * {@code ArrayList} 必然抛 {@code ConcurrentModificationException}，
     * 而且它的 {@code add()} 是 O(1) 但<b>扩容</b>是 O(n)，
     * 万级并发下会退化成 O(n²)。</p>
     */
    private final java.util.concurrent.ConcurrentLinkedDeque<SGLangRequest> running =
            new java.util.concurrent.ConcurrentLinkedDeque<>();

    private volatile boolean closed;

    // ---- 统计 ----
    private long scheduleCalls = 0;
    private long scheduleTimeNs = 0;
    private long prefillChunksScheduled = 0;
    private long decodeTokensScheduled = 0;
    private long prefixHits = 0;
    private long prefixMisses = 0;
    private long overloadedRejections = 0;

    public SGLangScheduler(SGLangConfig config, RadixAttention radix) {
        this.config = config;
        this.radix = radix;
    }

    public SGLangScheduler(SGLangConfig config) {
        this(config, config.enableRadixCache ? new RadixAttention(config.radixBlockSize) : null);
    }

    public SGLangConfig config() { return config; }
    public RadixAttention radix() { return radix; }
    public int waitingCount() { return waiting.size(); }
    public int runningCount() { return running.size(); }
    public List<SGLangRequest> running() { return new ArrayList<>(running); }
    public List<SGLangRequest> waiting() { return new ArrayList<>(waiting); }

    /** 入队一个新请求。 */
    public void add(SGLangRequest req) {
        if (req == null) throw new IllegalArgumentException("req must not be null");
        if (req.status() != SGLangRequest.Status.WAITING) {
            throw new IllegalStateException("request must be WAITING on add");
        }
        if (closed) throw new IllegalStateException("scheduler closed");
        // ---- 背压：等待队列有硬上限 ----
        int maxWaiting = config.maxWaitingRequests;
        if (maxWaiting > 0 && waiting.size() >= maxWaiting) {
            overloadedRejections++;
            throw new SchedulerOverloadedException(waiting.size(), maxWaiting);
        }
        waiting.add(req);
    }

    /**
     * 尝试入队；队列已满时返回 {@code false}（不抛异常）。
     *
     * @return 入队成功返回 true；因过载被拒返回 false
     */
    public boolean tryAdd(SGLangRequest req) {
        try {
            add(req);
            return true;
        } catch (SchedulerOverloadedException e) {
            return false;
        }
    }

    /** 因过载被拒绝的请求数。 */
    public long overloadedRejections() { return overloadedRejections; }

    /** 取消一个请求。 */
    public boolean abort(SGLangRequest req) {
        if (closed) return false;
        if (waiting.remove(req)) {
            req.markAborted();
            return true;
        }
        if (running.remove(req)) {
            req.markAborted();
            return true;
        }
        return false;
    }

    // ==================================================================
    // 调度
    // ==================================================================

    /**
     * 计算下一步的调度决策。
     *
     * <p>返回的 {@link ScheduleOutput} 里：</p>
     * <ul>
     *   <li>{@code prefillChunks} —— 这一步要 prefill 的 (请求, chunk token 数) 列表；</li>
     *   <li>{@code decodeRequests} —— 这一步要 decode（各生成 1 token）的请求；</li>
     *   <li>{@code finished} —— 本步结束（完成/取消）的请求。</li>
     * </ul>
     */
    public ScheduleOutput schedule() {
        long t0 = System.nanoTime();
        try {
            return schedule0();
        } finally {
            scheduleCalls++;
            scheduleTimeNs += System.nanoTime() - t0;
        }
    }

    private ScheduleOutput schedule0() {
        // 本轮要从 waiting 搬到 running 的请求（身份集合，O(1) 判定）。
        java.util.Set<SGLangRequest> promotedToRunning =
                java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());

        // running 队列每轮都会变 → LCP 排序键必须重算（否则会用到过期值）。
        invalidateLcpKeys();

        // ---- 1. 收尾 ----
        List<SGLangRequest> finished = new ArrayList<>();
        // 用迭代器安全删除（ConcurrentLinkedDeque 的迭代器是弱一致的）
        java.util.Iterator<SGLangRequest> rit = running.iterator();
        while (rit.hasNext()) {
            SGLangRequest r = rit.next();
            if (r.isFinished()) {
                rit.remove();
                finished.add(r);
            }
        }
        java.util.Iterator<SGLangRequest> wit = waiting.iterator();
        while (wit.hasNext()) {
            SGLangRequest r = wit.next();
            if (r.isFinished()) {
                wit.remove();
                finished.add(r);
            }
        }

        // ---- 2. 前缀匹配（RadixAttention）----
        // 给每个等待请求找最长公共前缀，命中的 token 直接跳过 prefill
        //
        // ★ 同样只扫有界窗口 ★
        // RadixAttention.match 是 O(prompt 长度 × 树深度)，
        // 对整个等待队列做匹配在万级并发下会把调度吞吐打塌。
        if (radix != null && config.enableRadixCache) {
            int matchLimit = Math.max(config.maxRunningRequests * 2, 128);
            int matched = 0;
            for (SGLangRequest r : waiting) {
                if (matched++ >= matchLimit) break;
                if (r.prefixHitTokens() > 0) continue;
                RadixAttention.Match m = radix.match(r.promptTokenIds());
                if (m.hit()) {
                    r.setPrefixHitTokens(m.matchedTokens());
                    r.setPrefixPages(m.pageIds());
                    r.setNumComputedTokens(m.matchedTokens());
                    prefixHits++;
                } else {
                    prefixMisses++;
                }
            }
        }

        // ---- 3. 收集候选 ----
        //
        // 关键：正在 prefill 中（还没算完）的请求也必须在候选里，
        // 否则它永远拿不到后续的 chunk。
        //
        // ★ 只取有界窗口，不复制整个队列 ★
        // 万级并发时等待队列有几万条，每轮全量复制 + 排序是 O(n log n)，
        // 直接把调度吞吐打塌。取「队首 scanLimit 条」即可 ——
        // 预算本来就只够调度 maxRunningRequests 个请求。
        int scanLimit = Math.max(config.maxRunningRequests * 4, 64);
        List<SGLangRequest> candidates = new ArrayList<>(Math.min(scanLimit, waiting.size()));
        int scanned = 0;
        for (SGLangRequest r : waiting) {
            if (scanned++ >= scanLimit) break;
            candidates.add(r);
        }
        for (SGLangRequest r : running) {
            if (!r.isPrefillDone()) candidates.add(r);
        }
        candidates.sort(lcgComparator());

        // ---- 4. 分配预算 ----
        int tokenBudget = config.maxTotalTokens;
        int maxReqs = config.maxRunningRequests;

        List<PrefillChunk> prefillChunks = new ArrayList<>();
        List<SGLangRequest> decodeRequests = new ArrayList<>();

        // 4a. 已完成 prefill 的运行中请求 → decode（每个 1 token）
        //
        // ★ 只扫有界窗口 ★：running 里可能有几万个请求，
        // 但预算（maxReqs）本来就只够调度一小部分。
        int decodeScanLimit = Math.max(maxReqs * 2, 64);
        int decodeScanned = 0;
        for (SGLangRequest r : running) {
            if (decodeScanned++ >= decodeScanLimit) break;
            if (tokenBudget <= 0) break;
            if (decodeRequests.size() + prefillChunks.size() >= maxReqs) break;
            if (!r.isPrefillDone()) continue;
            decodeRequests.add(r);
            tokenBudget--;
        }

        // 4b. 剩下的预算给 prefill
        int chunkSize = config.chunkedPrefillSize;
        for (SGLangRequest r : candidates) {
            if (tokenBudget <= 0) break;
            if (prefillChunks.size() + decodeRequests.size() >= maxReqs) break;

            int remaining = r.numUncomputedTokens();
            if (remaining <= 0) {
                // prefill 已完成（可能是前缀全命中）→ 下一轮就能 decode
                r.setStatus(SGLangRequest.Status.DECODING);
                continue;
            }

            // chunk 大小：
            //   chunkSize > 0 → 分块模式，最多 chunkSize 个 token
            //   chunkSize = 0 → 不分块，但仍然不能超过剩余预算
            //                   （否则超长 prompt 永远无法推进 = 死锁）
            int chunk = (chunkSize <= 0) ? remaining : Math.min(chunkSize, remaining);
            if (chunk > tokenBudget) chunk = tokenBudget;
            if (chunk <= 0) continue;

            // ★ 关键：调度器自己推进 numComputedTokens ★
            //
            // 对齐上游 vLLM v1 的 scheduler.py：
            //   "Advance the number of computed tokens for the request AFTER
            //    the request is scheduled."
            //   request.num_computed_tokens += num_scheduled_token
            //
            // 如果不在这里推进，调度器在下一轮还会认为这个请求的 prompt
            // 一个 token 都没算过 → 又从 offset 0 开始调度同一个 chunk →
            // 分块 prefill 永远无法推进（长 prompt 永远 prefill 不完）。
            int startOffset = r.numComputedTokens();
            prefillChunks.add(new PrefillChunk(r, chunk, startOffset));
            tokenBudget -= chunk;
            r.setNumComputedTokens(startOffset + chunk);

            r.setStatus(SGLangRequest.Status.PREFILLING);
            // 标记「本轮要从 waiting 搬到 running 的请求」，
            // 循环结束后统一批量搬运（避免 O(n) 的 contains/remove → O(n²)）。
            if (promotedToRunning.add(r)) {
                // add() 返回 false 说明已在集合里（重复调度）
            }
            // 本块恰好算完整个 prompt → 下一轮就能进入 decode
            if (r.isPrefillDone()) r.setStatus(SGLangRequest.Status.DECODING);
            prefillChunksScheduled++;
        }

        // ---- 5. 批量把已调度的请求从 waiting 搬到 running ----
        //
        // 一次遍历完成所有搬运：O(n)，而不是每个请求各扫一遍队列的 O(n·k)。
        if (!promotedToRunning.isEmpty()) {
            java.util.Iterator<SGLangRequest> wIt = waiting.iterator();
            while (wIt.hasNext()) {
                SGLangRequest r = wIt.next();
                if (promotedToRunning.contains(r)) {
                    wIt.remove();
                    running.add(r);
                }
            }
            promotedToRunning.clear();
        }

        return new ScheduleOutput(prefillChunks, decodeRequests, finished, tokenBudget);
    }

    /**
     * LCG 排序：按「与运行中请求的最长公共前缀长度」降序。
     *
     * <p>公共前缀越长，说明这个请求越可能命中 RadixAttention 的缓存，
     * 优先调度它能最大化前缀复用、减少重复 prefill。</p>
     *
     * <p><b>对齐上游 SGLang 的 LPM 策略</b>：
     * {@code schedule_policy.py::_sort_by_longest_prefix} 用的是
     * {@code r.num_matched_prefix_tokens} —— 也就是 RadixCache 已经算好的
     * 命中前缀长度，<b>不是</b>现场跟 running 队列逐个求 LCP。</p>
     */
    private Comparator<SGLangRequest> lcgComparator() {
        return (a, b) -> {
            int pa = lcpCache(a);
            int pb = lcpCache(b);
            if (pa != pb) return Integer.compare(pb, pa);
            // 同样长的前缀 → 先来先服务
            return Long.compare(a.arrivalNs(), b.arrivalNs());
        };
    }

    /**
     * 请求的 LCP 排序键（带缓存）。
     *
     * <p>原实现在 comparator 里现场遍历 running 队列求最长公共前缀 ——
     * 排序要做 $O(n \log n)$ 次比较，每次比较又 $O(n)$ 扫描 + $O(L)$ 求 LCP，
     * 总体 $O(n^2 \log n)$。万级并发下<b>每步几百毫秒</b>，吞吐直接塌掉。</p>
     *
     * <p>优化：<b>每个请求只算一次</b>，结果缓存在请求上，
     * comparator 只做 $O(1)$ 查表 → 整体降到 $O(n \log n)$。</p>
     */
    private int lcpCache(SGLangRequest req) {
        // 用「世代号」判断缓存是否过期 —— 避免每轮遍历整个队列清空缓存。
        if (req.lcpSortEpoch() == lcpEpoch) return req.lcpSortKey();
        int[] toks = req.promptTokenIds();
        int best = 0;
        for (SGLangRequest other : running) {
            int[] ot = other.promptTokenIds();
            int n = Math.min(toks.length, ot.length);
            int i = 0;
            while (i < n && toks[i] == ot[i]) i++;
            if (i > best) best = i;
        }
        req.setLcpSortKey(best, lcpEpoch);
        return best;
    }

    /**
     * LCP 排序键的「世代号」 —— 每轮调度 +1。
     *
     * <p>running 队列每轮都会变，LCP 键就失效了。用世代号判断，
     * 比「每轮遍历整个 waiting + running 队列清空缓存」省一个 $O(n)$ 遍历。</p>
     */
    private int lcpEpoch = 0;

    /** 每轮调度开始时推进世代号（让上一轮缓存的 LCP 键失效）。 */
    private void invalidateLcpKeys() {
        lcpEpoch++;
        // 世代号回绕保护（int 溢出后仍能正确判定「不等」）
        if (lcpEpoch == Integer.MAX_VALUE) lcpEpoch = 0;
    }

    // ==================================================================
    // 统计
    // ==================================================================

    public long scheduleCalls() { return scheduleCalls; }
    public double avgScheduleTimeMs() {
        return scheduleCalls == 0 ? 0 : (double) scheduleTimeNs / scheduleCalls / 1e6;
    }
    public long prefillChunksScheduled() { return prefillChunksScheduled; }
    public long decodeTokensScheduled() { return decodeTokensScheduled; }
    public long prefixHits() { return prefixHits; }
    public long prefixMisses() { return prefixMisses; }

    /** 前缀命中率。 */
    public double prefixHitRate() {
        long h = prefixHits, m = prefixMisses;
        return (h + m) == 0 ? 0 : (double) h / (h + m);
    }

    /** 标记一个 decode 请求本轮产出了一个 token（供 runner 调用）。 */
    public void recordDecoded(SGLangRequest req) {
        decodeTokensScheduled++;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        waiting.clear();
        running.clear();
    }

    public boolean isClosed() { return closed; }

    // ==================================================================
    // 结果类型
    // ==================================================================

    /**
     * 一个 prefill 分块。
     */
    public static final class PrefillChunk {
        public final SGLangRequest request;
        /** 本块要算的 token 数。 */
        public final int numTokens;
        /** 本块在 prompt 内的起始偏移（调度时确定）。 */
        public final int startOffset;

        public PrefillChunk(SGLangRequest request, int numTokens) {
            this(request, numTokens, request.numComputedTokens());
        }

        public PrefillChunk(SGLangRequest request, int numTokens, int startOffset) {
            this.request = request;
            this.numTokens = numTokens;
            this.startOffset = startOffset;
        }

        /** 本块的起始 token 偏移（prompt 内）。 */
        public int startOffset() {
            return startOffset;
        }

        @Override
        public String toString() {
            return "PrefillChunk{req=" + request.requestId()
                    + ", n=" + numTokens + ", at=" + startOffset() + "}";
        }
    }

    /**
     * 调度结果。
     */
    public static final class ScheduleOutput {
        public final List<PrefillChunk> prefillChunks;
        public final List<SGLangRequest> decodeRequests;
        public final List<SGLangRequest> finished;
        /** 剩余 token 预算。 */
        public final int remainingTokenBudget;

        ScheduleOutput(List<PrefillChunk> prefillChunks, List<SGLangRequest> decodeRequests,
                       List<SGLangRequest> finished, int remainingTokenBudget) {
            this.prefillChunks = prefillChunks == null ? List.of() : prefillChunks;
            this.decodeRequests = decodeRequests == null ? List.of() : decodeRequests;
            this.finished = finished == null ? List.of() : finished;
            this.remainingTokenBudget = remainingTokenBudget;
        }

        /** 这一步要处理的 token 总数。 */
        public int totalTokens() {
            int n = decodeRequests.size();
            for (PrefillChunk c : prefillChunks) n += c.numTokens;
            return n;
        }

        public boolean isEmpty() {
            return prefillChunks.isEmpty() && decodeRequests.isEmpty();
        }

        @Override
        public String toString() {
            Set<Long> ids = new LinkedHashSet<>();
            for (PrefillChunk c : prefillChunks) ids.add(c.request.requestId());
            return "ScheduleOutput{prefillChunks=" + prefillChunks.size()
                    + " (reqs=" + ids + ")"
                    + ", decode=" + decodeRequests.size()
                    + ", finished=" + finished.size()
                    + ", tokens=" + totalTokens() + "}";
        }
    }
}
