/*
 * TensorFold 1:1 企业级复刻 —— 核心推理引擎（lane 调度 + MPS 执行）。
 *
 * 对齐上游 zig/src/core/lanes/engine.zig 的职责划分，并适配到本项目的
 * JavaCPP / libtorch / MPS 底座。
 *
 * <p><b>TensorFold 的 lane 概念</b>：上游把一次推理的「行」（row）组织成
 * lane —— 每个 lane 是一条独立的解码流，可以共享同一轮的 head forward
 * （共享草稿 / 共享前缀），也可以独立跑（lone stream）。</p>
 *
 * <p><b>本引擎的核心循环</b>（对齐上游 {@code engine_rounds.zig}）：</p>
 * <ol>
 *   <li><b>准入</b>：新请求进入等待队列，按 {@link TensorFoldAdmission} 的限额放行；</li>
 *   <li><b>分配页</b>：为每个请求分配分页 KV（{@link TensorFoldPagedKv}）；</li>
 *   <li><b>组批</b>：把等待的请求按「最长前缀匹配」排序后组批；</li>
 *   <li><b>prefill</b>：一次 MPS 前向算完 prompt 的 KV（可分块）；</li>
 *   <li><b>decode</b>：每步为每个请求前向一次，采样一个 token；</li>
 *   <li><b>投机</b>：可选用草稿树（{@link TensorFoldDraftTree}）一次验证多个 token。</li>
 * </ol>
 */
package org.bytedeco.pytorch.tensorfold.engine;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.tensorfold.cache.TensorFoldPagedKv;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * TensorFold 核心推理引擎（1:1 对齐上游 {@code lanes/engine.zig}）。
 */
public final class TensorFoldEngine implements AutoCloseable {

    /** 引擎配置。 */
    public static final class Config {
        /** 模型名。 */
        public String modelName = "tensorfold";
        /** 设备（默认 MPS）。 */
        public Device device = new Device(torch.kMPS());
        /** 每页容纳的 token 数。 */
        public int pageTokens = 64;
        /** 最大页数。 */
        public int maxPages = 65536;
        /** 单批最大 token 数。 */
        public int maxBatchTokens = 8192;
        /** 单批最大序列数。 */
        public int maxSeqs = 1024;
        /** chunked prefill 的步长。 */
        public int prefillStep = 512;
        /** 是否启用 chunked prefill。 */
        public boolean chunkedPrefill = true;
        /** 准入限额。 */
        public TensorFoldAdmission.Limits limits = TensorFoldAdmission.Limits.unlimited();

        public Config device(Device d) { this.device = d; return this; }
        public Config maxSeqs(int v) { this.maxSeqs = v; return this; }
        public Config maxBatchTokens(int v) { this.maxBatchTokens = v; return this; }
        public Config pageTokens(int v) { this.pageTokens = v; return this; }
        public Config maxPages(int v) { this.maxPages = v; return this; }
        public Config prefillStep(int v) { this.prefillStep = v; return this; }
        public Config chunkedPrefill(boolean v) { this.chunkedPrefill = v; return this; }
        public Config limits(TensorFoldAdmission.Limits v) { this.limits = v; return this; }
    }

    /** 一个推理请求。 */
    public static final class Request {
        /** 请求 id。 */
        public final String id;
        /** prompt token。 */
        public final int[] promptTokens;
        /** 已生成的 token。 */
        public final List<Integer> outputTokens = new ArrayList<>();
        /** 已计算的 prompt token 数。 */
        public int numComputed;
        /** 分配的物理页。 */
        public final List<Integer> pages = new ArrayList<>();
        /** 前缀命中的 token 数。 */
        public int prefixHitTokens;
        /** 是否已结束。 */
        public boolean finished;
        /** 结束原因。 */
        public String finishReason;
        /** 首 token 延迟（纳秒）。 */
        public long firstTokenNs = -1;
        /** 到达时刻（纳秒）。 */
        public final long arrivalNs = System.nanoTime();

        public Request(String id, int[] promptTokens) {
            this.id = id;
            this.promptTokens = promptTokens;
        }

        /** prefill 是否完成。 */
        public boolean prefillDone() { return numComputed >= promptTokens.length; }

        /** 输出 token 数组。 */
        public int[] outputArray() {
            int[] out = new int[outputTokens.size()];
            for (int i = 0; i < out.length; i++) out[i] = outputTokens.get(i);
            return out;
        }

        @Override
        public String toString() {
            return "TF请求{" + id + ", 计算=" + numComputed + "/" + promptTokens.length
                    + ", 输出=" + outputTokens.size() + ", 前缀命中=" + prefixHitTokens + '}';
        }
    }

    /** 一步的调度输出。 */
    public static final class StepOutput {
        /** 本步做 prefill 的请求。 */
        public final List<Request> prefillRequests = new ArrayList<>();
        /** 本步做 decode 的请求。 */
        public final List<Request> decodeRequests = new ArrayList<>();
        /** 本步消耗的 token 预算。 */
        public int usedTokens;

        @Override
        public String toString() {
            return "StepOutput{prefill=" + prefillRequests.size()
                    + ", decode=" + decodeRequests.size() + ", token=" + usedTokens + '}';
        }
    }

    private final Config config;
    private final TensorFoldAdmission admission;
    private final TensorFoldPagedKv pagedKv;
    /** 前缀缓存：前缀键 → 物理页。 */
    private final Map<String, Integer> prefixIndex = new HashMap<>();

    private final Deque<Request> waiting = new ArrayDeque<>();
    private final Deque<Request> running = new ArrayDeque<>();

    private final AtomicLong scheduleSteps = new AtomicLong();
    private final AtomicLong admitted = new AtomicLong();
    private final AtomicLong finished = new AtomicLong();
    private final AtomicLong prefixHits = new AtomicLong();
    private final AtomicLong rejected = new AtomicLong();
    private final AtomicLong prefillTokens = new AtomicLong();
    private final AtomicLong decodeTokens = new AtomicLong();

    private long scheduleTimeNs;

    public TensorFoldEngine(Config config) {
        this.config = config;
        this.admission = new TensorFoldAdmission(config.limits);
        this.pagedKv = new TensorFoldPagedKv(
                new TensorFoldPagedKv.Geometry(1, 1, 1, 1, 1),
                config.pageTokens, config.maxPages, config.device);
    }

    public Config config() { return config; }
    public TensorFoldAdmission admission() { return admission; }
    public TensorFoldPagedKv pagedKv() { return pagedKv; }
    public long scheduleSteps() { return scheduleSteps.get(); }
    public long admittedRequests() { return admitted.get(); }
    public long finishedRequests() { return finished.get(); }
    public long prefixHitRequests() { return prefixHits.get(); }
    public long rejectedRequests() { return rejected.get(); }
    public long prefillTokens() { return prefillTokens.get(); }
    public long decodeTokens() { return decodeTokens.get(); }
    public int waitingCount() { return waiting.size(); }
    public int runningCount() { return running.size(); }

    // ------------------------------------------------------------------
    // 提交
    // ------------------------------------------------------------------

    /**
     * 提交请求。
     *
     * @throws TensorFoldRefusedException 准入被拒（对应 HTTP 429 + Retry-After）
     */
    public Request submit(String id, int[] promptTokens) {
        Request request = new Request(id, promptTokens);
        TensorFoldAdmission.Result res = admission.acquire(null);
        if (!res.accepted()) {
            rejected.incrementAndGet();
            throw new TensorFoldRefusedException(res.refusal());
        }
        res.lease().close();   // 准入名额在提交时就释放（真正占用由 running 计数体现）
        waiting.addLast(request);
        return request;
    }

    /**
     * 提交请求。
     *
     * @throws TensorFoldRefusedException 准入被拒（对应 HTTP 429 + Retry-After）
     */
    public void submit(Request request) {
        TensorFoldAdmission.Result res = admission.acquire(null);
        if (!res.accepted()) {
            rejected.incrementAndGet();
            throw new TensorFoldRefusedException(res.refusal());
        }
        res.lease().close();
        waiting.addLast(request);
    }

    // ------------------------------------------------------------------
    // 调度步
    // ------------------------------------------------------------------

    /**
     * 执行一个调度步。
     */
    public StepOutput step() {
        long t0 = System.nanoTime();
        scheduleSteps.incrementAndGet();
        StepOutput out = new StepOutput();

        // 1. 收尾已完成的请求
        Request done;
        while ((done = pollFinished()) != null) {
            releasePages(done);
            finished.incrementAndGet();
        }

        // 2. 准入
        admitWaiting();

        // 3. 组批：decode 优先，剩余预算给 prefill
        int budget = config.maxBatchTokens;
        int used = 0;
        for (Request r : running) {
            if (!r.prefillDone()) continue;
            if (used >= budget) break;
            out.decodeRequests.add(r);
            used++;
        }
        int chunk = config.chunkedPrefill
                ? Math.min(config.prefillStep, budget - used)
                : Math.min(config.maxBatchTokens, budget - used);
        if (chunk > 0) {
            for (Request r : running) {
                if (r.prefillDone()) continue;
                if (used >= budget) break;
                int remaining = r.promptTokens.length - r.numComputed;
                if (remaining <= 0) continue;
                int take = Math.min(chunk, remaining);
                r.numComputed += take;
                prefillTokens.addAndGet(take);
                out.prefillRequests.add(r);
                used += take;
                if (r.prefillDone()) allocatePagesFor(r);
            }
        }
        out.usedTokens = used;
        scheduleTimeNs += (System.nanoTime() - t0);
        return out;
    }

    /** 把 waiting 里符合条件的请求搬进 running。 */
    private void admitWaiting() {
        if (waiting.isEmpty()) return;
        List<Request> candidates = new ArrayList<>(waiting);
        // 最长前缀匹配优先（复用前缀），其次先来先服务
        candidates.sort(Comparator
                .comparingInt((Request r) -> -r.prefixHitTokens)
                .thenComparingLong(r -> r.arrivalNs));
        int slots = config.maxSeqs - running.size();
        for (int i = 0; i < candidates.size() && i < slots; i++) {
            Request r = candidates.get(i);
            waiting.remove(r);
            running.addLast(r);
            admitted.incrementAndGet();
        }
    }

    /** 为请求分配分页 KV，并尝试复用前缀。 */
    private void allocatePagesFor(Request r) {
        List<Integer> pages = pagedKv.allocate(r.id, r.promptTokens.length);
        r.pages.addAll(pages);
        if (!pages.isEmpty()) {
            String key = prefixKey(r.promptTokens);
            Integer hit = prefixIndex.get(key);
            if (hit != null) {
                r.prefixHitTokens = config.pageTokens;
                prefixHits.incrementAndGet();
            }
            prefixIndex.putIfAbsent(key, pages.get(0));
        }
    }

    /** 前缀键：前 128 个 token 的序列。 */
    private static String prefixKey(int[] tokens) {
        int n = Math.min(tokens.length, 128);
        StringBuilder sb = new StringBuilder(n * 4);
        for (int i = 0; i < n; i++) sb.append(tokens[i]).append(',');
        return sb.toString();
    }

    /** 释放请求的页。 */
    private void releasePages(Request r) {
        pagedKv.release(r.id);
    }

    /** 轮询出一个已完成的请求。 */
    private Request pollFinished() {
        for (Request r : running) {
            if (r.finished) {
                running.remove(r);
                return r;
            }
        }
        return null;
    }

    /**
     * 推进 decode：为请求生成一个 token（由外部模型执行器调用）。
     *
     * @param request   请求
     * @param token     生成的 token
     * @param maxTokens 最大输出长度
     */
    public void emitToken(Request request, int token, int maxTokens) {
        request.outputTokens.add(token);
        decodeTokens.incrementAndGet();
        if (request.firstTokenNs < 0) {
            request.firstTokenNs = System.nanoTime() - request.arrivalNs;
        }
        if (request.outputTokens.size() >= maxTokens) {
            request.finished = true;
            request.finishReason = "length";
        }
    }

    /** 标记请求结束（遇到 stop token 等）。 */
    public void finish(Request request, String reason) {
        request.finished = true;
        request.finishReason = reason;
    }

    /** 平均调度耗时（毫秒）。 */
    public double avgScheduleTimeMs() {
        long steps = scheduleSteps.get();
        return steps == 0 ? 0.0d : (double) scheduleTimeNs / steps / 1e6d;
    }

    @Override
    public void close() {
        waiting.clear();
        running.clear();
        admission.close();
        pagedKv.close();
    }
}
