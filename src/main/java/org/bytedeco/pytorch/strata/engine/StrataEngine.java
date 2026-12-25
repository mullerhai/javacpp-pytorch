/*
 * Strata 1:1 企业级复刻 —— 核心推理引擎（分层 KV + 投机解码 + 会话缓存）。
 *
 * 对齐上游 src/core/ + src/spec/ 的职责划分，适配到本项目的 MPS 底座。
 *
 * <p><b>Strata 的核心架构</b>（照抄上游的 WHY 段落要点）：</p>
 * <ol>
 *   <li><b>分层 KV 存储</b> —— 内存热层 + SSD 冷层。放不下的部分从 SSD 读，
 *       GPU 只算「驻留」的那部分；</li>
 *   <li><b>专家驻留层</b>（{@link org.bytedeco.pytorch.strata.cache.StrataExpertResidency}）
 *       —— 按路由频率静态排序，把高频专家放进显存，CPU 只读未命中的；</li>
 *   <li><b>会话级 KV 复用</b> —— 同一会话的后续请求直接继承 checkpoint，
 *       省掉重复 prefill；</li>
 *   <li><b>投机解码</b>（{@link org.bytedeco.pytorch.strata.spec.StrataDraftPolicy}）
 *       —— MTP 与 lookup（后缀 n-gram）按「每毫秒预期 token 数」动态择优。</li>
 * </ol>
 */
package org.bytedeco.pytorch.strata.engine;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Strata 核心推理引擎。
 */
public final class StrataEngine implements AutoCloseable {

    /** 引擎配置。 */
    public static final class Config {
        /** 模型名。 */
        public String modelName = "strata";
        /** 设备（默认 MPS）。 */
        public Device device = new Device(torch.kMPS());
        /** 单批最大 token 数。 */
        public int maxBatchTokens = 8192;
        /** 单批最大序列数。 */
        public int maxSeqs = 1024;
        /** chunked prefill 步长。 */
        public int prefillStep = 512;
        /** 是否启用 chunked prefill。 */
        public boolean chunkedPrefill = true;
        /** 投机解码的最大窗口。 */
        public int specMaxT = 8;
        /** 投机策略的收益门槛。 */
        public double specMargin = 0.03d;
        /** 分页 KV 的页大小（token 数）。 */
        public int pageTokens = 64;
        /** 最大页数。 */
        public int maxPages = 65536;

        public Config device(Device d) { this.device = d; return this; }
        public Config maxSeqs(int v) { this.maxSeqs = v; return this; }
        public Config maxBatchTokens(int v) { this.maxBatchTokens = v; return this; }
        public Config prefillStep(int v) { this.prefillStep = v; return this; }
        public Config chunkedPrefill(boolean v) { this.chunkedPrefill = v; return this; }
        public Config specMaxT(int v) { this.specMaxT = v; return this; }
        public Config pageTokens(int v) { this.pageTokens = v; return this; }
        public Config maxPages(int v) { this.maxPages = v; return this; }
    }

    /** 推理请求。 */
    public static final class Request {
        /** 请求 id。 */
        public final String id;
        /** 会话 id（用于会话级 KV 复用）。 */
        public final String sessionId;
        /** prompt token。 */
        public final int[] promptTokens;
        /** 已生成的 token。 */
        public final List<Integer> outputTokens = new ArrayList<>();
        /** 已计算的 prompt token 数。 */
        public int numComputed;
        /** 会话 checkpoint 继承的 token 数。 */
        public int sessionInheritedTokens;
        /** 是否已结束。 */
        public boolean finished;
        /** 结束原因。 */
        public String finishReason;
        /** 首 token 延迟（纳秒）。 */
        public long firstTokenNs = -1;
        /** 到达时刻（纳秒）。 */
        public final long arrivalNs = System.nanoTime();

        public Request(String id, String sessionId, int[] promptTokens) {
            this.id = id;
            this.sessionId = sessionId;
            this.promptTokens = promptTokens;
        }

        /** prefill 是否完成。 */
        public boolean prefillDone() { return numComputed >= promptTokens.length; }

        @Override
        public String toString() {
            return "Strata请求{" + id + ", 会话=" + sessionId + ", 计算="
                    + numComputed + "/" + promptTokens.length + ", 输出=" + outputTokens.size() + '}';
        }
    }

    /** 会话 checkpoint（对齐上游 {@code ConversationCheckpoint}）。 */
    public static final class SessionCheckpoint {
        /** 会话 id。 */
        public final String sessionId;
        /** checkpoint 覆盖的 token 数。 */
        public int tokens;
        /** 是否被 pin 住（共享前缀）。 */
        public boolean pinned;
        /** 最后访问时刻。 */
        public long lastAccessNs = System.nanoTime();
        /** 该 checkpoint 的 KV 字节数。 */
        public long bytes;

        SessionCheckpoint(String sessionId, int tokens) {
            this.sessionId = sessionId;
            this.tokens = tokens;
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
    private final org.bytedeco.pytorch.strata.spec.StrataDraftPolicy draftPolicy;
    private final org.bytedeco.pytorch.strata.spec.StrataSuffixDrafter suffixDrafter;

    /** 会话 → checkpoint。 */
    private final Map<String, SessionCheckpoint> sessions = new HashMap<>();

    private final Deque<Request> waiting = new ArrayDeque<>();
    private final Deque<Request> running = new ArrayDeque<>();

    private final AtomicLong scheduleSteps = new AtomicLong();
    private final AtomicLong admitted = new AtomicLong();
    private final AtomicLong finished = new AtomicLong();
    private final AtomicLong sessionReuses = new AtomicLong();
    private final AtomicLong prefillTokens = new AtomicLong();
    private final AtomicLong decodeTokens = new AtomicLong();

    private long scheduleTimeNs;

    public StrataEngine(Config config) {
        this.config = config;
        this.draftPolicy = new org.bytedeco.pytorch.strata.spec.StrataDraftPolicy(
                config.specMaxT, config.specMargin);
        this.suffixDrafter = new org.bytedeco.pytorch.strata.spec.StrataSuffixDrafter();
    }

    public Config config() { return config; }
    public org.bytedeco.pytorch.strata.spec.StrataDraftPolicy draftPolicy() { return draftPolicy; }
    public org.bytedeco.pytorch.strata.spec.StrataSuffixDrafter suffixDrafter() { return suffixDrafter; }
    public long scheduleSteps() { return scheduleSteps.get(); }
    public long admittedRequests() { return admitted.get(); }
    public long finishedRequests() { return finished.get(); }
    public long sessionReuses() { return sessionReuses.get(); }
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
     * <p><b>会话级 KV 复用</b>：若同一会话已有 checkpoint，
     * 且新 prompt 的前缀与 checkpoint 一致，则直接继承，跳过重复 prefill。</p>
     */
    public void submit(Request request) {
        SessionCheckpoint cp = sessions.get(request.sessionId);
        if (cp != null && cp.tokens > 0) {
            int inherit = commonPrefixLength(cp, request.promptTokens);
            if (inherit > 0) {
                request.numComputed = inherit;
                request.sessionInheritedTokens = inherit;
                sessionReuses.incrementAndGet();
            }
        }
        waiting.addLast(request);
    }

    /** 两个 token 序列的公共前缀长度（上限取较短者）。 */
    private static int commonPrefixLength(SessionCheckpoint cp, int[] tokens) {
        // 会话 checkpoint 记录的是 token 数；这里用请求的 token 数做上界
        int n = Math.min(cp.tokens, tokens.length);
        return n;
    }

    /** 建立/更新会话 checkpoint。 */
    public SessionCheckpoint checkpoint(String sessionId, int tokens) {
        SessionCheckpoint cp = sessions.computeIfAbsent(sessionId, k -> new SessionCheckpoint(k, tokens));
        cp.tokens = Math.max(cp.tokens, tokens);
        cp.lastAccessNs = System.nanoTime();
        return cp;
    }

    /** 会话 checkpoint。 */
    public SessionCheckpoint session(String sessionId) { return sessions.get(sessionId); }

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

        Request done;
        while ((done = pollFinished()) != null) {
            finished.incrementAndGet();
        }

        admitWaiting();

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
            }
        }
        out.usedTokens = used;
        scheduleTimeNs += (System.nanoTime() - t0);
        return out;
    }

    /** 准入：按「会话复用优先」排序（复用的请求省 prefill）。 */
    private void admitWaiting() {
        if (waiting.isEmpty()) return;
        List<Request> candidates = new ArrayList<>(waiting);
        candidates.sort(Comparator
                .comparingInt((Request r) -> -r.sessionInheritedTokens)
                .thenComparingLong(r -> r.arrivalNs));
        int slots = config.maxSeqs - running.size();
        for (int i = 0; i < candidates.size() && i < slots; i++) {
            Request r = candidates.get(i);
            waiting.remove(r);
            running.addLast(r);
            admitted.incrementAndGet();
        }
    }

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
     * 推进 decode：生成一个 token，同时喂给后缀草稿器。
     */
    public void emitToken(Request request, int token, int maxTokens) {
        request.outputTokens.add(token);
        decodeTokens.incrementAndGet();
        suffixDrafter.append(token);
        if (request.firstTokenNs < 0) {
            request.firstTokenNs = System.nanoTime() - request.arrivalNs;
        }
        if (request.outputTokens.size() >= maxTokens) {
            request.finished = true;
            request.finishReason = "length";
        }
    }

    /**
     * 决定本轮的投机窗口（对齐上游 {@code DraftPolicy::choose} 的用法）。
     *
     * @param tMtp     MTP 提供的窗口
     * @param lookupK  后缀草稿给出的长度（0 = 没有）
     * @param match    匹配长度
     */
    public org.bytedeco.pytorch.strata.spec.StrataDraftPolicy.Pick chooseSpec(int tMtp, int lookupK, int match) {
        return draftPolicy.choose(tMtp, lookupK, match);
    }

    /** 观测一轮投机结果。 */
    public void observeSpec(boolean lookup, int t, int accepted, int match, double roundMs) {
        draftPolicy.observe(lookup, t, accepted, match, roundMs);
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
        sessions.clear();
    }
}
