package org.bytedeco.pytorch.llm.serving.backend;

import org.bytedeco.pytorch.strata.engine.StrataEngine;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Strata 后端：包装 {@link StrataEngine}。
 *
 * <p><b>特点</b>：分层 KV（GPU/CPU 混合驻留）+ 会话复用 + 投机策略。</p>
 *
 * <p><b>关键实现细节</b></p>
 *
 * <p><b>1. Strata 是「调度器 + 外部模型循环」结构</b></p>
 *
 * <p>它自己不跑模型 —— {@code step()} 返回这一步该 prefill / decode 哪些请求，
 * 由调用方（模型循环）产出 token 后调 {@code emitToken(request, token, maxTokens)}
 * 喂回去。所以本后端的 {@code advance()} 只推进调度，
 * token 由外部注入。</p>
 *
 * <p><b>2. 会话复用</b></p>
 *
 * <p>Strata 支持按 {@code sessionId} 复用已算好的前缀（多轮对话场景）。
 * 本后端把 {@code sessionId} 暴露为可选的请求属性。</p>
 *
 * <p><b>3. 引擎不检查 EOS</b> —— 统一在 {@link AbstractBackend#buildResult} 截断。</p>
 */
public final class StrataBackend extends AbstractBackend {

    private final StrataEngine engine;
    private final Integer eosTokenId;
    private final String sessionId;

    /** 引擎内部 Request → 我们的外部 requestId。 */
    private final ConcurrentHashMap<StrataEngine.Request, Long> idMap = new ConcurrentHashMap<>();

    /** 引擎内部 Request → maxTokens（引擎的 Request 类不带这个字段）。 */
    private final ConcurrentHashMap<StrataEngine.Request, Integer> maxTokensMap = new ConcurrentHashMap<>();

    public StrataBackend(StrataEngine engine, Integer eosTokenId) {
        this(engine, eosTokenId, null);
    }

    /**
     * @param engine     Strata 引擎。
     * @param eosTokenId EOS token id。
     * @param sessionId  会话 id（用于前缀复用）；{@code null} 表示不启用。
     */
    public StrataBackend(StrataEngine engine, Integer eosTokenId, String sessionId) {
        if (engine == null) throw new IllegalArgumentException("engine cannot be null");
        this.engine = engine;
        this.eosTokenId = eosTokenId;
        this.sessionId = sessionId;
    }

    @Override
    public String name() {
        return "strata";
    }

    @Override
    public String description() {
        return "Strata（分层 KV + 会话复用 + 投机策略）";
    }

    @Override
    public Integer eosTokenId() {
        return eosTokenId;
    }

    @Override
    public BackendRequest submit(List<Integer> promptIds, SamplingConfig params, int maxTokens) {
        long rid = nextRequestId();
        int[] ids = toIntArray(promptIds);
        PendingState state = new PendingState(rid, ids.length, System.nanoTime());
        pending.put(rid, state);

        StrataEngine.Request req = new StrataEngine.Request(
                "strata-" + rid, sessionId, ids);
        engine.submit(req);
        idMap.put(req, rid);
        maxTokensMap.put(req, maxTokens);
        return new BackendRequest(rid);
    }

    /**
     * <b>外部模型循环产出 token 后调用</b>，把 token 喂回引擎。
     *
     * @param externalId 外部请求 id。
     * @param token      新生成的 token。
     */
    public void emitToken(long externalId, int token) {
        for (Map.Entry<StrataEngine.Request, Long> e : idMap.entrySet()) {
            if (e.getValue() == externalId) {
                engine.emitToken(e.getKey(), token, maxTokensMap.getOrDefault(e.getKey(), 256));
                return;
            }
        }
    }

    @Override
    public void advance(int steps) {
        int i = 0;
        while (i < steps) {
            if (engine.waitingCount() == 0 && engine.runningCount() == 0 && pending.isEmpty()) break;
            engine.step();
            collectFinished();
            accrueAndReclaim();
            i++;
        }
    }

    @Override
    public List<BackendResult> poll() {
        collectFinished();
        List<BackendResult> drained = new ArrayList<>(resultBuffer);
        resultBuffer.clear();
        List<BackendResult> out = new ArrayList<>(drained.size());
        for (BackendResult r : drained) {
            PendingState st = takePending(r.requestId());
            if (st == null) continue;
            reclaimer.accrue(org.bytedeco.pytorch.llm.serving.MemoryReclaimer.PER_STEP_ALLOC_BYTES);
            reclaimer.maybeReclaim();
            out.add(buildResult(r.requestId(), r.tokenIds(), r.text(), r.finishReason(), st));
        }
        return out;
    }

    private void collectFinished() {
        for (Map.Entry<StrataEngine.Request, Long> e : idMap.entrySet()) {
            StrataEngine.Request req = e.getKey();
            if (!req.finished) continue;
            Long ext = idMap.remove(req);
            maxTokensMap.remove(req);
            if (ext == null) continue;
            PendingState st = pending.get(ext);
            if (st == null) continue;
            resultBuffer.add(new BackendResult(ext, new ArrayList<>(req.outputTokens), "",
                    req.finishReason, st.promptLen, st.latencyS(), st.ttftS()));
        }
    }

    @Override
    public Map<String, Object> metrics() {
        return metricsOf(
                "waiting", engine.waitingCount(),
                "running", engine.runningCount(),
                "schedule_steps", engine.scheduleSteps(),
                "admitted", engine.admittedRequests(),
                "finished", engine.finishedRequests(),
                "session_reuses", engine.sessionReuses(),
                "prefill_tokens", engine.prefillTokens(),
                "decode_tokens", engine.decodeTokens(),
                "backend_pending", pending.size());
    }

    @Override
    public void diagnose() {
        System.err.println("  [strata] backend pending=" + pending.size()
                + " engine waiting=" + engine.waitingCount()
                + " running=" + engine.runningCount());
        if (!pending.isEmpty()) {
            StringBuilder sb = new StringBuilder("     卡住的请求 id：");
            for (Long k : pending.keySet()) sb.append(k).append(",");
            System.err.println(sb);
        }
    }

    @Override
    public void close() {
        super.close();
        idMap.clear();
        maxTokensMap.clear();
        engine.close();
    }

    private static int[] toIntArray(List<Integer> list) {
        if (list == null || list.isEmpty()) return new int[0];
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) out[i] = list.get(i);
        return out;
    }
}
