package org.bytedeco.pytorch.llm.serving.backend;

import org.bytedeco.pytorch.tensorfold.engine.TensorFoldEngine;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * TensorFold 后端：包装 {@link TensorFoldEngine}。
 *
 * <p><b>特点</b>：MPS 亲和的分页 KV + 准入控制 + 草稿树验证。</p>
 *
 * <p><b>关键实现细节</b></p>
 *
 * <p><b>1. TensorFold 是「调度器 + 外部模型循环」结构</b></p>
 *
 * <p>它自己不跑模型 —— {@code step()} 返回这一步该 prefill / decode 哪些请求，
 * 由调用方产出 token 后调 {@code emitToken(request, token, maxTokens)} 喂回去。</p>
 *
 * <p><b>2. 准入控制</b></p>
 *
 * <p>TensorFold 有 {@code TensorFoldAdmission} 做准入控制 —— 资源不够时请求会被
 * <b>拒绝</b>（{@code rejectedRequests} 计数），而不是无限排队。
 * 被拒的请求没有结果，需要在 {@link #poll()} 里识别出来并给调用方一个明确信号。</p>
 *
 * <p><b>3. 引擎不检查 EOS</b> —— 统一在 {@link AbstractBackend#buildResult} 截断。</p>
 */
public final class TensorFoldBackend extends AbstractBackend {

    private final TensorFoldEngine engine;
    private final Integer eosTokenId;

    /** 引擎内部 Request → 我们的外部 requestId。 */
    private final ConcurrentHashMap<TensorFoldEngine.Request, Long> idMap = new ConcurrentHashMap<>();

    /** 引擎内部 Request → maxTokens（引擎的 Request 类不带这个字段）。 */
    private final ConcurrentHashMap<TensorFoldEngine.Request, Integer> maxTokensMap = new ConcurrentHashMap<>();

    public TensorFoldBackend(TensorFoldEngine engine, Integer eosTokenId) {
        if (engine == null) throw new IllegalArgumentException("engine cannot be null");
        this.engine = engine;
        this.eosTokenId = eosTokenId;
    }

    @Override
    public String name() {
        return "tensorfold";
    }

    @Override
    public String description() {
        return "TensorFold（MPS 亲和分页 KV + 准入控制 + 草稿树验证）";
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

        TensorFoldEngine.Request req = engine.submit("tf-" + rid, ids);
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
        for (Map.Entry<TensorFoldEngine.Request, Long> e : idMap.entrySet()) {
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
        for (Map.Entry<TensorFoldEngine.Request, Long> e : idMap.entrySet()) {
            TensorFoldEngine.Request req = e.getKey();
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
                "prefix_hit", engine.prefixHitRequests(),
                "rejected", engine.rejectedRequests(),
                "prefill_tokens", engine.prefillTokens(),
                "decode_tokens", engine.decodeTokens(),
                "backend_pending", pending.size());
    }

    @Override
    public void diagnose() {
        System.err.println("  [tensorfold] backend pending=" + pending.size()
                + " engine waiting=" + engine.waitingCount()
                + " running=" + engine.runningCount()
                + " rejected=" + engine.rejectedRequests());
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
