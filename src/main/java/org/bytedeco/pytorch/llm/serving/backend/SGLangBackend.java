package org.bytedeco.pytorch.llm.serving.backend;

import org.bytedeco.pytorch.llm.sglang.SGLangEngine;
import org.bytedeco.pytorch.llm.sglang.SGLangRequest;
import org.bytedeco.pytorch.llm.sglang.SGLangSamplingParams;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * SGLang 后端：包装 {@link SGLangEngine}。
 *
 * <p><b>特点</b>：RadixAttention 前缀树缓存 + 连续批处理 + 分块 prefill。</p>
 *
 * <p><b>关键实现细节</b></p>
 *
 * <p><b>1. 请求 ID 映射</b></p>
 *
 * <p>SGLang 引擎自己分配 requestId（内部自增），与我们的外部 ID 不一致。
 * 所以要维护一张映射表 {@code engineId → externalId}。</p>
 *
 * <p><b>2. 请求结束后要主动清理映射</b></p>
 *
 * <p>引擎在请求完成时会把它从 scheduler 移除，但我们的映射表还在 ——
 * 不清理就是内存泄漏，而且长跑压测时映射表会无限增长。</p>
 *
 * <p><b>3. 引擎不检查 EOS</b></p>
 *
 * <p>SGLang 的 {@code execute()} 只检查 {@code stopTokenIds} 和 {@code maxNewTokens}，
 * 不检查 EOS。所以统一在 {@link AbstractBackend#buildResult} 里截断。</p>
 */
public final class SGLangBackend extends AbstractBackend {

    private final SGLangEngine engine;
    private final Integer eosTokenId;

    /** 引擎内部 requestId → 我们的外部 requestId。 */
    private final ConcurrentHashMap<Long, Long> idMap = new ConcurrentHashMap<>();

    /** 引擎内部 requestId → 请求对象（用于读取生成的 token）。 */
    private final ConcurrentHashMap<Long, SGLangRequest> reqMap = new ConcurrentHashMap<>();

    public SGLangBackend(SGLangEngine engine, Integer eosTokenId) {
        if (engine == null) throw new IllegalArgumentException("engine cannot be null");
        this.engine = engine;
        this.eosTokenId = eosTokenId;
    }

    @Override
    public String name() {
        return "sglang";
    }

    @Override
    public String description() {
        return "SGLang（RadixAttention 前缀树缓存 + 连续批处理）";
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

        SGLangSamplingParams sp = toSGLangParams(params, maxTokens);
        SGLangRequest req = engine.submit(ids, sp);
        idMap.put(req.requestId(), rid);
        reqMap.put(req.requestId(), req);
        return new BackendRequest(rid);
    }

    @Override
    public void advance(int steps) {
        int i = 0;
        while (i < steps) {
            if (engine.scheduler().waitingCount() == 0 && engine.scheduler().runningCount() == 0
                    && pending.isEmpty()) break;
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

    /**
     * 扫描已完成的引擎请求，把结果收进 {@code resultBuffer}。
     */
    private void collectFinished() {
        for (Map.Entry<Long, SGLangRequest> e : reqMap.entrySet()) {
            SGLangRequest req = e.getValue();
            if (!req.isFinished()) continue;
            Long ext = idMap.remove(e.getKey());
            reqMap.remove(e.getKey());
            if (ext == null) continue;
            PendingState st = pending.get(ext);
            if (st == null) continue;
            List<Integer> tokens = new ArrayList<>();
            for (int t : req.outputTokenIds()) tokens.add(t);
            resultBuffer.add(new BackendResult(ext, tokens, "", req.finishReason(),
                    st.promptLen, st.latencyS(), st.ttftS()));
        }
    }

    @Override
    public Map<String, Object> metrics() {
        return metricsOf(
                "waiting", engine.scheduler().waitingCount(),
                "running", engine.scheduler().runningCount(),
                "backend_pending", pending.size());
    }

    @Override
    public void diagnose() {
        System.err.println("  [sglang] backend pending=" + pending.size()
                + " engine waiting=" + engine.scheduler().waitingCount()
                + " running=" + engine.scheduler().runningCount());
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
        reqMap.clear();
        engine.close();
    }

    private static SGLangSamplingParams toSGLangParams(SamplingConfig cfg, int maxTokens) {
        org.bytedeco.pytorch.llm.vllm.SamplingParams p = cfg.params();
        int stopCount = p.stopTokenIds == null ? 0 : p.stopTokenIds.size();
        int[] stopIds = new int[stopCount];
        for (int i = 0; i < stopCount; i++) stopIds[i] = p.stopTokenIds.get(i);
        return SGLangSamplingParams.builder()
                .temperature((float) p.temperature)
                .topK(p.topK)
                .topP((float) p.topP)
                .minP((float) p.minP)
                .repetitionPenalty((float) p.repetitionPenalty)
                .frequencyPenalty((float) p.frequencyPenalty)
                .presencePenalty((float) p.presencePenalty)
                .maxNewTokens(maxTokens > 0 ? maxTokens : p.maxTokens)
                .minNewTokens(0)
                .stopStrings(new String[0])
                .stopTokenIds(stopIds)
                .ignoreEos(p.ignoreEos)
                .seed(p.seed == null ? null : String.valueOf(p.seed))
                .build();
    }

    private static int[] toIntArray(List<Integer> list) {
        if (list == null || list.isEmpty()) return new int[0];
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) out[i] = list.get(i);
        return out;
    }
}
