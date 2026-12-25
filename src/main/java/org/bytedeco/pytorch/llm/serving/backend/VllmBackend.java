package org.bytedeco.pytorch.llm.serving.backend;

import org.bytedeco.pytorch.llm.vllm.CompletionOutput;
import org.bytedeco.pytorch.llm.vllm.LLMEngine;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * vLLM 后端：包装 {@link LLMEngine}。
 *
 * <p><b>特点</b>：paged attention + prefix caching + 分块 prefill + 投机解码。</p>
 *
 * <p><b>关键实现细节</b></p>
 *
 * <p><b>1. 结果必须缓存，不能丢</b></p>
 *
 * <p>{@code advance()} 负责<b>驱动引擎</b>并把结果<b>缓存</b>起来，
 * {@code poll()} 负责<b>取走</b>缓存里的结果。这跟 sglang / strata / tensorfold
 * 四个后端的语义一致。</p>
 *
 * <p>如果 {@code advance()} 把结果直接丢弃，{@code poll()} 再去调引擎时
 * 引擎已经<b>没有待处理的请求</b>，拿不到任何输出 —— 表现为「只吐出第一个 token」。</p>
 *
 * <p><b>2. 用引擎的 {@code addRequestWithId} 绑定外部 ID</b></p>
 *
 * <p>这样 HTTP 层与引擎层一一对应，客户端可以在请求还没被调度之前就拿到 ID，
 * 用于取消 / 查询。</p>
 *
 * <p><b>3. EOS 统一截断</b></p>
 *
 * <p>vLLM 引擎拿到的是<b>裸 token id 序列</b>，<b>一律生成到 maxTokens</b>，
 * 不检查 EOS。所以要在 {@link AbstractBackend#buildResult} 里统一截断，
 * 否则五个后端的输出长度永远不一致，正确性校验没法做。</p>
 */
public final class VllmBackend extends AbstractBackend {

    private final LLMEngine engine;
    private final Integer eosTokenId;

    /**
     * @param engine     vLLM 引擎。
     * @param eosTokenId EOS token id（可为 {@code null}）。
     */
    public VllmBackend(LLMEngine engine, Integer eosTokenId) {
        if (engine == null) throw new IllegalArgumentException("engine cannot be null");
        this.engine = engine;
        this.eosTokenId = eosTokenId;
    }

    @Override
    public String name() {
        return "vllm";
    }

    @Override
    public String description() {
        return "vLLM（分页注意力 + 前缀缓存 + 分块 prefill）";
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

        org.bytedeco.pytorch.llm.vllm.SamplingParams p = params.params().toBuilder()
                .maxTokens(maxTokens > 0 ? maxTokens : params.params().maxTokens)
                .build();
        engine.addRequestWithId(rid, ids, p, "", null);
        return new BackendRequest(rid);
    }

    @Override
    public void advance(int steps) {
        int i = 0;
        while (i < steps && engine.hasPending()) {
            engine.step();
            // 结果不能丢 —— poll() 要从这里取
            List<RequestOutput> outs = engine.generateAll();
            for (RequestOutput out : outs) {
                resultBuffer.add(toBackendResult(out));
            }
            accrueAndReclaim();
            i++;
        }
    }

    @Override
    public List<BackendResult> poll() {
        List<BackendResult> out = new ArrayList<>();
        if (engine.hasPending()) {
            engine.step();
            for (RequestOutput ro : engine.generateAll()) {
                resultBuffer.add(toBackendResult(ro));
            }
            accrueAndReclaim();
        }
        List<BackendResult> drained = new ArrayList<>(resultBuffer);
        resultBuffer.clear();
        for (BackendResult r : drained) {
            PendingState st = takePending(r.requestId());
            if (st == null) {
                // 诊断：引擎完成了一个我们没见过的请求。
                // 这不该发生 —— 提交时我们一定登记过 state。
                // 真发生了说明有请求被「凭空」完成，输出要丢掉，
                // 否则 worker 会一直等不到自己的结果（挂死）。
                System.err.println("  [vllm] 引擎完成了未登记的请求：" + r.requestId());
                continue;
            }
            // 请求刚结束是回收显存的最佳时机 —— 它的 KV 刚被关掉
            reclaimer.accrue(org.bytedeco.pytorch.llm.serving.MemoryReclaimer.PER_STEP_ALLOC_BYTES);
            reclaimer.maybeReclaim();
            out.add(buildResult(r.requestId(), r.tokenIds(), r.text(), r.finishReason(), st));
        }
        return out;
    }

    @Override
    public Map<String, Object> metrics() {
        return metricsOf(
                "waiting", engine.schedulerWaitingCount(),
                "running", engine.schedulerRunningCount(),
                "active", engine.activeRequestCount(),
                "backend_pending", pending.size());
    }

    @Override
    public void diagnose() {
        System.err.println("  [vllm] backend pending=" + pending.size()
                + " engine waiting=" + engine.schedulerWaitingCount()
                + " running=" + engine.schedulerRunningCount()
                + " active=" + engine.activeRequestCount());
        if (!pending.isEmpty()) {
            StringBuilder sb = new StringBuilder("     卡住的请求 id：");
            for (Long k : pending.keySet()) sb.append(k).append(",");
            System.err.println(sb);
        }
    }

    @Override
    public void close() {
        super.close();
        engine.close();
    }

    private BackendResult toBackendResult(RequestOutput ro) {
        List<Integer> tokens = new ArrayList<>();
        String text = "";
        String finish = "stop";
        if (ro.outputs != null && !ro.outputs.isEmpty()) {
            CompletionOutput co = ro.outputs.get(0);
            if (co.tokenIds != null) {
                for (int t : co.tokenIds) tokens.add(t);
            }
            text = co.text == null ? "" : co.text;
            if (co.finishReason != null) finish = co.finishReason;
        }
        return new BackendResult(ro.requestId, tokens, text, finish,
                ro.promptTokens, ro.latencyMs / 1000.0, ro.ttftMs / 1000.0);
    }

    private static int[] toIntArray(List<Integer> list) {
        if (list == null || list.isEmpty()) return new int[0];
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) out[i] = list.get(i);
        return out;
    }
}
