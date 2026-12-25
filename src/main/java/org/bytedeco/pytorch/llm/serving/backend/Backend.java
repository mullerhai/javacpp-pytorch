package org.bytedeco.pytorch.llm.serving.backend;

import java.util.List;
import java.util.Map;

/**
 * 生成后端抽象。
 *
 * <p><b>为什么需要这层</b></p>
 *
 * <p>{@code javacpp-pytorch} 自带多套高性能推理栈，各有各的优势：</p>
 *
 * <table border="1">
 *   <caption>各推理栈特点</caption>
 *   <tr><th>后端</th><th>来源</th><th>特点</th></tr>
 *   <tr><td>{@code native}</td><td>本工程 {@code llm.serving.backend.native}</td>
 *       <td>连续批处理 + KV Cache + 投机解码，和训练代码同源</td></tr>
 *   <tr><td>{@code vllm}</td><td>{@code org.bytedeco.pytorch.llm.vllm}</td>
 *       <td>paged attention + prefix caching + 分块 prefill</td></tr>
 *   <tr><td>{@code sglang}</td><td>{@code org.bytedeco.pytorch.llm.sglang}</td>
 *       <td>RadixAttention 前缀树缓存 + 连续批处理</td></tr>
 *   <tr><td>{@code strata}</td><td>{@code org.bytedeco.pytorch.strata}</td>
 *       <td>分层 KV（GPU/CPU 混合驻留）+ 会话复用 + 投机策略</td></tr>
 *   <tr><td>{@code tensorfold}</td><td>{@code org.bytedeco.pytorch.tensorfold}</td>
 *       <td>MPS 亲和的分页 KV + 准入控制 + 草稿树验证</td></tr>
 * </table>
 *
 * <p>这些引擎的 API 差异很大（vLLM 是 {@code ModelRunner} 接口 + {@code step()} 循环，
 * SGLang 是 {@code prefill}/{@code decode} 回调，Strata/TensorFold 是纯调度器 +
 * 外部模型循环）。这层接口把它们统一成同一个「提交请求 → 拿结果」的接口，
 * 服务层（HTTP）就不用关心底下跑的是哪一套。</p>
 *
 * <p><b>扩展方式</b>：新增后端只要实现本接口并在
 * {@link BackendRegistry} 注册即可。</p>
 */
public interface Backend extends AutoCloseable {

    /** 后端名（用于 CLI {@code --backend} 和 metrics 标签）。 */
    String name();

    /** 后端的人类可读描述。 */
    String description();

    /** 是否支持流式输出。 */
    default boolean supportsStreaming() {
        return true;
    }

    /**
     * <b>EOS token id</b>。
     *
     * <p><b>为什么需要它</b></p>
     *
     * <p>五个后端底层引擎对「何时停止」的约定不一样：</p>
     * <ul>
     *   <li>{@code native} 会检查 {@code eosTokenId} → 遇到 EOS 就停；</li>
     *   <li>{@code vllm} / {@code sglang} / {@code strata} / {@code tensorfold} 拿到的是
     *       <b>裸 token id 序列</b>，<b>一律生成到 maxTokens</b>。</li>
     * </ul>
     *
     * <p><b>不统一的后果</b>：模型经常把 EOS 当第一个 token 生成，
     * 于是 native 输出 1 个 token、其余四个输出 16 个 ——
     * 正确性校验<b>永远不一致</b>，五个后端的吞吐数字也没法横向比。</p>
     *
     * <p><b>统一的做法</b>：后端各自在组装 {@code BackendResult} 时调用
     * {@link #truncateAtEos(List, Integer)}，五个后端<b>含 EOS 本身</b>一起截断，
     * 语义就一致了。</p>
     *
     * @return EOS token id；{@code null} 表示不涉及 EOS 语义。
     */
    default Integer eosTokenId() {
        return null;
    }

    /**
     * 提交一个生成请求。
     *
     * @param promptIds prompt token ids。
     * @param params    采样参数。
     * @param maxTokens 最多生成 token 数。
     * @return 请求句柄（可用来取消）。
     */
    BackendRequest submit(List<Integer> promptIds, SamplingConfig params, int maxTokens);

    /**
     * 提交一个<b>流式</b>生成请求。
     *
     * <p>后端每生成一个 token 就回调 {@code onToken}。
     * 默认实现退化成「一次性提交 + poll 后整体回调」，保证所有后端
     * 至少能提供流式语义（只是延迟到请求结束）。</p>
     *
     * @param promptIds prompt token ids。
     * @param params    采样参数。
     * @param maxTokens 最多生成 token 数。
     * @param onToken   token 回调 {@code (tokenId, textPiece)}。
     * @return 请求句柄。
     */
    default BackendRequest submitStream(List<Integer> promptIds, SamplingConfig params,
                                        int maxTokens, TokenCallback onToken) {
        BackendRequest handle = submit(promptIds, params, maxTokens);
        Thread worker = new Thread(() -> {
            int guard = 0;
            while (backendHasPending(handle.requestId()) && guard < 1_000_000) {
                for (BackendResult r : poll()) {
                    if (r.requestId() == handle.requestId() && r.tokenIds() != null) {
                        for (int t : r.tokenIds()) {
                            onToken.onToken(t, "");
                        }
                    }
                }
                advance(1);
                guard++;
            }
        }, "backend-stream-" + handle.requestId());
        worker.setDaemon(true);
        worker.start();
        return handle;
    }

    /**
     * 某个请求是否还在进行中。
     */
    default boolean backendHasPending(long requestId) {
        return hasPending();
    }

    /**
     * 拉取已完成的请求。
     *
     * @return 完成的结果（可能为空）。
     */
    List<BackendResult> poll();

    /**
     * 驱动引擎前进若干步（后台线程用）。
     *
     * @param steps 步数。
     */
    void advance(int steps);

    /** 后端指标（KV cache / 调度队列 / 吞吐等）。 */
    Map<String, Object> metrics();

    /** 是否还有在途请求。 */
    boolean hasPending();

    /**
     * <b>诊断钩子</b>（默认空实现）。
     *
     * <p><b>为什么需要</b></p>
     *
     * <p>压测里出现过「11 个请求完成、第 12 个永远不回来」的情况，
     * 而引擎侧的指标（{@code waiting=0 running=0}）说明请求<b>已经被引擎丢弃</b>了，
     * 但结果没进我们的 {@code resultBuffer}。</p>
     *
     * <p>各后端对「请求去哪了」的排查方式不一样，
     * 所以做成一个<b>可选钩子</b>，由压测工具在监控线程里定期调用。</p>
     */
    default void diagnose() { }

    @Override
    void close();

    /** token 回调。 */
    interface TokenCallback {
        /**
         * @param tokenId   新生成的 token id。
         * @param textPiece 解码后的文本片段（可能为空串）。
         */
        void onToken(int tokenId, String textPiece);
    }

    /**
     * 后端请求句柄。
     */
    final class BackendRequest {
        private final long requestId;

        public BackendRequest(long requestId) {
            this.requestId = requestId;
        }

        public long requestId() {
            return requestId;
        }
    }

    /**
     * 后端生成结果。
     */
    final class BackendResult {
        private final long requestId;
        private final List<Integer> tokenIds;
        private final String text;
        private final String finishReason;
        private final int promptTokens;
        private final double latencyS;
        private final double ttftS;

        public BackendResult(long requestId, List<Integer> tokenIds, String text,
                            String finishReason, int promptTokens,
                            double latencyS, double ttftS) {
            this.requestId = requestId;
            this.tokenIds = tokenIds;
            this.text = text == null ? "" : text;
            this.finishReason = finishReason == null ? "stop" : finishReason;
            this.promptTokens = promptTokens;
            this.latencyS = latencyS;
            this.ttftS = ttftS;
        }

        public long requestId() { return requestId; }
        public List<Integer> tokenIds() { return tokenIds; }
        public String text() { return text; }
        public String finishReason() { return finishReason; }
        public int promptTokens() { return promptTokens; }
        public double latencyS() { return latencyS; }
        public double ttftS() { return ttftS; }

        /** 生成 token 数。 */
        public int completionTokens() {
            return tokenIds == null ? 0 : tokenIds.size();
        }

        /** 生成速度（token/s）。 */
        public double tokensPerSec() {
            return latencyS > 0 ? completionTokens() / latencyS : 0.0;
        }
    }

    /**
     * <b>在 EOS 处截断 token 序列</b>。
     *
     * <p><b>为什么必须统一处理</b></p>
     *
     * <p>模型经常把 EOS 当作第一个 token 生成。而不同后端的「是否检查 EOS」
     * 约定不一致，导致同一 prompt 下产出的序列长度完全不同。</p>
     *
     * <p><b>统一后的语义</b>：所有后端都在 EOS 处截断（<b>含</b> EOS 本身），
     * 结束原因标成 {@code "stop_token"}。</p>
     *
     * @param tokenIds 原始 token 序列。
     * @param eosId    EOS token id（{@code null} = 不截断）。
     * @return 截断后的序列。
     */
    static List<Integer> truncateAtEos(List<Integer> tokenIds, Integer eosId) {
        if (tokenIds == null || eosId == null) return tokenIds;
        int idx = tokenIds.indexOf(eosId);
        if (idx < 0) return tokenIds;
        return tokenIds.subList(0, idx + 1);
    }

    /**
     * 判断序列是否<b>因为 EOS 而结束</b>。
     */
    static boolean endedAtEos(List<Integer> tokenIds, Integer eosId) {
        if (tokenIds == null || tokenIds.isEmpty() || eosId == null) return false;
        return tokenIds.get(tokenIds.size() - 1) == eosId;
    }

    /** 请求 id 生成器。 */
    final class RequestIds {
        private static final java.util.concurrent.atomic.AtomicLong SEQ =
                new java.util.concurrent.atomic.AtomicLong(0);

        private RequestIds() { }

        /** 取下一个请求 id。 */
        public static long next() {
            return SEQ.incrementAndGet();
        }
    }
}
