package org.bytedeco.pytorch.llm.serving.backend;

import org.bytedeco.pytorch.llm.vllm.SamplingParams;

/**
 * 后端统一采样配置。
 *
 * <p><b>为什么不自己定义一套</b></p>
 *
 * <p>{@code org.bytedeco.pytorch.llm.vllm.SamplingParams} 已经覆盖了全部采样参数
 * （temperature / topK / topP / minP / repetitionPenalty / frequencyPenalty /
 * presencePenalty / seed / stopTokenIds / forcedBosTokenId / forcedEosTokenId …），
 * 是 vLLM 语义的完整实现。再造一套只会带来两套配置的转换损耗。</p>
 *
 * <p>本类只是给 {@link SamplingParams} 套一层「后端无关」的壳，
 * 并提供一些便捷构造。</p>
 */
public final class SamplingConfig {

    private final SamplingParams params;

    public SamplingConfig(SamplingParams params) {
        if (params == null) throw new IllegalArgumentException("params cannot be null");
        this.params = params;
    }

    /** 底层 {@link SamplingParams}。 */
    public SamplingParams params() {
        return params;
    }

    /** 默认配置（temperature=1.0, topP=1.0, topK=-1）。 */
    public static SamplingConfig defaults() {
        return new SamplingConfig(SamplingParams.defaults());
    }

    /** 贪心解码（temperature=0）。 */
    public static SamplingConfig greedy() {
        return new SamplingConfig(SamplingParams.greedy(256));
    }

    /** 贪心解码（指定最大 token 数）。 */
    public static SamplingConfig greedy(int maxTokens) {
        return new SamplingConfig(SamplingParams.greedy(maxTokens));
    }

    /**
     * 从 temperature / topK / topP 构造。
     */
    public static SamplingConfig of(double temperature, int topK, double topP) {
        return new SamplingConfig(SamplingParams.builder()
                .temperature(temperature)
                .topK(topK)
                .topP(topP)
                .build());
    }

    public double temperature() { return params.temperature; }
    public int topK() { return params.topK; }
    public double topP() { return params.topP; }
    public double minP() { return params.minP; }
    public double repetitionPenalty() { return params.repetitionPenalty; }
    public double frequencyPenalty() { return params.frequencyPenalty; }
    public double presencePenalty() { return params.presencePenalty; }
    public Integer seed() { return params.seed; }
    public boolean doSample() { return params.doSample; }

    @Override
    public String toString() {
        return params.toString();
    }
}
