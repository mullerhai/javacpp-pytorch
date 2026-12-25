/*
 * oMLX 1:1 企业级复刻 —— 采样参数。
 *
 * 对齐上游 omlx/request.py 的采样配置与 omlx/scheduler.py 的 logits 处理器。
 */
package org.bytedeco.pytorch.omlx;

/**
 * oMLX 采样参数（对齐上游 {@code Request} 的采样字段）。
 */
public final class OMLXSamplingParams {

    /** 最大生成 token 数。 */
    private final int maxTokens;
    /** 温度（0 = 贪心）。 */
    private final float temperature;
    /** top-p 核采样。 */
    private final float topP;
    /** top-k 采样（<=0 = 不限）。 */
    private final int topK;
    /** 重复惩罚。 */
    private final float repetitionPenalty;
    /** 频率惩罚。 */
    private final float frequencyPenalty;
    /** 存在惩罚。 */
    private final float presencePenalty;
    /** 停止 token id 集合。 */
    private final int[] stopTokenIds;

    private OMLXSamplingParams(Builder b) {
        this.maxTokens = b.maxTokens;
        this.temperature = b.temperature;
        this.topP = b.topP;
        this.topK = b.topK;
        this.repetitionPenalty = b.repetitionPenalty;
        this.frequencyPenalty = b.frequencyPenalty;
        this.presencePenalty = b.presencePenalty;
        this.stopTokenIds = b.stopTokenIds == null ? new int[0] : b.stopTokenIds.clone();
    }

    /** 贪心采样（temperature = 0）。 */
    public static OMLXSamplingParams greedy() {
        return builder().temperature(0f).build();
    }

    public int maxTokens() { return maxTokens; }
    public float temperature() { return temperature; }
    public float topP() { return topP; }
    public int topK() { return topK; }
    public float repetitionPenalty() { return repetitionPenalty; }
    public float frequencyPenalty() { return frequencyPenalty; }
    public float presencePenalty() { return presencePenalty; }
    public int[] stopTokenIds() { return stopTokenIds; }

    /** 是否贪心解码。 */
    public boolean isGreedy() { return temperature <= 0f; }

    public static Builder builder() { return new Builder(); }

    /** 采样参数构造器。 */
    public static final class Builder {
        private int maxTokens = 256;
        private float temperature = 0f;
        private float topP = 1.0f;
        private int topK = -1;
        private float repetitionPenalty = 1.0f;
        private float frequencyPenalty = 0f;
        private float presencePenalty = 0f;
        private int[] stopTokenIds = new int[0];

        public Builder maxTokens(int v) { this.maxTokens = v; return this; }
        public Builder temperature(float v) { this.temperature = v; return this; }
        public Builder topP(float v) { this.topP = v; return this; }
        public Builder topK(int v) { this.topK = v; return this; }
        public Builder repetitionPenalty(float v) { this.repetitionPenalty = v; return this; }
        public Builder frequencyPenalty(float v) { this.frequencyPenalty = v; return this; }
        public Builder presencePenalty(float v) { this.presencePenalty = v; return this; }
        public Builder stopTokenIds(int[] v) { this.stopTokenIds = v; return this; }

        public OMLXSamplingParams build() { return new OMLXSamplingParams(this); }
    }
}
