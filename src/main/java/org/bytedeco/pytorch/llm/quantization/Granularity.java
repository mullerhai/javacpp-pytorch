package org.bytedeco.pytorch.llm.quantization;

import java.util.Objects;

/**
 * 量化粒度（对齐 Python {@code torch.ao.quantization.Granularity}）。
 *
 * <p>Python 侧定义：</p>
 * <pre>
 *   Granularity.PER_TENSOR   = "per_tensor"
 *   Granularity.PER_CHANNEL  = "per_channel"
 *   Granularity.PER_GROUP    = "per_group"
 *   Granularity.PER_BLOCK    = "per_block"
 *   Granularity.PER_TOKEN    = "per_token"
 *   Granularity.PER_ROW      = "per_row"
 * </pre>
 */
public enum Granularity {
    /** 整个张量共用一组量化参数。 */
    PER_TENSOR("per_tensor"),
    /** 每个输出通道一组量化参数（权重最常用）。 */
    PER_CHANNEL("per_channel"),
    /** 每 group_size 个元素一组量化参数（GPTQ/AWQ 风格）。 */
    PER_GROUP("per_group"),
    /** 每 block_size 个元素一组量化参数（MXFP4/NVFP4 风格）。 */
    PER_BLOCK("per_block"),
    /** 每个 token 一组量化参数（激活量化）。 */
    PER_TOKEN("per_token"),
    /** 每行一组量化参数。 */
    PER_ROW("per_row");

    private final String key;

    Granularity(String key) {
        this.key = key;
    }

    /** Python 侧的字符串标识。 */
    public String key() {
        return key;
    }

    /** 按 Python 字符串解析。 */
    public static Granularity fromKey(String s) {
        for (Granularity g : values()) {
            if (g.key.equals(s)) return g;
        }
        throw new IllegalArgumentException("未知的量化粒度: " + s);
    }

    /**
     * 是否需要「每组独立的 scale/zero_point」。
     *
     * <p>只有 {@link #PER_TENSOR} 是全局共享参数。</p>
     */
    public boolean isPerGroup() {
        return this != PER_TENSOR;
    }

    @Override public String toString() { return key; }
}
