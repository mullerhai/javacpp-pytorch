package org.bytedeco.pytorch.llm.quantization;

/**
 * 量化类型（对齐 Python {@code torch.ao.quantization.QuantType}）。
 *
 * <p>Python 侧定义：</p>
 * <pre>
 *   QuantType.QINT8  = "qint8"
 *   QuantType.QUINT8 = "quint8"
 * </pre>
 *
 * <p><b>语义差异</b>：</p>
 * <ul>
 *   <li>{@code QINT8}：有符号 int8，权重常用，零点固定为 0（非对称）；</li>
 *   <li>{@code QUINT8}：无符号 uint8，零点可变（对称或非对称均可），
 *       激活量化常用（ReLU 输出天然非负）。</li>
 * </ul>
 */
public enum QuantType {
    /** 有符号 8 位整数量化。 */
    QINT8("qint8", true, -128, 127),
    /** 无符号 8 位整数量化。 */
    QUINT8("quint8", false, 0, 255);

    private final String key;
    private final boolean signed;
    private final int qmin;
    private final int qmax;

    QuantType(String key, boolean signed, int qmin, int qmax) {
        this.key = key;
        this.signed = signed;
        this.qmin = qmin;
        this.qmax = qmax;
    }

    public String key() { return key; }

    /** 是否为有符号量化。 */
    public boolean isSigned() { return signed; }

    /** 量化后的最小值。 */
    public int qmin() { return qmin; }

    /** 量化后的最大值。 */
    public int qmax() { return qmax; }

    /** 量化区间宽度（qmax - qmin）。 */
    public int range() { return qmax - qmin; }

    public static QuantType fromKey(String s) {
        for (QuantType q : values()) {
            if (q.key.equals(s)) return q;
        }
        throw new IllegalArgumentException("未知的量化类型: " + s);
    }

    @Override public String toString() { return key; }
}
