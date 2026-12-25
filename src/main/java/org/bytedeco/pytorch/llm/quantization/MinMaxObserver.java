package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * MinMax 观察器（对齐 Python {@code MinMaxObserver} /
 * {@code PerChannelMinMaxObserver}）。
 *
 * <p>直接统计张量的 min / max，作为量化值域。</p>
 */
public class MinMaxObserver extends Observer {

    private final QuantType quantType;
    private final Granularity granularity;
    private final boolean symmetric;

    // 累计统计
    private float minValue = Float.MAX_VALUE;
    private float maxValue = -Float.MAX_VALUE;
    private float[] chMin;
    private float[] chMax;

    public MinMaxObserver(QuantType quantType, Granularity granularity, boolean symmetric) {
        this.quantType = quantType;
        this.granularity = granularity;
        this.symmetric = symmetric;
    }

    /** 量化类型。 */
    public QuantType quantType() { return quantType; }

    /** 粒度。 */
    public Granularity granularity() { return granularity; }

    /** 是否对称量化。 */
    public boolean symmetric() { return symmetric; }

    @Override public void observe(Tensor t) {
        if (granularity == Granularity.PER_CHANNEL) {
            float[][] mm = channelMinMax(t);
            if (chMin == null) {
                chMin = new float[mm.length];
                chMax = new float[mm.length];
                for (int i = 0; i < mm.length; i++) {
                    chMin[i] = mm[i][0];
                    chMax[i] = mm[i][1];
                }
            } else {
                for (int i = 0; i < Math.min(mm.length, chMin.length); i++) {
                    if (mm[i][0] < chMin[i]) chMin[i] = mm[i][0];
                    if (mm[i][1] > chMax[i]) chMax[i] = mm[i][1];
                }
            }
        } else {
            float[] mm = globalMinMax(t);
            if (mm[0] < minValue) minValue = mm[0];
            if (mm[1] > maxValue) maxValue = mm[1];
        }
    }

    @Override public QParams compute() {
        int qmin = quantType.qmin();
        int qmax = quantType.qmax();
        if (granularity == Granularity.PER_CHANNEL) {
            if (chMin == null) {
                // ★ 尚未观察到任何张量：返回可用的默认参数，而不是抛异常 ★
                // 对齐 Python：未校准时 scale=1 / zp=0，模型仍可前向传播。
                return Observer.QParams.scalar(1f, 0, quantType, Granularity.PER_TENSOR);
            }
            float[] scale = new float[chMin.length];
            int[] zp = new int[chMin.length];
            for (int i = 0; i < chMin.length; i++) {
                QParams p = qparamsFromMinMax(chMin[i], chMax[i], quantType, symmetric);
                scale[i] = p.singleScale();
                zp[i] = p.singleZeroPoint();
            }
            return new QParams(scale, zp, quantType, granularity);
        }
        if (minValue == Float.MAX_VALUE) {
            // ★ 尚未观察到任何张量：返回可用的默认参数 ★
            return Observer.QParams.scalar(1f, 0, quantType, Granularity.PER_TENSOR);
        }
        return qparamsFromMinMax(minValue, maxValue, quantType, symmetric);
    }

    @Override public void reset() {
        minValue = Float.MAX_VALUE;
        maxValue = -Float.MAX_VALUE;
        chMin = null;
        chMax = null;
    }

    @Override public Map<String, Object> stateDict() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("min", minValue);
        m.put("max", maxValue);
        m.put("chMin", chMin);
        m.put("chMax", chMax);
        return m;
    }

    @Override public void loadStateDict(Map<String, Object> state) {
        if (state == null) return;
        Object mn = state.get("min");
        if (mn instanceof Number) minValue = ((Number) mn).floatValue();
        Object mx = state.get("max");
        if (mx instanceof Number) maxValue = ((Number) mx).floatValue();
        Object cmn = state.get("chMin");
        if (cmn instanceof float[]) chMin = (float[]) cmn;
        Object cmx = state.get("chMax");
        if (cmx instanceof float[]) chMax = (float[]) cmx;
    }

    @Override public String name() {
        return (granularity == Granularity.PER_CHANNEL ? "PerChannelMinMaxObserver" : "MinMaxObserver")
                + "(symmetric=" + symmetric + ", quantType=" + quantType + ")";
    }
}
