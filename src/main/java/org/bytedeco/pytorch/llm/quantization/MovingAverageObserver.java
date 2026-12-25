package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 滑动平均 MinMax 观察器（对齐 Python
 * {@code MovingAverageMinMaxObserver} / {@code MovingAveragePerChannelMinMaxObserver}）。
 *
 * <p>用指数滑动平均（EMA）平滑 min/max，避免单批次的异常值导致量化范围抖动。
 * Python 侧的衰减系数默认是 {@code 0.01}。</p>
 */
public class MovingAverageObserver extends Observer {

    private final QuantType quantType;
    private final Granularity granularity;
    private final boolean symmetric;
    private final float decay;

    private float avgMin;
    private float avgMax;
    private float[] chAvgMin;
    private float[] chAvgMax;
    private int count;

    public MovingAverageObserver(QuantType quantType, Granularity granularity,
                                 boolean symmetric, float decay) {
        this.quantType = quantType;
        this.granularity = granularity;
        this.symmetric = symmetric;
        this.decay = decay;
    }

    /** 量化类型。 */
    public QuantType quantType() { return quantType; }

    /** 粒度。 */
    public Granularity granularity() { return granularity; }

    /** 是否对称量化。 */
    public boolean symmetric() { return symmetric; }

    /** 滑动平均衰减系数。 */
    public float momentum() { return decay; }

    @Override public void observe(Tensor t) {
        count++;
        if (granularity == Granularity.PER_CHANNEL) {
            float[][] mm = channelMinMax(t);
            if (chAvgMin == null) {
                chAvgMin = new float[mm.length];
                chAvgMax = new float[mm.length];
                for (int i = 0; i < mm.length; i++) {
                    chAvgMin[i] = mm[i][0];
                    chAvgMax[i] = mm[i][1];
                }
            } else {
                for (int i = 0; i < Math.min(mm.length, chAvgMin.length); i++) {
                    chAvgMin[i] = decay * chAvgMin[i] + (1 - decay) * mm[i][0];
                    chAvgMax[i] = decay * chAvgMax[i] + (1 - decay) * mm[i][1];
                }
            }
        } else {
            float[] mm = globalMinMax(t);
            if (count == 1) {
                avgMin = mm[0];
                avgMax = mm[1];
            } else {
                avgMin = decay * avgMin + (1 - decay) * mm[0];
                avgMax = decay * avgMax + (1 - decay) * mm[1];
            }
        }
    }

    @Override public QParams compute() {
        if (count == 0) throw new IllegalStateException("尚未观察到任何张量");
        if (granularity == Granularity.PER_CHANNEL) {
            float[] scale = new float[chAvgMin.length];
            int[] zp = new int[chAvgMin.length];
            for (int i = 0; i < chAvgMin.length; i++) {
                QParams p = qparamsFromMinMax(chAvgMin[i], chAvgMax[i], quantType, symmetric);
                scale[i] = p.singleScale();
                zp[i] = p.singleZeroPoint();
            }
            return new QParams(scale, zp, quantType, granularity);
        }
        return qparamsFromMinMax(avgMin, avgMax, quantType, symmetric);
    }

    @Override public void reset() {
        avgMin = 0f;
        avgMax = 0f;
        chAvgMin = null;
        chAvgMax = null;
        count = 0;
    }

    @Override public Map<String, Object> stateDict() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("avgMin", avgMin);
        m.put("avgMax", avgMax);
        m.put("chAvgMin", chAvgMin);
        m.put("chAvgMax", chAvgMax);
        m.put("count", count);
        m.put("decay", decay);
        return m;
    }

    @Override public void loadStateDict(Map<String, Object> state) {
        if (state == null) return;
        Object a = state.get("avgMin");
        if (a instanceof Number) avgMin = ((Number) a).floatValue();
        Object b = state.get("avgMax");
        if (b instanceof Number) avgMax = ((Number) b).floatValue();
        Object cmn = state.get("chAvgMin");
        if (cmn instanceof float[]) chAvgMin = (float[]) cmn;
        Object cmx = state.get("chAvgMax");
        if (cmx instanceof float[]) chAvgMax = (float[]) cmx;
        Object c = state.get("count");
        if (c instanceof Number) count = ((Number) c).intValue();
    }

    @Override public String name() {
        return (granularity == Granularity.PER_CHANNEL
                ? "MovingAveragePerChannelMinMaxObserver" : "MovingAverageMinMaxObserver")
                + "(decay=" + decay + ", symmetric=" + symmetric + ")";
    }
}
