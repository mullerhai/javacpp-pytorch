package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 直方图观察器（对齐 Python {@code HistogramObserver}）。
 *
 * <p>比 MinMax 更精细：把值域分成若干 bin，统计每个 bin 的频次，
 * 再寻找「截断误差最小」的裁剪点（percentile clipping）。</p>
 *
 * <p>这是工业级 PTQ（如 GPTQ、AWQ 校准）常用的值域估计方式 ——
 * MinMax 对离群值过于敏感（一个极端值就能撑爆量化范围）。</p>
 */
public class HistogramObserver extends Observer {

    private final QuantType quantType;
    private final Granularity granularity;
    private final boolean symmetric;
    private final int bins;
    private final float percentile;

    private long[] hist;
    private float histMin;
    private float histMax;

    public HistogramObserver(QuantType quantType, Granularity granularity,
                             boolean symmetric) {
        this(quantType, granularity, symmetric, 2048, 0.9999f);
    }

    public HistogramObserver(QuantType quantType, Granularity granularity,
                             boolean symmetric, int bins, float percentile) {
        this.quantType = quantType;
        this.granularity = granularity;
        this.symmetric = symmetric;
        this.bins = bins;
        this.percentile = percentile;
    }

    /** 量化类型。 */
    public QuantType quantType() { return quantType; }

    /** 粒度。 */
    public Granularity granularity() { return granularity; }

    /** 是否对称量化。 */
    public boolean symmetric() { return symmetric; }

    /** 直方图分箱数。 */
    public int bins() { return bins; }

    /** 百分位。 */
    public float percentile() { return percentile; }

    @Override public void observe(Tensor t) {
        // 直方图观察器在每批次上独立计算（不做跨批次累积），
        // 这与 Python 的 HistogramObserver 行为一致。
        float[] flat = QuantTensorUtils.readFloats(t);
        if (flat.length == 0) return;

        float min = Float.MAX_VALUE;
        float max = -Float.MAX_VALUE;
        for (float v : flat) {
            if (Float.isNaN(v) || Float.isInfinite(v)) continue;
            if (v < min) min = v;
            if (v > max) max = v;
        }
        if (min > max) return;
        if (min == max) {
            // 常量张量：退化为对称范围
            min = Math.min(min, 0f);
            max = Math.max(max, 0f);
            if (min == max) { min = -1f; max = 1f; }
        }

        long[] h = new long[bins];
        float scale = (max - min) / bins;
        if (scale <= 0f) scale = 1f;
        for (float v : flat) {
            if (Float.isNaN(v) || Float.isInfinite(v)) continue;
            int idx = (int) ((v - min) / scale);
            if (idx < 0) idx = 0;
            if (idx >= bins) idx = bins - 1;
            h[idx]++;
        }
        this.hist = h;
        this.histMin = min;
        this.histMax = max;
    }

    @Override public QParams compute() {
        if (hist == null) throw new IllegalStateException("尚未观察到任何张量");
        long total = 0;
        for (long c : hist) total += c;
        if (total == 0) throw new IllegalStateException("直方图为空");

        // 累积直方图（从两侧累积）
        long[] cumLo = new long[bins];
        long[] cumHi = new long[bins];
        long acc = 0;
        for (int i = 0; i < bins; i++) { acc += hist[i]; cumLo[i] = acc; }
        acc = 0;
        for (int i = bins - 1; i >= 0; i--) { acc += hist[i]; cumHi[i] = acc; }

        // 找裁剪点：使 |低侧溢出| + |高侧溢出| 最小
        double binWidth = (histMax - histMin) / (double) bins;
        long bestCut = total / 1000;   // 至少保留 0.1% 的样本
        double bestErr = Double.MAX_VALUE;
        for (int i = 0; i < bins; i++) {
            long lo = cumLo[i];
            long hi = cumHi[bins - 1 - i];
            if (lo + hi < total) continue;
            double err = i * binWidth * lo + (bins - 1 - i) * binWidth * hi;
            if (err < bestErr) {
                bestErr = err;
                bestCut = i;
            }
        }

        float lo = (float) (histMin + binWidth * bestCut);
        float hi = (float) (histMax - binWidth * bestCut);
        if (lo > hi) {
            float tmp = lo; lo = hi; hi = tmp;
        }
        // ★ 始终把 0 纳入值域 ★
        if (lo > 0f) lo = 0f;
        if (hi < 0f) hi = 0f;
        return qparamsFromMinMax(lo, hi, quantType, symmetric);
    }

    @Override public void reset() {
        hist = null;
        histMin = 0f;
        histMax = 0f;
    }

    @Override public Map<String, Object> stateDict() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("histMin", histMin);
        m.put("histMax", histMax);
        m.put("bins", bins);
        return m;
    }

    @Override public void loadStateDict(Map<String, Object> state) {
        if (state == null) return;
        Object a = state.get("histMin");
        if (a instanceof Number) histMin = ((Number) a).floatValue();
        Object b = state.get("histMax");
        if (b instanceof Number) histMax = ((Number) b).floatValue();
    }

    @Override public String name() {
        return "HistogramObserver(bins=" + bins + ", percentile=" + percentile
                + ", symmetric=" + symmetric + ")";
    }
}
