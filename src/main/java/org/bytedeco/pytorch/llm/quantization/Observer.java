package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 量化观察器（对齐 Python {@code torch.ao.quantization.observer}）。
 *
 * <p><b>作用</b>：观察张量的数值分布，统计出量化所需的
 * {@code scale} 与 {@code zero_point}。这是静态量化（PTQ / QAT）的核心环节。</p>
 *
 * <p><b>对齐的 Python 观察器</b>：</p>
 * <ul>
 *   <li>{@code MinMaxObserver} → {@link #minMax()}</li>
 *   <li>{@code PerChannelMinMaxObserver} → {@link #perChannelMinMax()}</li>
 *   <li>{@code MovingAverageMinMaxObserver} → {@link #movingAverageMinMax()}</li>
 *   <li>{@code MovingAveragePerChannelMinMaxObserver}
 *       → {@link #movingAveragePerChannelMinMax()}</li>
 *   <li>{@code HistogramObserver} → {@link #histogram()}</li>
 *   <li>{@code PlaceholderObserver} → {@link #placeholder()}</li>
 *   <li>{@code NoopObserver} → {@link #noop()}</li>
 * </ul>
 *
 * <p><b>设计要点</b>：</p>
 * <ol>
 *   <li>观察结果以 {@link QParams}（scale + zero_point）形式输出；</li>
 *   <li>per-channel 模式下 scale/zero_point 是<b>数组</b>（长度 = 通道数）；</li>
 *   <li>{@link #reset()} 可以清空统计，供校准循环复用；</li>
 *   <li>{@link #stateDict()} / {@link #loadStateDict()} 支持保存与恢复观察器状态
 *       （对齐 Python 的 {@code get_observer_state_dict}）。</li>
 * </ol>
 */
public abstract class Observer {

    /** 量化参数（scale 与 zero_point）。 */
    public static final class QParams {
        private final float[] scale;
        private final int[] zeroPoint;
        private final QuantType quantType;
        private final Granularity granularity;

        public QParams(float[] scale, int[] zeroPoint, QuantType quantType, Granularity granularity) {
            this.scale = scale == null ? new float[0] : scale;
            this.zeroPoint = zeroPoint == null ? new int[0] : zeroPoint;
            this.quantType = quantType;
            this.granularity = granularity;
        }

        /** 标量（非 per-channel）便捷构造。 */
        public static QParams scalar(float scale, int zeroPoint, QuantType qt, Granularity g) {
            return new QParams(new float[]{scale}, new int[]{zeroPoint}, qt, g);
        }

        public float[] scale() { return scale.clone(); }
        public int[] zeroPoint() { return zeroPoint.clone(); }
        public QuantType quantType() { return quantType; }
        public Granularity granularity() { return granularity; }

        /** 是否为每组独立参数。 */
        public boolean isPerGroup() { return scale.length > 1 || granularity.isPerGroup(); }

        /** 唯一的 scale（per-tensor 场景）。 */
        public float singleScale() {
            if (scale.length == 0) throw new IllegalStateException("没有 scale");
            return scale[0];
        }

        /** 唯一的 zero_point（per-tensor 场景）。 */
        public int singleZeroPoint() {
            if (zeroPoint.length == 0) throw new IllegalStateException("没有 zero_point");
            return zeroPoint[0];
        }

        @Override public String toString() {
            return "QParams{quantType=" + quantType + ", granularity=" + granularity
                    + ", scale=" + (scale.length > 4
                        ? Arrays.toString(Arrays.copyOf(scale, 4)) + "…(共" + scale.length + ")"
                        : Arrays.toString(scale))
                    + ", zeroPoint=" + (zeroPoint.length > 4
                        ? Arrays.toString(Arrays.copyOf(zeroPoint, 4)) + "…(共" + zeroPoint.length + ")"
                        : Arrays.toString(zeroPoint))
                    + '}';
        }
    }

    // ------------------------------------------------------------------
    // 工厂
    // ------------------------------------------------------------------

    /** MinMax 观察器（per-tensor）。 */
    public static Observer minMax(QuantType qt) {
        return new MinMaxObserver(qt, Granularity.PER_TENSOR, false);
    }

    /** MinMax 观察器（per-tensor，可选 symmetric）。 */
    public static Observer minMax(QuantType qt, boolean symmetric) {
        return new MinMaxObserver(qt, Granularity.PER_TENSOR, symmetric);
    }

    /** Per-channel MinMax 观察器（权重常用）。 */
    public static Observer perChannelMinMax(QuantType qt) {
        return new MinMaxObserver(qt, Granularity.PER_CHANNEL, true);
    }

    /** Per-channel MinMax 观察器（可选 symmetric）。 */
    public static Observer perChannelMinMax(QuantType qt, boolean symmetric) {
        return new MinMaxObserver(qt, Granularity.PER_CHANNEL, symmetric);
    }

    /** 滑动平均 MinMax 观察器（per-tensor）。 */
    public static Observer movingAverageMinMax(QuantType qt) {
        return new MovingAverageObserver(qt, Granularity.PER_TENSOR, false, 0.01f);
    }

    /** 滑动平均 Per-channel MinMax 观察器。 */
    public static Observer movingAveragePerChannelMinMax(QuantType qt) {
        return new MovingAverageObserver(qt, Granularity.PER_CHANNEL, true, 0.01f);
    }

    /** 直方图观察器（更精细的分布刻画）。 */
    public static Observer histogram(QuantType qt) {
        return new HistogramObserver(qt, Granularity.PER_TENSOR, false);
    }

    /** Placeholder 观察器（量化参数由外部直接给出，不做统计）。 */
    public static Observer placeholder(QuantType qt) {
        return new PlaceholderObserver(qt);
    }

    /** Noop 观察器（不做任何量化，QAT 调试用）。 */
    public static Observer noop() {
        return new NoopObserver();
    }

    // ------------------------------------------------------------------
    // 抽象接口
    // ------------------------------------------------------------------

    /** 观察一个张量（更新内部统计）。 */
    public abstract void observe(Tensor t);

    /** 产出量化参数。 */
    public abstract QParams compute();

    /** 清空统计。 */
    public abstract void reset();

    /** 保存观察器状态。 */
    public abstract Map<String, Object> stateDict();

    /** 恢复观察器状态。 */
    public abstract void loadStateDict(Map<String, Object> state);

    /** 观察器名称（用于诊断）。 */
    public abstract String name();

    /**
     * 派生一个<b>全新的、状态为空</b>的同配置观察器。
     *
     * <p>用于「每个权重矩阵独立统计」的场景
     * （对齐 Python：{@code PerChannelMinMaxObserver} 是按模块实例创建的）。</p>
     */
    public Observer fork() {
        switch (this) {
            case MinMaxObserver o:
                return new MinMaxObserver(o.quantType(), o.granularity(), o.symmetric());
            case MovingAverageObserver o:
                return new MovingAverageObserver(o.quantType(), o.granularity(), o.symmetric(), o.momentum());
            case HistogramObserver o:
                return new HistogramObserver(o.quantType(), o.granularity(), o.symmetric());
            case PlaceholderObserver o:
                return new PlaceholderObserver(o.quantType());
            case NoopObserver o:
                return new NoopObserver();
            default:
                throw new IllegalStateException("不支持的观察器类型: " + getClass().getName());
        }
    }

    // ------------------------------------------------------------------
    // 工具方法
    // ------------------------------------------------------------------

    /**
     * 由 min/max 计算 scale 与 zero_point。
     *
     * <p>对齐 Python 的 {@code _calculate_qparams}：</p>
     * <pre>
     *   min_val = min(observed, 0)
     *   max_val = max(observed, 0)
     *   if symmetric:
     *       max_val = max(-min_val, max_val)
     *       min_val = -max_val
     *   scale = (max_val - min_val) / (qmax - qmin)
     *   if scale == 0: scale = 1
     *   zero_point = qmin - round(min_val / scale)
     *   zero_point = clamp(zero_point, qmin, qmax)
     * </pre>
     */
    protected static QParams qparamsFromMinMax(float minVal, float maxVal,
                                                 QuantType qt, boolean symmetric) {
        int qmin = qt.qmin();
        int qmax = qt.qmax();
        // ★ 关键：把 0 纳入值域 ★
        // 这样量化后的值能精确表示 0，避免 ReLU 输出被整体抬高。
        if (minVal > 0f) minVal = 0f;
        if (maxVal < 0f) maxVal = 0f;
        if (symmetric) {
            // ★ 对称量化：PyTorch 的 _calculate_qparams 语义 ★
            //   max_val_pos = max(-min_val_neg, max_val_pos)
            //   scale = max_val_pos / ((quant_max - quant_min) / 2)
            //   zero_point = 0        （qint8）
            //              = 128      （quint8 / uint8）
            // zero_point 是「固定值」，不是由 min/scale 反推出来的：
            //   qint8  → 0
            //   quint8 → 128（PyTorch 硬编码，不是 (qmin+qmax)/2）
            // 若反推，qint8 会得到 127 或 -1，与 PyTorch 不一致。
            float m = Math.max(Math.abs(minVal), Math.abs(maxVal));
            minVal = -m;
            maxVal = m;
            float scale = (maxVal - minVal) / (qmax - qmin);
            if (scale <= 0f || Float.isNaN(scale)) scale = 1f;
            scale = Math.max(scale, 1e-8f);
            int zeroPoint = qt.isSigned() ? 0 : 128;
            return QParams.scalar(scale, zeroPoint, qt, Granularity.PER_TENSOR);
        }
        float scale = (maxVal - minVal) / (qmax - qmin);
        if (scale <= 0f || Float.isNaN(scale)) scale = 1f;
        scale = Math.max(scale, 1e-8f);
        int zeroPoint = (int) Math.round(qmin - minVal / scale);
        zeroPoint = Math.max(qmin, Math.min(qmax, zeroPoint));
        return QParams.scalar(scale, zeroPoint, qt, Granularity.PER_TENSOR);
    }

    /** 从张量读出全局 min/max。 */
    protected static float[] globalMinMax(Tensor t) {
        float min = Float.MAX_VALUE;
        float max = -Float.MAX_VALUE;
        // 逐维求 min/max，再取全局
        long[] shape = t.shape();
        long numel = 1;
        for (long d : shape) numel *= d;
        if (numel == 0) return new float[]{0f, 0f};

        float[] flat = QuantTensorUtils.readFloats(t);
        for (float v : flat) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        if (flat.length == 0) return new float[]{0f, 0f};
        return new float[]{min, max};
    }

    /** 从张量读出 per-channel（第 0 维）的 min/max。 */
    protected static float[][] channelMinMax(Tensor t) {
        long[] shape = t.shape();
        if (shape.length == 0) {
            float[] mm = globalMinMax(t);
            return new float[][]{mm};
        }
        long channels = shape[0];
        Tensor flat = t.reshape(new long[]{channels, numelOf(shape, 1)}).contiguous();
        float[] data = QuantTensorUtils.readFloats(flat);
        int per = (int) numelOf(shape, 1);
        float[][] out = new float[(int) channels][2];
        for (int c = 0; c < channels; c++) {
            float min = Float.MAX_VALUE;
            float max = -Float.MAX_VALUE;
            int base = c * per;
            for (int i = 0; i < per; i++) {
                float v = data[base + i];
                if (v < min) min = v;
                if (v > max) max = v;
            }
            out[c][0] = min;
            out[c][1] = max;
        }
        return out;
    }

    private static long numelOf(long[] shape, int from) {
        long n = 1;
        for (int i = from; i < shape.length; i++) n *= shape[i];
        return n;
    }
}
