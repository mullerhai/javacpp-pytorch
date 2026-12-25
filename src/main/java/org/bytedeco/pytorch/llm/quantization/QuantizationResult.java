package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 量化结果容器。
 *
 * <p>承载 {@link QuantizationApi} 各流程的产出：</p>
 * <ul>
 *   <li>量化后的权重张量（按输出通道索引）；</li>
 *   <li>每个输出通道对应的 {@code scale} / {@code zero_point}；</li>
 *   <li>流程标记（prepared / converted / dynamic / qat）；</li>
 *   <li>量化误差指标（相对误差、最大绝对误差）。</li>
 * </ul>
 *
 * <p><b>企业级要点</b>：量化误差必须可量化评估 ——
 * 「量化完不报错」不代表「量化后精度可接受」。
 * 本类提供 {@link #errorMetrics()} 输出 SNR / 相对误差等指标。</p>
 */
public class QuantizationResult {

    /** 单个输出通道的量化参数。 */
    public static final class ChannelParams {
        private final float[] scale;
        private final int[] zeroPoint;
        private final Tensor quantizedWeight;

        public ChannelParams(float[] scale, int[] zeroPoint, Tensor quantizedWeight) {
            this.scale = scale;
            this.zeroPoint = zeroPoint;
            this.quantizedWeight = quantizedWeight;
        }

        public float[] scale() { return scale.clone(); }
        public int[] zeroPoint() { return zeroPoint.clone(); }
        public Tensor quantizedWeight() { return quantizedWeight; }
    }

    private final Module model;
    private final Map<Integer, ChannelParams> channels = new LinkedHashMap<>();
    private QConfig qConfig;
    private boolean prepared;
    private boolean converted;
    private boolean dynamic;
    private boolean qat;

    public QuantizationResult(Module model) {
        this.model = model;
    }

    public Module model() { return model; }
    public QConfig qConfig() { return qConfig; }
    public void setQConfig(QConfig q) { this.qConfig = q; }
    public boolean isPrepared() { return prepared; }
    public void setPrepared(boolean v) { this.prepared = v; }
    public boolean isConverted() { return converted; }
    public void setConverted(boolean v) { this.converted = v; }
    public boolean isDynamic() { return dynamic; }
    public void setDynamic(boolean v) { this.dynamic = v; }
    public boolean isQat() { return qat; }
    public void setQat(boolean v) { this.qat = v; }

    /** 记录某输出通道的量化结果。 */
    public void putQuantizedWeight(int outChannel, Tensor quantizedWeight, Observer.QParams qp) {
        channels.put(outChannel, new ChannelParams(qp.scale(), qp.zeroPoint(), quantizedWeight));
    }

    /** 已量化的输出通道数。 */
    public int quantizedChannelCount() { return channels.size(); }

    /** 取某输出通道的量化权重。 */
    public Tensor quantizedWeight(int outChannel) {
        ChannelParams p = channels.get(outChannel);
        return p == null ? null : p.quantizedWeight();
    }

    /** 取某输出通道的量化参数。 */
    public ChannelParams channelParams(int outChannel) { return channels.get(outChannel); }

    /** 所有量化权重。 */
    public Map<Integer, ChannelParams> all() { return channels; }

    /**
     * 计算量化误差指标。
     *
     * @param original 原始权重
     * @param quantized 量化后（含反量化）的权重
     * @return 误差指标 map
     */
    public static Map<String, Double> errorMetrics(Tensor original, Tensor quantized) {
        Map<String, Double> m = new LinkedHashMap<>();
        float[] a = QuantTensorUtils.readFloats(original);
        float[] b = QuantTensorUtils.readFloats(quantized);
        int n = Math.min(a.length, b.length);
        if (n == 0) {
            m.put("元素数", 0.0);
            return m;
        }
        double sumErr2 = 0;
        double sumSig2 = 0;
        double maxAbs = 0;
        double maxRel = 0;
        for (int i = 0; i < n; i++) {
            double d = (double) a[i] - (double) b[i];
            sumErr2 += d * d;
            sumSig2 += (double) a[i] * (double) a[i];
            double ad = Math.abs(d);
            if (ad > maxAbs) maxAbs = ad;
            double denom = Math.abs(a[i]);
            if (denom > 1e-8) {
                double rel = ad / denom;
                if (rel > maxRel) maxRel = rel;
            }
        }
        double mse = sumErr2 / n;
        double snr = sumSig2 > 0 ? 10 * Math.log10(sumSig2 / (sumErr2 > 0 ? sumErr2 : 1e-30)) : Double.POSITIVE_INFINITY;
        m.put("元素数", (double) n);
        m.put("均方误差MSE", mse);
        m.put("信噪比SNR(dB)", snr);
        m.put("最大绝对误差", maxAbs);
        m.put("最大相对误差", maxRel);
        return m;
    }

    @Override public String toString() {
        return "QuantizationResult{prepared=" + prepared + ", converted=" + converted
                + ", dynamic=" + dynamic + ", qat=" + qat
                + ", quantizedChannels=" + channels.size() + "}";
    }
}
