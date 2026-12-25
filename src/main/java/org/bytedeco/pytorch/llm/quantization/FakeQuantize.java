package org.bytedeco.pytorch.llm.quantization;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;

import static org.bytedeco.pytorch.global.torch.clamp;
import static org.bytedeco.pytorch.global.torch.round;

/**
 * 伪量化（Fake Quantize，对齐 Python {@code torch.ao.quantization.FakeQuantize}）。
 *
 * <p><b>原理</b>：把浮点张量「量化→反量化」回浮点，
 * 数值被限制在量化格点上，但张量类型仍是浮点。
 * 这样：</p>
 * <ul>
 *   <li>前向传播的数值与真实量化推理一致（模拟量化误差）；</li>
 *   <li>反向传播可以用 STE（Straight-Through Estimator）正常传梯度；</li>
 *   <li>因此 QAT（量化感知训练）可以在浮点图上直接做。</li>
 * </ul>
 *
 * <p>量化公式：</p>
 * <pre>
 *   q = clamp(round(x / scale) + zero_point, qmin, qmax)
 *   x_dequant = (q - zero_point) * scale
 * </pre>
 */
public class FakeQuantize {

    private Observer observer;
    private boolean enabled = true;
    private Observer.QParams cached;

    public FakeQuantize(Observer observer) {
        this.observer = observer;
    }

    /** 启用 / 关闭（对齐 Python 的 {@code enable_fake_quant} / {@code disable_fake_quant}）。 */
    public FakeQuantize setEnabled(boolean enabled) {
        this.enabled = enabled;
        return this;
    }

    public boolean isEnabled() { return enabled; }

    public Observer observer() { return observer; }

    public FakeQuantize setObserver(Observer observer) {
        this.observer = observer;
        this.cached = null;
        return this;
    }

    /**
     * 伪量化。
     *
     * @param t 输入张量
     * @return 伪量化后的张量（浮点类型）
     */
    public Tensor fakeQuantize(Tensor t) {
        if (!enabled) return t;
        if (observer == null) throw new IllegalStateException("未设置观察器");
        Observer.QParams p = cached != null ? cached : observer.compute();
        cached = p;
        return apply(t, p);
    }

    /** 用给定参数直接做伪量化（不经过观察器）。 */
    public static Tensor apply(Tensor t, Observer.QParams p) {
        float[] scale = p.scale();
        int[] zp = p.zeroPoint();
        if (scale.length == 0) return t;

        // per-tensor 快路径
        if (scale.length == 1) {
            return applyScalar(t, scale[0], zp[0], p.quantType());
        }

        // per-channel：沿第 0 维分组
        long[] shape = t.shape();
        if (shape.length == 0) return t;
        long channels = shape[0];
        int per = (int) (t.numel() / Math.max(1, channels));
        Tensor flat = t.reshape(new long[]{channels, per});
        TensorVector chunks = flat.chunk(channels, 0);
        TensorVector results = new TensorVector(channels);
        for (int c = 0; c < channels; c++) {
            int s = Math.min(c, scale.length - 1);
            int zpIdx = Math.min(s, zp.length - 1);
            // ★ 必须用参数自带的量化类型做 clamp ★
            results.put(c, applyScalar(chunks.get(c), scale[s], zp[zpIdx], p.quantType()));
        }
        return QuantTensorUtils.concatChunks(results, t.shape());
    }

    private static Tensor applyScalar(Tensor t, float scale, int zeroPoint, QuantType qt) {
        float inv = 1.0f / (scale == 0f ? 1e-8f : scale);
        Tensor scaled = t.mul(new Scalar(inv));
        Tensor shifted = scaled.add(new Scalar((float) zeroPoint));
        Tensor rounded = round(shifted);
        Tensor clamped = clamp(rounded,
                new ScalarOptional(new Scalar(qt.qmin())),
                new ScalarOptional(new Scalar(qt.qmax())));
        Tensor deq = clamped.sub(new Scalar((float) zeroPoint)).mul(new Scalar(scale));
        return deq;
    }

    /** 清空缓存（参数更新后需调用）。 */
    public void invalidateCache() {
        cached = null;
    }

    @Override public String toString() {
        return "FakeQuantize(observer=" + (observer == null ? "null" : observer.name())
                + ", enabled=" + enabled + ")";
    }
}
