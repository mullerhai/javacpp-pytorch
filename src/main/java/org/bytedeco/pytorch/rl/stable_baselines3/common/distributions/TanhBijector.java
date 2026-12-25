/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.distributions;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * Bijective transformation of a probability distribution using a squashing function (tanh).
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/distributions.py:627-670}
 * （{@code class TanhBijector}）。</b></p>
 *
 * <p><b>Python 实现要点：</b></p>
 * <ul>
 *   <li>{@code forward(x) = th.tanh(x)}；</li>
 *   <li>{@code atanh(x) = 0.5 * (x.log1p() - (-x).log1p())}
 *       —— 来自 Pyro，<b>比 {@code 0.5*log((1+x)/(1-x))} 数值稳定得多</b>
 *       （后者在 |x|→1 时会溢出成 inf）；</li>
 *   <li>{@code inverse(y)} 先把 y 裁剪到 {@code [-1+eps, 1-eps]} 再 atanh，避免 NaN；</li>
 *   <li>{@code log_prob_correction(x) = log(1 - tanh(x)^2 + epsilon)}
 *       —— SAC 原始实现里的 tanh 压缩修正项。</li>
 * </ul>
 */
public class TanhBijector {

    /**
     * Small value to avoid NaN due to numerical imprecision.
     *
     * <p>Python: {@code epsilon: float = 1e-6}。</p>
     */
    public final float epsilon;

    public TanhBijector() {
        this(1e-6f);
    }

    public TanhBijector(float epsilon) {
        this.epsilon = epsilon;
    }

    /**
     * {@code th.tanh(x)}.
     *
     * <p><b>对应 Python：{@code common/distributions.py:640-641}。</b></p>
     */
    public static Tensor forward(Tensor x) {
        if (x == null || x.isNull()) {
            return x;
        }
        return torch.tanh(x);
    }

    /**
     * Inverse of Tanh.
     *
     * <p><b>对应 Python：{@code common/distributions.py:643-651}
     * （{@code atanh}）。</b></p>
     *
     * <p>Python 语义：{@code 0.5 * (x.log1p() - (-x).log1p())}。</p>
     *
     * @param x 输入
     * @return {@code atanh(x)}
     */
    public static Tensor atanh(Tensor x) {
        if (x == null || x.isNull()) {
            return x;
        }
        // 0.5 * (log1p(x) - log1p(-x))
        Tensor log1pX = torch.log1p(x);
        Tensor log1pNegX = torch.log1p(x.neg());
        return log1pX.sub(log1pNegX).mul(new Scalar(0.5f));
    }

    /**
     * Inverse tanh.
     *
     * <p><b>对应 Python：{@code common/distributions.py:653-663}
     * （{@code inverse}）。</b></p>
     *
     * <p>Python 语义：先裁剪到 {@code [-1+eps, 1-eps]} 再 atanh，
     * 避免 {@code log(0)} 产生 NaN。</p>
     *
     * @param y 输入（通常在 {@code [-1,1]}）
     * @return {@code atanh(clamp(y))}
     */
    public static Tensor inverse(Tensor y) {
        if (y == null || y.isNull()) {
            return y;
        }
        // th.finfo(y.dtype).eps for float32 = 1.1920929e-07
        float eps = 1.1920929e-07f;
        Tensor clipped = y.clamp(
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(-1.0f + eps)),
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(1.0f - eps)));
        return atanh(clipped);
    }

    /**
     * Squash correction (from original SAC implementation).
     *
     * <p><b>对应 Python：{@code common/distributions.py:665-668}
     * （{@code log_prob_correction}）。</b></p>
     *
     * @param x 输入
     * @return {@code log(1 - tanh(x)^2 + epsilon)}
     */
    public Tensor logProbCorrection(Tensor x) {
        if (x == null || x.isNull()) {
            return x;
        }
        Tensor th = torch.tanh(x);
        Tensor one = torch.ones_like(th);
        return torch.log(one.sub(th.mul(th)).add(new Scalar(epsilon)));
    }
}
