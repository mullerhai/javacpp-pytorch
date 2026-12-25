/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.noise;

import java.util.Random;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

/**
 * A Gaussian action noise.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/noise.py:28-47}
 * （{@code class NormalActionNoise(ActionNoise)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, mean, sigma, dtype=np.float32):
 *     self._mu = mean
 *     self._sigma = sigma
 *     self._dtype = dtype
 *
 * def __call__(self) -> np.ndarray:
 *     return np.random.normal(self._mu, self._sigma).astype(self._dtype)
 * }</pre>
 *
 * <p><b>1:1 约束</b>：{@code mean} 与 {@code sigma} 都是<b>逐元素</b>的数组，
 * 不是标量。Java 侧用 {@code float[]} 承载，支持逐元素语义。</p>
 */
public class NormalActionNoise extends ActionNoise {

    /** Mean value of the noise。 */
    protected final float[] mu;

    /** Scale of the noise (std here)。 */
    protected final float[] sigma;

    /** 随机数发生器（Python 用 {@code np.random} 全局状态）。 */
    protected final Random random;

    public NormalActionNoise(float[] mu, float[] sigma) {
        this(mu, sigma, new Random());
    }

    /**
     * @param mu    Mean value of the noise
     * @param sigma Scale of the noise (std here)
     * @param random the random source (for reproducibility)
     */
    public NormalActionNoise(float[] mu, float[] sigma, Random random) {
        if (mu == null || sigma == null) {
            throw new IllegalArgumentException("mean and sigma must not be null");
        }
        if (mu.length != sigma.length) {
            throw new IllegalArgumentException(
                    "mean and sigma must have the same length, got " + mu.length + " vs " + sigma.length);
        }
        this.mu = mu.clone();
        this.sigma = sigma.clone();
        this.random = random == null ? new Random() : random;
    }

    /**
     * @param mean  scalar mean
     * @param std   scalar std
     * @param dim   the noise dimension
     */
    public NormalActionNoise(float mean, float std, int dim) {
        this(constant(mean, dim), constant(std, dim));
    }

    private static float[] constant(float v, int n) {
        float[] a = new float[n];
        java.util.Arrays.fill(a, v);
        return a;
    }

    @Override
    public Tensor sample() {
        // np.random.normal(self._mu, self._sigma) —— 逐元素
        float[] noise = new float[mu.length];
        for (int i = 0; i < mu.length; i++) {
            noise[i] = (float) (mu[i] + sigma[i] * random.nextGaussian());
        }
        return toTensor(noise);
    }

    @Override
    public ActionNoise copy() {
        return new NormalActionNoise(mu, sigma, random);
    }

    @Override
    public String toString() {
        return "NormalActionNoise(mu=" + java.util.Arrays.toString(mu)
                + ", sigma=" + java.util.Arrays.toString(sigma) + ")";
    }

    /**
     * Build a float32 tensor from the given array.
     *
     * @param values the values
     * @return the tensor
     */
    static Tensor toTensor(float[] values) {
        try {
            return org.bytedeco.pytorch.global.torch.tensor(values).to(org.bytedeco.pytorch.global.torch.kFloat());
        } catch (Throwable t) {
            return org.bytedeco.pytorch.global.torch.zeros(new long[]{values.length});
        }
    }
}
