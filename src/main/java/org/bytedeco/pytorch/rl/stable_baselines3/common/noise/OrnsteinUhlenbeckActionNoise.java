/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.noise;

import java.util.Random;

import org.bytedeco.pytorch.Tensor;

/**
 * An Ornstein-Uhlenbeck action noise, designed to approximate Brownian motion with friction.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/noise.py:49-99}
 * （{@code class OrnsteinUhlenbeckActionNoise(ActionNoise)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, mean, sigma, theta=0.15, dt=1e-2, initial_noise=None, dtype=np.float32):
 *     self._theta = theta
 *     self._mu = mean
 *     self._sigma = sigma
 *     self._dt = dt
 *     self._dtype = dtype
 *     self.initial_noise = initial_noise
 *     self.noise_prev = np.zeros_like(self._mu)
 *     self.reset()
 *
 * def __call__(self) -> np.ndarray:
 *     noise = (
 *         self.noise_prev
 *         + self._theta * (self._mu - self.noise_prev) * self._dt
 *         + self._sigma * np.sqrt(self._dt) * np.random.normal(size=self._mu.shape)
 *     )
 *     self.noise_prev = noise
 *     return noise.astype(self._dtype)
 *
 * def reset(self) -> None:
 *     self.noise_prev = self.initial_noise if self.initial_noise is not None else np.zeros_like(self._mu)
 * }</pre>
 *
 * <p><b>1:1 约束</b>：注意 {@code sigma * sqrt(dt) * N(0,1)} 这一项的
 * {@code dt} 只在 {@code sqrt(dt)} 中出现一次（不是 {@code dt} 也不是 {@code dt^2}）。</p>
 */
public class OrnsteinUhlenbeckActionNoise extends ActionNoise {

    /** Rate of mean reversion。 */
    protected final float theta;

    /** Mean of the noise。 */
    protected final float[] mu;

    /** Scale of the noise。 */
    protected final float[] sigma;

    /** Timestep for the noise。 */
    protected final float dt;

    /** Initial value for the noise output (if null: zeros)。 */
    protected final float[] initialNoise;

    /** 上一时刻的噪声值。 */
    protected float[] noisePrev;

    /** 随机数发生器。 */
    protected final Random random;

    public OrnsteinUhlenbeckActionNoise(float[] mu, float[] sigma) {
        this(mu, sigma, 0.15f, 1e-2f, null, new Random());
    }

    /**
     * @param mu          Mean of the noise
     * @param sigma       Scale of the noise
     * @param theta       Rate of mean reversion
     * @param dt          Timestep for the noise
     * @param initialNoise Initial value for the noise output (if null: zeros)
     * @param random      the random source (for reproducibility)
     */
    public OrnsteinUhlenbeckActionNoise(float[] mu, float[] sigma, float theta, float dt,
                                        float[] initialNoise, Random random) {
        if (mu == null || sigma == null) {
            throw new IllegalArgumentException("mean and sigma must not be null");
        }
        if (mu.length != sigma.length) {
            throw new IllegalArgumentException(
                    "mean and sigma must have the same length, got " + mu.length + " vs " + sigma.length);
        }
        this.mu = mu.clone();
        this.sigma = sigma.clone();
        this.theta = theta;
        this.dt = dt;
        this.initialNoise = initialNoise == null ? null : initialNoise.clone();
        this.random = random == null ? new Random() : random;
        this.noisePrev = new float[mu.length];
        this.reset();
    }

    /**
     * @param mu    scalar mean
     * @param sigma scalar std
     * @param theta Rate of mean reversion
     * @param dt    Timestep for the noise
     */
    public OrnsteinUhlenbeckActionNoise(float mu, float sigma, float theta, float dt) {
        this(constant(mu), constant(sigma), theta, dt, null, new Random());
    }

    private static float[] constant(float v) {
        return new float[]{v};
    }

    @Override
    public Tensor sample() {
        // noise = noise_prev
        //       + theta * (mu - noise_prev) * dt
        //       + sigma * sqrt(dt) * N(0, 1)
        float sqrtDt = (float) Math.sqrt(dt);
        float[] noise = new float[mu.length];
        for (int i = 0; i < mu.length; i++) {
            noise[i] = noisePrev[i]
                    + theta * (mu[i] - noisePrev[i]) * dt
                    + sigma[i] * sqrtDt * (float) random.nextGaussian();
        }
        this.noisePrev = noise;
        return NormalActionNoise.toTensor(noise);
    }

    @Override
    public void reset() {
        if (initialNoise != null) {
            this.noisePrev = initialNoise.clone();
        } else {
            this.noisePrev = new float[mu.length];
        }
    }

    @Override
    public ActionNoise copy() {
        return new OrnsteinUhlenbeckActionNoise(mu, sigma, theta, dt, initialNoise, random);
    }

    @Override
    public String toString() {
        return "OrnsteinUhlenbeckActionNoise(mu=" + java.util.Arrays.toString(mu)
                + ", sigma=" + java.util.Arrays.toString(sigma) + ")";
    }
}
