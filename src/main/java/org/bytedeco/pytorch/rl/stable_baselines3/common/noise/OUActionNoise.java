/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.noise;

import java.util.Random;

/**
 * Backward-compatible alias for {@link OrnsteinUhlenbeckActionNoise}.
 *
 * <p>★ Added with the V2 enterprise enhancements ★</p>
 *
 * <p>Java 侧早期版本用的是 {@code OUActionNoise}（标量版），
 * 而 Python SB3 的类名是 {@code OrnsteinUhlenbeckActionNoise}（数组版）。
 * 本类保留旧名字以免破坏既有调用，同时提供 Python 1:1 的构造签名。</p>
 */
public class OUActionNoise extends OrnsteinUhlenbeckActionNoise {

    /**
     * @param mu    scalar mean
     * @param theta Rate of mean reversion
     * @param sigma Scale of the noise
     * @param dim   the noise dimension
     */
    public OUActionNoise(float mu, float theta, float sigma, int dim) {
        super(constant(mu, dim), constant(sigma, dim), theta, 1e-2f, null, new Random());
    }

    private static float[] constant(float v, int n) {
        float[] a = new float[n];
        java.util.Arrays.fill(a, v);
        return a;
    }
}
