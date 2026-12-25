/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common;

/**
 * Metrics recorded during a training update.
 *
 * <p>Mirrors the keys Python SB3 logs under {@code train/}: the policy loss,
 * the value loss, the entropy, the approximate KL divergence between the old
 * and the new policy, the fraction of samples whose importance ratio was
 * clipped, and the explained variance of the value function.</p>
 *
 * <p>Having them as a value object lets tests assert that an update actually
 * happened — the previous implementation performed no gradient step at all,
 * so there was nothing to observe.</p>
 */
public class TrainMetrics {

    /** Total loss of the last update. */
    public float loss = 0f;

    /** Policy (surrogate) loss. */
    public float policyLoss = 0f;

    /** Value function loss. */
    public float valueLoss = 0f;

    /** Mean entropy of the action distribution. */
    public float entropy = 0f;

    /** Approximate KL divergence between the old and the new policy. */
    public float approxKL = 0f;

    /** Fraction of samples whose importance ratio was clipped. */
    public float clipFraction = 0f;

    /** Explained variance of the value function. */
    public float explainedVariance = 0f;

    /** Number of gradient steps performed in the last update. */
    public int nUpdates = 0;

    @Override
    public String toString() {
        return String.format(
            "TrainMetrics{loss=%.5f, policyLoss=%.5f, valueLoss=%.5f, entropy=%.5f, "
            + "approxKL=%.6f, clipFraction=%.4f, explainedVariance=%.4f, nUpdates=%d}",
            loss, policyLoss, valueLoss, entropy, approxKL, clipFraction,
            explainedVariance, nUpdates);
    }
}
