/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.td3;

/**
 * Metrics recorded during a TD3 update.
 *
 * <p>Mirrors the keys that Python SB3 logs under {@code train/}:</p>
 * <ul>
 *   <li>{@code train/critic_loss}</li>
 *   <li>{@code train/actor_loss}</li>
 *   <li>{@code train/q_values}</li>
 *   <li>{@code train/target_values}</li>
 * </ul>
 */
public class TD3TrainMetrics {

    /** The sum of the two critic MSE losses. */
    public float criticLoss = 0f;

    /** The actor loss {@code -Q1(s, mu(s)).mean()} (0 on skipped policy steps). */
    public float actorLoss = 0f;

    /** The mean Q-value of the sampled transitions. */
    public float qValue = 0f;

    /** The mean Bellman target of the sampled transitions. */
    public float targetValue = 0f;

    /** The number of gradient steps performed. */
    public int nUpdates = 0;

    @Override
    public String toString() {
        return "TD3TrainMetrics{criticLoss=" + criticLoss
                + ", actorLoss=" + actorLoss
                + ", qValue=" + qValue
                + ", targetValue=" + targetValue
                + ", nUpdates=" + nUpdates
                + "}";
    }
}
