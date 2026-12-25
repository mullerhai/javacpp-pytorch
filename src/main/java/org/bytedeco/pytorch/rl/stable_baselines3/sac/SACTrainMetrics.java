/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.sac;

/**
 * Metrics recorded during a SAC update.
 *
 * <p>Mirrors the keys that Python SB3 logs under {@code train/}:</p>
 * <ul>
 *   <li>{@code train/critic_loss}</li>
 *   <li>{@code train/actor_loss}</li>
 *   <li>{@code train/alpha}</li>
 *   <li>{@code train/ent_coef_loss}</li>
 *   <li>{@code train/entropy}</li>
 * </ul>
 */
public class SACTrainMetrics {

    /** The sum of the two critic MSE losses. */
    public float criticLoss = 0f;

    /** The actor loss {@code (alpha * log_prob - min_q_pi).mean()}. */
    public float actorLoss = 0f;

    /** The entropy coefficient loss (automatic tuning). */
    public float alphaLoss = 0f;

    /** The current entropy coefficient {@code alpha}. */
    public float alpha = 0f;

    /** The policy entropy {@code -mean(log_prob)}. */
    public float entropy = 0f;

    /** The number of gradient steps performed. */
    public int nUpdates = 0;

    @Override
    public String toString() {
        return "SACTrainMetrics{criticLoss=" + criticLoss
                + ", actorLoss=" + actorLoss
                + ", alphaLoss=" + alphaLoss
                + ", alpha=" + alpha
                + ", entropy=" + entropy
                + ", nUpdates=" + nUpdates
                + "}";
    }
}
