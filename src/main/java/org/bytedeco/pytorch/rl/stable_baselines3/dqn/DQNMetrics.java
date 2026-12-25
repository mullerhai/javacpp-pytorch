/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.dqn;

/**
 * Metrics recorded during a DQN update.
 *
 * <p>Mirrors the keys Python SB3 logs under {@code train/} for DQN:
 * the loss, the mean Q-value of the taken actions and the mean Bellman
 * target.</p>
 */
public class DQNMetrics {

    /** The Huber loss of the last update. */
    public float loss = 0f;

    /** Mean Q-value of the actions that were taken. */
    public float qValue = 0f;

    /** Mean Bellman target. */
    public float targetValue = 0f;

    /** Number of gradient steps performed in the last update. */
    public int nUpdates = 0;

    @Override
    public String toString() {
        return String.format(
            "DQNMetrics{loss=%.6f, qValue=%.5f, targetValue=%.5f, nUpdates=%d}",
            loss, qValue, targetValue, nUpdates);
    }
}
