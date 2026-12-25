/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.type_aliases;

/**
 * The return value of a rollout collection.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/type_aliases.py:69-72}
 * （{@code class RolloutReturn(NamedTuple)}）。</b></p>
 *
 * <pre>{@code
 * class RolloutReturn(NamedTuple):
 *     episode_timesteps: int
 *     n_episodes: int
 *     continue_training: bool
 * }</pre>
 *
 * <p>Used by {@code OnPolicyAlgorithm.collect_rollouts} to report back how the
 * collection went: how many timesteps / episodes were collected and whether
 * training should continue.</p>
 */
public class RolloutReturn {

    /** The number of timesteps collected during the rollout。 */
    public final int episodeTimesteps;

    /** The number of episodes completed during the rollout。 */
    public final int nEpisodes;

    /** Whether training should continue after this rollout。 */
    public final boolean continueTraining;

    public RolloutReturn(int episodeTimesteps, int nEpisodes, boolean continueTraining) {
        this.episodeTimesteps = episodeTimesteps;
        this.nEpisodes = nEpisodes;
        this.continueTraining = continueTraining;
    }

    public int getEpisodeTimesteps() { return episodeTimesteps; }
    public int getNEpisodes() { return nEpisodes; }
    public boolean isContinueTraining() { return continueTraining; }

    @Override
    public String toString() {
        return "RolloutReturn(episodeTimesteps=" + episodeTimesteps
                + ", nEpisodes=" + nEpisodes
                + ", continueTraining=" + continueTraining + ")";
    }
}
