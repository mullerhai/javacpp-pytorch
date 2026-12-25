/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.core.ActionWrapper;
import org.bytedeco.pytorch.rl.gymnasium.core.RewardWrapper;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Collection of common Gymnasium wrappers.
 *
 * This class provides factory methods for creating commonly used wrappers.
 */
public final class Wrappers {

    private Wrappers() {
        // Utility class
    }

    /**
     * Limit the number of steps per episode.
     *
     * <p>
     * Truncates the episode after max_steps have been executed.
     *
     * @param env The environment to wrap
     * @param maxSteps Maximum number of steps per episode
     * @return The wrapped environment
     */
    public static <ObsType, ActType> Wrapper<ObsType, ActType>
    timeLimit(Env<ObsType, ActType> env, int maxSteps) {
        return new TimeLimitWrapper<>(env, maxSteps);
    }

    /**
     * Clip actions to the valid range.
     *
     * <p>
     * For continuous action spaces, clips actions to be within the action space bounds.
     *
     * @param env The environment to wrap
     * @return The wrapped environment
     */
    @SuppressWarnings("unchecked")
    public static <ObsType> Wrapper<ObsType, float[]>
    clipAction(Env<ObsType, float[]> env) {
        return new ClipActionWrapper<>(env);
    }

    /**
     * Flatten observations.
     *
     * <p>
     * Converts nested observations (Dict, Tuple) to flat arrays.
     *
     * @param env The environment to wrap
     * @return The wrapped environment
     */
    @SuppressWarnings("unchecked")
    public static <ActType> Wrapper<float[], ActType>
    flattenObservation(Env<?, ActType> env) {
        return new FlattenObservationWrapper<>(env);
    }

    /**
     * Flatten actions.
     *
     * <p>
     * Converts nested actions to flat arrays.
     *
     * @param env The environment to wrap
     * @return The wrapped environment
     */
    @SuppressWarnings("unchecked")
    public static <ObsType> ActionWrapper<ObsType, float[]>
    flattenAction(Env<ObsType, ?> env) {
        return new FlattenActionWrapper<>(env);
    }

    /**
     * Record episode statistics.
     *
     * <p>
     * Tracks episode rewards and lengths.
     *
     * @param env The environment to wrap
     * @return The wrapped environment
     */
    public static <ObsType, ActType> Wrapper<ObsType, ActType>
    recordEpisodeStatistics(Env<ObsType, ActType> env) {
        return new RecordEpisodeStatisticsWrapper<>(env);
    }

    /**
     * Normalize observations.
     *
     * <p>
     * Maintains running statistics for mean and std.
     *
     * @param env The environment to wrap
     * @return The wrapped environment
     */
    @SuppressWarnings("unchecked")
    public static <ActType> Wrapper<float[], ActType>
    normalizeObservation(Env<float[], ActType> env) {
        return new NormalizeObservationWrapper<>(env);
    }

    /**
     * Normalize rewards.
     *
     * <p>
     * Maintains running statistics for reward normalization.
     *
     * @param env The environment to wrap
     * @param gamma Discount factor for returns
     * @return The wrapped environment
     */
    public static <ObsType, ActType> Wrapper<ObsType, ActType>
    normalizeReward(Env<ObsType, ActType> env, double gamma) {
        return new NormalizeRewardWrapper<>(env, gamma);
    }

    /**
     * Clip rewards to a range.
     *
     * @param env The environment to wrap
     * @param minReward Minimum reward
     * @param maxReward Maximum reward
     * @return The wrapped environment
     */
    public static <ObsType, ActType> RewardWrapper<ObsType, ActType>
    clipReward(Env<ObsType, ActType> env, double minReward, double maxReward) {
        return new ClipRewardWrapper<>(env, minReward, maxReward);
    }

    /**
     * Rescale actions to the valid range.
     *
     * <p>
     * For continuous action spaces, rescales actions from [-1, 1] to the action space bounds.
     *
     * @param env The environment to wrap
     * @return The wrapped environment
     */
    @SuppressWarnings("unchecked")
    public static <ObsType> Wrapper<ObsType, float[]>
    rescaleAction(Env<ObsType, float[]> env) {
        return new RescaleActionWrapper<>(env, -1f, 1f);
    }
}
