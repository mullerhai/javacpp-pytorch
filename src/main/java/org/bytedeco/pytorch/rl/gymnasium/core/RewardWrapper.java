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
package org.bytedeco.pytorch.rl.gymnasium.core;

/**
 * Base class for wrappers that transform rewards.
 *
 * <p>
 * Reward wrappers modify the rewards returned by the environment.
 * They can be used for reward shaping, normalization, clipping, etc.
 *
 * <h2>Example Usage</h2>
 *
 * <pre>{@code
 * // Create a reward wrapper that clips rewards
 * public class ClipRewardWrapper extends RewardWrapper<float[], Integer> {
 *
 *     private final double minReward;
 *     private final double maxReward;
 *
 *     public ClipRewardWrapper(Env<float[], Integer> env, double minReward, double maxReward) {
 *         super(env);
 *         this.minReward = minReward;
 *         this.maxReward = maxReward;
 *     }
 *
 *     @Override
 *     protected double reward(double reward) {
 *         return Math.max(minReward, Math.min(maxReward, reward));
 *     }
 * }
 * }</pre>
 *
 * @param <ObsType> The observation type
 * @param <ActType> The action type
 */
public abstract class RewardWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /**
     * Create a new reward wrapper.
     *
     * @param env The environment to wrap
     */
    public RewardWrapper(Env<ObsType, ActType> env) {
        super(env);
    }

    /**
     * Transform a reward.
     *
     * <p>
     * This method is called to transform each reward before it is
     * returned to the agent. Override this method to implement custom
     * reward transformations.
     *
     * @param reward The original reward from the environment
     * @return The transformed reward
     */
    protected abstract double reward(double reward);

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        return result.withReward(reward(result.reward()));
    }
}
