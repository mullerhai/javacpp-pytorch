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
import org.bytedeco.pytorch.rl.gymnasium.core.RewardWrapper;

/**
 * Applies a function to the {@code reward} received from the environment's
 * {@code step} method.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_reward.py}
 * {@code class TransformReward}:</p>
 *
 * <pre>{@code
 * class TransformReward(gym.RewardWrapper[ObsType, ActType]):
 *     def __init__(self, env, func):
 *         gym.RewardWrapper.__init__(self, env)
 *         self.func = func
 *
 *     def reward(self, reward):
 *         return self.func(reward)
 * }</pre>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * env = new TransformRewardWrapper<>(env, r -> 2.0 * r + 1.0);
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class TransformRewardWrapper<ObsType, ActType> extends TransformReward<ObsType, ActType> {

    /**
     * Create a transform reward wrapper.
     *
     * @param env the environment to wrap
     * @param func the transformation to apply to every reward
    */
    public TransformRewardWrapper(Env<ObsType, ActType> env, java.util.function.DoubleUnaryOperator func) {
        super(env, func);
    }

    @Override
    public double reward(double reward) {
        return super.reward(reward);
    }
}
