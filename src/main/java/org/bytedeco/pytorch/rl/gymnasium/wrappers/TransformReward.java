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

import java.util.function.DoubleUnaryOperator;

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
 * class TransformReward(gym.RewardWrapper[ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, func):
 *         gym.utils.RecordConstructorArgs.__init__(self, func=func)
 *         gym.RewardWrapper.__init__(self, env)
 *         self.func = func
 *
 *     def reward(self, reward):
 *         return self.func(reward)
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class TransformReward<ObsType, ActType> extends RewardWrapper<ObsType, ActType> {

    /** The transformation applied to every reward, or {@code null} if the subclass overrides {@link #reward(double)}. */
    private final DoubleUnaryOperator func;

    /**
     * Create a transform reward wrapper.
     *
     * @param env the environment to wrap
     * @param func the transformation to apply to every reward
     */
    public TransformReward(Env<ObsType, ActType> env, DoubleUnaryOperator func) {
        super(env);
        this.func = func;
    }

    /**
     * Create a transform reward wrapper that overrides {@link #reward(double)}
     * directly instead of supplying a function.
     *
     * @param env the environment to wrap
     */
    protected TransformReward(Env<ObsType, ActType> env) {
        super(env);
        this.func = null;
    }

    /**
     * Transform a reward before it is returned to the agent.
     *
     * @param reward the original reward
     * @return the transformed reward
     */
    @Override
    public double reward(double reward) {
        if (func == null) {
            throw new UnsupportedOperationException(
                    getClass().getSimpleName() + " must override reward(...) or supply a function");
        }
        return func.applyAsDouble(reward);
    }

    /**
     * Transform a reward before it is returned to the agent.
     *
     * <p>★ Python parity ★ — direct port of the {@code reward} method of
     * {@code TransformReward}.  Python's leading underscore marks a
     * protected method; this alias keeps the Python visible name
     * available.</p>
     *
     * @param reward the original reward
     * @return the transformed reward
     */
    public double rewards(double reward) {
        return reward(reward);
    }
}
