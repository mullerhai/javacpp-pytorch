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
package org.bytedeco.pytorch.rl.gymnasium.wrappers.vector;

import java.util.function.Function;

import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorRewardWrapper;

/**
 * Vectorizes a single-agent transform reward wrapper for vector environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/vectorize_reward.py}
 * {@code class VectorizeTransformReward}:</p>
 *
 * <pre>{@code
 * class VectorizeTransformReward(VectorRewardWrapper):
 *     wrapper: transform_reward.TransformReward
 *
 *     def __init__(self, env, wrapper, **kwargs):
 *         super().__init__(env)
 *         self.wrapper = wrapper(Env(), **kwargs)
 *
 *     def rewards(self, rewards):
 *         # Writes into a new array to avoid mutating the vector environment's rewards
 *         rewards_out = np.empty_like(rewards)
 *         for i, r in enumerate(rewards):
 *             rewards_out[i] = self.wrapper.func(r)
 *         return rewards_out
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the transformed rewards are written into a
 * <b>new</b> array so that the vector environment's own reward array is never
 * mutated in place.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class VectorizeTransformReward<ObsType, ActType>
        extends VectorRewardWrapper<ObsType, ActType> {

    /** The single-agent reward transformation. */
    private final Function<Double, Double> func;

    /**
     * Create a vectorized transform reward wrapper.
     *
     * @param env the vector environment to wrap
     * @param func the reward transformation applied to each reward
     */
    public VectorizeTransformReward(VectorEnv<ObsType, ActType> env, Function<Double, Double> func) {
        super(env);
        if (func == null) {
            throw new IllegalArgumentException("func cannot be null");
        }
        this.func = func;
    }

    @Override
    public double[] rewards(double[] rewards) {
        // ★ Python parity — a new array is produced so that the vector
        // environment's reward array is not mutated.
        double[] out = new double[rewards.length];
        for (int i = 0; i < rewards.length; i++) {
            out[i] = func.apply(rewards[i]);
        }
        return out;
    }

    /**
     * The reward transformation.
     *
     * @return the function
     */
    public Function<Double, Double> getFunc() {
        return func;
    }
}
