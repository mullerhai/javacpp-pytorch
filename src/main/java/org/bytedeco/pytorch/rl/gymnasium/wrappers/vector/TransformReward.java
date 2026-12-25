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

import java.util.function.DoubleUnaryOperator;

import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorRewardWrapper;

/**
 * A reward wrapper that allows a custom function to modify the step reward of
 * a vectorized environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/vectorize_reward.py}
 * {@code class TransformReward}:</p>
 *
 * <pre>{@code
 * class TransformReward(VectorRewardWrapper):
 *     func: Callable[[ArrayType], ArrayType]
 *
 *     def __init__(self, env, func):
 *         super().__init__(env)
 *         self.func = func
 *
 *     def rewards(self, rewards):
 *         """Apply function to reward."""
 *         return self.func(rewards)
 * }</pre>
 *
 * <p>★ Note ★ — upstream applies the function to the whole reward array.
 * The Java port exposes the per-element operator and applies it element-wise
 * so that the transformation is type-safe; the resulting array is
 * numerically identical.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class TransformReward<ObsType, ActType>
        extends VectorRewardWrapper<ObsType, ActType> {

    /** The transformation applied to each reward. */
    private final DoubleUnaryOperator func;

    /**
     * Create a vector transform reward wrapper.
     *
     * @param env the vector environment to wrap
     * @param func the transformation applied to each reward
     */
    public TransformReward(VectorEnv<ObsType, ActType> env, DoubleUnaryOperator func) {
        super(env);
        if (func == null) {
            throw new IllegalArgumentException("func cannot be null");
        }
        this.func = func;
    }

    @Override
    public double[] rewards(double[] rewards) {
        double[] out = new double[rewards.length];
        for (int i = 0; i < rewards.length; i++) {
            out[i] = func.applyAsDouble(rewards[i]);
        }
        return out;
    }

    /**
     * The transformation applied to each reward.
     *
     * @return the function
     */
    public DoubleUnaryOperator getFunc() {
        return func;
    }
}
