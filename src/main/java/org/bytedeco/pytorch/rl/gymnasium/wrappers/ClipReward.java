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
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound;

/**
 * Clips the rewards of an environment between an upper and a lower bound.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_reward.py}
 * {@code class ClipReward}:</p>
 *
 * <pre>{@code
 * class ClipReward(TransformReward[ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, min_reward=None, max_reward=None):
 *         if min_reward is None and max_reward is None:
 *             raise InvalidBound("Both `min_reward` and `max_reward` cannot be None")
 *         elif max_reward is not None and min_reward is not None:
 *             if np.any(max_reward - min_reward < 0):
 *                 raise InvalidBound(
 *                     f"Min reward ({min_reward}) must be smaller than max reward ({max_reward})")
 *
 *         gym.utils.RecordConstructorArgs.__init__(self, min_reward=min_reward, max_reward=max_reward)
 *         TransformReward.__init__(self, env=env,
 *             func=lambda x: np.clip(x, a_min=min_reward, a_max=max_reward))
 * }</pre>
 *
 * <p>★ Note ★ — upstream allows either bound to be {@code null}, in which case
 * that side of the clip is unbounded.  The Java port expresses the same
 * behaviour by using {@link Double#NEGATIVE_INFINITY} /
 * {@link Double#POSITIVE_INFINITY} as the "unbounded" sentinel, and by
 * providing two-argument constructors for the fully-specified case.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class ClipReward<ObsType, ActType> extends TransformReward<ObsType, ActType> {

    /** The minimum reward, or {@link Double#NEGATIVE_INFINITY} for unbounded. */
    private final double minReward;

    /** The maximum reward, or {@link Double#POSITIVE_INFINITY} for unbounded. */
    private final double maxReward;

    /**
     * Create a clip reward wrapper with both bounds.
     *
     * @param env the environment to wrap
     * @param minReward the lower bound
     * @param maxReward the higher bound
     * @throws InvalidBound if the bounds are inconsistent
     */
    public ClipReward(Env<ObsType, ActType> env, double minReward, double maxReward) {
        super(env, r -> Math.max(minReward, Math.min(maxReward, r)));
        if (maxReward - minReward < 0) {
            throw new InvalidBound("Min reward (" + minReward + ") must be smaller than max reward (" + maxReward + ")");
        }
        this.minReward = minReward;
        this.maxReward = maxReward;
        recordConstructorArgs("min_reward", minReward, "max_reward", maxReward);
    }

    /**
     * Create a clip reward wrapper with only a lower bound.
     *
     * @param env the environment to wrap
     * @param minReward the lower bound
     */
    public ClipReward(Env<ObsType, ActType> env, double minReward) {
        super(env, r -> Math.max(minReward, r));
        this.minReward = minReward;
        this.maxReward = Double.POSITIVE_INFINITY;
        recordConstructorArgs("min_reward", minReward, "max_reward", null);
    }

    /**
     * Create a clip reward wrapper with only an upper bound.
     *
     * @param env the environment to wrap
     * @param maxReward the higher bound
     */
    public ClipRewardUpper<ObsType, ActType> withUpperBound(Env<ObsType, ActType> env, double maxReward) {
        return new ClipRewardUpper<>(env, maxReward);
    }

    /**
     * Get the minimum reward.
     *
     * @return the lower bound
     */
    public double getMinReward() {
        return minReward;
    }

    /**
     * Get the maximum reward.
     *
     * @return the higher bound
     */
    public double getMaxReward() {
        return maxReward;
    }

    /**
     * A clip reward wrapper bounded from above only.
     *
     * <p>★ Python parity ★ — upstream expresses this as
     * {@code ClipReward(env, max_reward=0.5)}, i.e. with
     * {@code min_reward = None}.  Java's overload resolution cannot express
     * "one named argument out of two", so this dedicated subclass carries
     * the upper-bound-only case.</p>
     *
     * @param <ObsType> the observation type
     * @param <ActType> the action type
     */
    public static class ClipRewardUpper<ObsType, ActType> extends TransformReward<ObsType, ActType> {

        /** The maximum reward. */
        private final double maxReward;

        /**
         * Create a clip reward wrapper with only an upper bound.
         *
         * @param env the environment to wrap
         * @param maxReward the higher bound
         */
        public ClipRewardUpper(Env<ObsType, ActType> env, double maxReward) {
            super(env, r -> Math.min(maxReward, r));
            this.maxReward = maxReward;
            recordConstructorArgs("min_reward", null, "max_reward", maxReward);
        }

        /**
         * Get the maximum reward.
         *
         * @return the higher bound
         */
        public double getMaxReward() {
            return maxReward;
        }
    }
}
