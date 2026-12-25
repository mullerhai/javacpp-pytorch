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
 * class ClipReward(TransformReward):
 *     def __init__(self, env, min_reward=None, max_reward=None):
 *         if min_reward is None and max_reward is None:
 *             raise InvalidBound("Both `min_reward` and `max_reward` cannot be None")
 *         elif max_reward is not None and min_reward is not None:
 *             if np.any(max_reward - min_reward < 0):
 *                 raise InvalidBound("Min reward must be smaller than max reward")
 *         TransformReward.__init__(self, env=env,
 *             func=lambda x: np.clip(x, a_min=min_reward, a_max=max_reward))
 * }</pre>
 *
 * <p>★ Note ★ — upstream allows either bound to be {@code null}, in which case
 * that side of the clip is unbounded.  The Java port expresses the same
 * behaviour by using {@link Double#POSITIVE_INFINITY} /
 * {@link Double#NEGATIVE_INFINITY} as the "unbounded" sentinel.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class ClipRewardWrapper<ObsType, ActType> extends TransformRewardWrapper<ObsType, ActType> {

    /** The minimum reward, or {@link Double#NEGATIVE_INFINITY} for unbounded. */
    private final double minReward;

    /** The maximum reward, or {@link Double#POSITIVE_INFINITY} for unbounded. */
    private final double maxReward;

    /**
     * Create a clip reward wrapper.
     *
     * @param env the environment to wrap
     * @param minReward the lower bound, or {@link Double#NEGATIVE_INFINITY}
     * @param maxReward the higher bound, or {@link Double#POSITIVE_INFINITY}
     * @throws InvalidBound if the bounds are inconsistent
     */
    public ClipRewardWrapper(Env<ObsType, ActType> env, double minReward, double maxReward) {
        super(env, r -> Math.max(minReward, Math.min(maxReward, r)));
        if (minReward > maxReward) {
            throw new InvalidBound("Min reward (" + minReward + ") must be smaller than max reward (" + maxReward + ")");
        }
        this.minReward = minReward;
        this.maxReward = maxReward;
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
}
