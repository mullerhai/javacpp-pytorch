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

/**
 * Legacy alias for {@link NormalizeReward}.
 *
 * <p>★ Backward compatibility ★ — upstream Gymnasium names this wrapper
 * {@code NormalizeReward}.  The historical Java port used the
 * {@code NormalizeRewardWrapper} name; this class is kept as a thin subclass
 * so that existing code keeps compiling while the canonical upstream-named
 * class provides the actual implementation.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class NormalizeRewardWrapper<ObsType, ActType> extends NormalizeReward<ObsType, ActType> {

    /**
     * Create a normalize reward wrapper.
     *
     * @param env the environment to wrap
     * @param gamma the discount factor, in {@code [0, 1]}
     * @param epsilon the stability parameter (must be finite and positive)
     */
    public NormalizeRewardWrapper(Env<ObsType, ActType> env, double gamma, double epsilon) {
        super(env, gamma, epsilon);
    }

    /**
     * Create a normalize reward wrapper with the default epsilon.
     *
     * @param env the environment to wrap
     * @param gamma the discount factor
     */
    public NormalizeRewardWrapper(Env<ObsType, ActType> env, double gamma) {
        super(env, gamma, epsilon());
    }

    /**
     * Create a normalize reward wrapper with the upstream defaults.
     *
     * @param env the environment to wrap
     */
    public NormalizeRewardWrapper(Env<ObsType, ActType> env) {
        super(env);
    }

    /**
     * The default stability parameter used by upstream Gymnasium.
     *
     * @return the default epsilon
     */
    private static double epsilon() {
        return 1e-8;
    }
}
