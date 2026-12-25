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
 * Legacy alias for {@link MaxAndSkipObservation}.
 *
 * <p>★ Backward compatibility ★ — upstream Gymnasium names this wrapper
 * {@code MaxAndSkipObservation}.  The historical Java port used the
 * {@code MaxAndSkipObservationWrapper} name; this class is kept as a thin
 * subclass so that existing code keeps compiling while the canonical
 * upstream-named class provides the actual implementation.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class MaxAndSkipObservationWrapper<ObsType, ActType>
        extends MaxAndSkipObservation<ObsType, ActType> {

    /**
     * Create a max-and-skip observation wrapper.
     *
     * @param env the environment to wrap
     * @param skip the number of frames to skip (must be at least 2)
     */
    public MaxAndSkipObservationWrapper(Env<ObsType, ActType> env, int skip) {
        super(env, skip);
    }

    /**
     * Create a max-and-skip observation wrapper with the default skip of 4.
     *
     * @param env the environment to wrap
     */
    public MaxAndSkipObservationWrapper(Env<ObsType, ActType> env) {
        super(env);
    }
}
