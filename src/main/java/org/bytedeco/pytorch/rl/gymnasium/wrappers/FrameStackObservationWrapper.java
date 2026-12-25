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
 * Legacy alias for {@link FrameStackObservation}.
 *
 * <p>★ Backward compatibility ★ — upstream Gymnasium names this wrapper
 * {@code FrameStackObservation}.  The historical Java port used the
 * {@code FrameStackObservationWrapper} name; this class is kept as a thin
 * subclass so that existing code keeps compiling while the canonical
 * upstream-named class provides the actual implementation.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class FrameStackObservationWrapper<ObsType, ActType>
        extends FrameStackObservation<ObsType, ActType> {

    /**
     * Create a frame stack observation wrapper with the default padding.
     *
     * @param env the environment to wrap
     * @param stackSize the number of frames to stack
     */
    public FrameStackObservationWrapper(Env<ObsType, ActType> env, int stackSize) {
        super(env, stackSize);
    }

    /**
     * Create a frame stack observation wrapper.
     *
     * @param env the environment to wrap
     * @param stackSize the number of frames to stack
     * @param paddingType {@code "reset"}, {@code "zero"}, or {@code "custom"}
     * @param customPadding the custom padding observation
     */
    public FrameStackObservationWrapper(Env<ObsType, ActType> env, int stackSize,
                                        String paddingType, ObsType customPadding) {
        super(env, stackSize, paddingType, customPadding);
    }
}
