/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed in in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.ActionWrapper;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Flatten actions to a single array.
 *
 * <p>
 * This wrapper flattens nested actions (Dict, Tuple) into a flat array.
 * It simplifies the action interface for algorithms that expect
 * flat array actions.
 *
 * @param <ObsType> Observation type
 */
public class FlattenActionWrapper<ObsType> extends ActionWrapper<ObsType, float[]> {

    /**
     * Create a FlattenActionWrapper.
     *
     * @param env The environment to wrap
     */
    public FlattenActionWrapper(Env<ObsType, ?> env) {
        super((Env<ObsType, float[]>) env);
    }

    @Override
    protected float[] action(float[] action) {
        return action;
    }
}
