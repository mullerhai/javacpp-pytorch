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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.utils.SpaceUtils;

/**
 * Flattens the environment's observation space and each observation from the
 * {@code reset} and {@code step} functions.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class FlattenObservation}:</p>
 *
 * <pre>{@code
 * class FlattenObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env):
 *         gym.utils.RecordConstructorArgs.__init__(self)
 *         TransformObservation.__init__(
 *             self,
 *             env=env,
 *             func=lambda obs: spaces.utils.flatten(env.observation_space, obs),
 *             observation_space=spaces.utils.flatten_space(env.observation_space),
 *         )
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the advertised observation space is
 * {@code spaces.utils.flatten_space(env.observation_space)}, i.e. the
 * <i>flattened</i> space of the inner environment, not the inner environment's
 * space.  Without this the agent would receive a flat array while the space
 * still described a nested structure.</p>
 *
 * @param <ActType> the action type
 */
public class FlattenObservation<ActType> extends TransformObservation<Object, ActType, float[]> {

    /**
     * Create a flatten observation wrapper.
     *
     * @param env the environment to wrap
     */
    @SuppressWarnings("unchecked")
    public FlattenObservation(Env<?, ActType> env) {
        super((Env<Object, ActType>) env,
                obs -> (float[]) SpaceUtils.flatten(env.getObservationSpace(), obs),
                (Space<float[]>) SpaceUtils.flattenSpace(env.getObservationSpace()));
    }
}
