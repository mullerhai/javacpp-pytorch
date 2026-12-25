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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.utils.SpaceUtils;

/**
 * Flattens the environment's observation space and each observation returned
 * by {@code reset} and {@code step}.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class FlattenObservation}:</p>
 *
 * <pre>{@code
 * class FlattenObservation(TransformObservation):
 *     def __init__(self, env):
 *         flat_space = flatten_space(env.observation_space)
 *         TransformObservation.__init__(self, env=env, func=flatten, observation_space=flat_space)
 * }</pre>
 *
 * <p>★ Note ★ — upstream calls the module-level {@code flatten} function with
 * the <i>original</i> observation space, so the wrapper's advertised space is
 * the flattened one while the flattening itself uses the original space's
 * layout.  The Java port does exactly the same by capturing the original
 * space.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<Object, Integer> env = new DictObsEnv();
 * Env<float[], Integer> flat = new FlattenObservationWrapper<>(env);
 * }</pre>
 *
 * @param <ActType> the action type
 */
public class FlattenObservationWrapper<ActType>
        extends TransformObservationWrapper<Object, ActType, float[]> {

    /** The original (unflattened) observation space. */
    private final Space<?> originalSpace;

    /**
     * Create a flatten observation wrapper.
     *
     * @param env the environment to wrap
     */
    @SuppressWarnings("unchecked")
    public FlattenObservationWrapper(Env<?, ActType> env) {
        super((Env<Object, ActType>) env, o -> null, (Space<float[]>) null);
        Space<?> original = env.getObservationSpace();
        Space<?> flatSpace = SpaceUtils.flattenSpace(original);
        if (!(flatSpace instanceof Box)) {
            throw new IllegalArgumentException(
                    "FlattenObservation requires a numpy-flattenable observation space, got " + original);
        }
        setObservationSpace((Space<float[]>) flatSpace);
        this.originalSpace = original;
    }

    @Override
    public float[] observation(Object observation) {
        if (observation == null) {
            return null;
        }
        Object flat = SpaceUtils.flatten(originalSpace, observation);
        if (flat instanceof float[]) {
            return (float[]) flat;
        }
        throw new IllegalArgumentException("Unexpected flattened observation type: " + flat.getClass().getName());
    }
}
