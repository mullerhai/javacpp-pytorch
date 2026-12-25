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

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils;

/**
 * Transforms the observations of a vectorized environment via a function
 * provided to the wrapper.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/vectorize_observation.py}
 * {@code class TransformObservation}:</p>
 *
 * <pre>{@code
 * class TransformObservation(VectorObservationWrapper):
 *     single_observation_space: Space
 *     observation_space: Space
 *     func: Callable[[ObsType], WrapperObsType]
 *
 *     def __init__(self, env, func, observation_space=None, single_observation_space=None):
 *         super().__init__(env)
 *
 *         if observation_space is None:
 *             if single_observation_space is not None:
 *                 self.single_observation_space = single_observation_space
 *                 self.observation_space = batch_space(single_observation_space, self.num_envs)
 *         else:
 *             self.observation_space = observation_space
 *             if single_observation_space is not None:
 *                 self.single_observation_space = single_observation_space
 *
 *         self.func = func
 *
 *     def observations(self, observations):
 *         """Apply function to the vector observation."""
 *         return self.func(observations)
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the function is applied to the <b>whole batch</b>
 * at once, which is what makes this wrapper different from
 * {@code VectorizeTransformObservation} (which applies the function
 * per sub-environment).</p>
 *
 * @param <ObsType> the observation type of the wrapped environment
 * @param <ActType> the action type
 * @param <WrapperObsType> the observation type exposed by this wrapper
 */
public class TransformObservation<ObsType, ActType, WrapperObsType>
        extends VectorObservationWrapper<ObsType, ActType, WrapperObsType> {

    /** The transformation applied to the whole batch of observations. */
    private final Function<Object, Object> func;

    /** The single (per sub-environment) observation space. */
    private Space<?> singleObservationSpace;

    /** The batched observation space. */
    private Space<?> observationSpace;

    /**
     * Create a vector transform observation wrapper.
     *
     * @param env the vector environment to wrap
     * @param func the transformation applied to the batched observations
     * @param observationSpace the batched observation space, or {@code null}
     *                         to derive it from {@code singleObservationSpace}
     * @param singleObservationSpace the single observation space, or
     *                               {@code null} to keep the inner
     *                               environment's space
     */
    public TransformObservation(VectorEnv<ObsType, ActType> env,
                                Function<Object, Object> func,
                                Space<?> observationSpace,
                                Space<?> singleObservationSpace) {
        super(env);
        if (func == null) {
            throw new IllegalArgumentException("func cannot be null");
        }
        this.func = func;

        if (observationSpace == null) {
            if (singleObservationSpace != null) {
                this.singleObservationSpace = singleObservationSpace;
                this.observationSpace = VectorSpaceUtils.batchSpace(singleObservationSpace, env.getNumEnvs());
            } else {
                this.singleObservationSpace = env.getSingleObservationSpace();
                this.observationSpace = env.getObservationSpace();
            }
        } else {
            this.observationSpace = observationSpace;
            this.singleObservationSpace = singleObservationSpace != null
                    ? singleObservationSpace : env.getSingleObservationSpace();
        }
        setObservationSpace(this.observationSpace);
        setSingleObservationSpace(this.singleObservationSpace);
    }

    /**
     * Create a vector transform observation wrapper that keeps the inner
     * environment's spaces.
     *
     * @param env the vector environment to wrap
     * @param func the transformation applied to the batched observations
     */
    public TransformObservation(VectorEnv<ObsType, ActType> env, Function<Object, Object> func) {
        this(env, func, null, null);
    }

    @Override
    public Object observations(Object observations) {
        return func.apply(observations);
    }

    /**
     * The transformation applied to the batched observations.
     *
     * @return the function
     */
    public Function<Object, Object> getFunc() {
        return func;
    }

    /**
     * The single (per sub-environment) observation space.
     *
     * @return the single observation space
     */
    public Space<?> getSingleObservationSpace() {
        return singleObservationSpace;
    }
}
