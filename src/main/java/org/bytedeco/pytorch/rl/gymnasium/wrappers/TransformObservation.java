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

import java.util.function.Function;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Applies a function to the {@code observation} received from the environment's
 * {@code reset} and {@code step} methods before it is passed back to the user.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class TransformObservation}:</p>
 *
 * <pre>{@code
 * class TransformObservation(
 *     gym.ObservationWrapper[WrapperObsType, ActType, ObsType],
 *     gym.utils.RecordConstructorArgs,
 * ):
 *     def __init__(self, env, func, observation_space):
 *         gym.utils.RecordConstructorArgs.__init__(self, func=func, observation_space=observation_space)
 *         gym.ObservationWrapper.__init__(self, env)
 *         if observation_space is not None:
 *             self.observation_space = observation_space
 *         self.func = func
 *
 *     def observation(self, observation):
 *         return self.func(observation)
 * }</pre>
 *
 * <p>★ Note ★ — upstream's generic signature is
 * {@code ObservationWrapper[WrapperObsType, ActType, ObsType]}: the
 * <i>inner</i> observation type ({@code ObsType}) and the <i>outer</i> one
 * ({@code WrapperObsType}) differ, because the transform may change the
 * observation's structure.  The Java port keeps the same distinction via the
 * {@code ObsType} / {@code WrapperObsType} parameters.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * Env<float[], Integer> shifted = new TransformObservation<>(
 *         env,
 *         obs -> { float[] o = obs.clone(); o[0] += 0.1f; return o; },
 *         env.getObservationSpace());
 * }</pre>
 *
 * @param <ObsType> the observation type produced by the inner environment
 * @param <ActType> the action type
 * @param <WrapperObsType> the observation type exposed by this wrapper
 */
public class TransformObservation<ObsType, ActType, WrapperObsType>
        extends Wrapper<WrapperObsType, ActType> {

    /** The transformation applied to every observation. */
    private final Function<ObsType, WrapperObsType> func;

    /** The inner environment, whose observations are fed to {@link #func}. */
    protected final Env<?, ActType> innerEnv;

    /**
     * Create a transform observation wrapper.
     *
     * @param env the environment to wrap
     * @param func the transformation to apply to every observation
     * @param observationSpace the observation space exposed by this wrapper,
     *                         or {@code null} to keep the inner environment's
     *                         space
     */
    @SuppressWarnings("unchecked")
    public TransformObservation(Env<?, ActType> env,
                                Function<ObsType, WrapperObsType> func,
                                Space<WrapperObsType> observationSpace) {
        super((Env<WrapperObsType, ActType>) env);
        this.func = func;
        this.innerEnv = env;
        if (observationSpace != null) {
            setObservationSpace(observationSpace);
        }
    }

    /**
     * Create a transform observation wrapper that overrides
     * {@link #observation(Object)} directly instead of supplying a function.
     *
     * @param env the environment to wrap
     * @param observationSpace the observation space exposed by this wrapper, or
     *                         {@code null} to keep the inner environment's space
     */
    @SuppressWarnings("unchecked")
    protected TransformObservation(Env<?, ActType> env, Space<WrapperObsType> observationSpace) {
        super((Env<WrapperObsType, ActType>) env);
        this.func = null;
        this.innerEnv = env;
        if (observationSpace != null) {
            setObservationSpace(observationSpace);
        }
    }

    /**
     * Apply the transformation to an observation.
     *
     * @param observation the original observation
     * @return the transformed observation
     */
    public WrapperObsType observation(ObsType observation) {
        if (func == null) {
            throw new UnsupportedOperationException(
                    getClass().getSimpleName() + " must override observation(...) or supply a function");
        }
        return func.apply(observation);
    }

    /**
     * Apply the transformation to an observation.
     *
     * <p>★ Python parity ★ — direct port of the {@code observation} method
     * of {@code TransformObservation}.  Python's leading underscore marks a
     * protected method; this alias keeps the Python visible name
     * available.</p>
     *
     * @param observation the original observation
     * @return the transformed observation
     */
    public WrapperObsType observations(ObsType observation) {
        return observation(observation);
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<WrapperObsType> step(ActType action) {
        StepResult<ObsType> result = (StepResult<ObsType>) innerEnv.step(action);
        return new StepResult<>(observation(result.observation()), result.reward(),
                result.terminated(), result.truncated(), result.info());
    }

    @Override
    @SuppressWarnings("unchecked")
    public ObsResult<WrapperObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = (ObsResult<ObsType>) innerEnv.reset(seed, options);
        return new ObsResult<>(observation(result.observation()), result.info());
    }
}
