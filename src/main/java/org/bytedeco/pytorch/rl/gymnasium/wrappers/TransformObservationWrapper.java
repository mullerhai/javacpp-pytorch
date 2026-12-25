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
 * class TransformObservation(gym.ObservationWrapper[WrapperObsType, ActType, ObsType]):
 *     def __init__(self, env, func, observation_space):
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
 * Env<float[], Integer> shifted = new TransformObservationWrapper<>(
 *         env,
 *         obs -> { float[] o = obs.clone(); o[0] += 0.1f; return o; },
 *         env.getObservationSpace());
 * }</pre>
 *
 * @param <ObsType> the observation type produced by the inner environment
 * @param <ActType> the action type
 * @param <WrapperObsType> the observation type exposed by this wrapper
 */
public class TransformObservationWrapper<ObsType, ActType, WrapperObsType>
    extends TransformObservation<ObsType, ActType, WrapperObsType> {

    /**
     * Create a transform observation wrapper.
     *
     * @param env the environment to wrap
     * @param func the transformation to apply to every observation
     * @param observationSpace the observation space exposed by this wrapper,
     *                         or {@code null} to keep the inner environment's
     *                         space
     */
    public TransformObservationWrapper(Env<?, ActType> env,
                                       Function<ObsType, WrapperObsType> func,
                                       Space<WrapperObsType> observationSpace) {
        super(env, func, observationSpace);
    }

    @Override
    public WrapperObsType observation(ObsType observation) {
        return super.observation(observation);
    }
}
