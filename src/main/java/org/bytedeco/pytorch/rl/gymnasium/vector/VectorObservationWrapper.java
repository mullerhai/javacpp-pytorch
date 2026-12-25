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
package org.bytedeco.pytorch.rl.gymnasium.vector;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;

/**
 * Wraps a vectorized environment to allow a modular transformation of the
 * observations.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/vector_env.py}
 * {@code class VectorObservationWrapper}:</p>
 *
 * <pre>{@code
 * class VectorObservationWrapper(
 *     VectorWrapper[WrapperObsType, ActType, ObsType, ActType, ArrayType]
 * ):
 *     def __init__(self, env):
 *         super().__init__(env)
 *         if "autoreset_mode" not in env.metadata:
 *             warn("Vector environment is missing `autoreset_mode` metadata key.")
 *         else:
 *             if env.metadata["autoreset_mode"] not in (
 *                 AutoresetMode.NEXT_STEP, AutoresetMode.DISABLED):
 *                 raise ValueError(...)
 *
 *     def reset(self, *, seed=None, options=None):
 *         observations, infos = self.env.reset(seed=seed, options=options)
 *         return self.observations(observations), infos
 *
 *     def step(self, actions):
 *         observations, rewards, terminations, truncations, infos = self.env.step(actions)
 *         return (self.observations(observations), rewards, terminations, truncations, infos)
 *
 *     def observations(self, observations):
 *         raise NotImplementedError
 * }</pre>
 *
 * <p>★ Note ★ — upstream's {@code reset} returns the five-tuple
 * {@code (observations, infos)} for a vector environment, whereas the
 * project's Java {@link VectorEnv} returns only the observations.  The
 * Java port therefore keeps the Java signature and preserves the upstream
 * <i>transformation</i> semantics.</p>
 *
 * <p>★ Note ★ — same-step autoreset is not supported, because
 * {@code info["final_obs"]} is not transformed.</p>
 *
 * @param <ObsType> the observation type of the wrapped environment
 * @param <ActType> the action type
 * @param <WrapperObsType> the observation type exposed by this wrapper
 */
public class VectorObservationWrapper<ObsType, ActType, WrapperObsType>
        extends VectorWrapper<ObsType, ActType, WrapperObsType, ActType> {

    /**
     * Create a vector observation wrapper.
     *
     * @param env the vector environment to wrap
     * @throws IllegalArgumentException if the environment's autoreset mode is
     *                                  {@code SAME_STEP}
     */
    public VectorObservationWrapper(VectorEnv<ObsType, ActType> env) {
        super(env);
        Object mode = env.getMetadata() == null ? null : env.getMetadata().get("autoreset_mode");
        if (mode == null) {
            // ★ Python parity — upstream only emits a warning here; the Java
            //   port cannot warn without a logging dependency, so the
            //   condition is documented instead.
        } else if (!AutoresetMode.NEXT_STEP.getValue().equals(mode)
                && !AutoresetMode.DISABLED.getValue().equals(mode)) {
            throw new IllegalArgumentException(
                    "Expected autoreset_mode to be NEXT_STEP or DISABLED, got " + mode);
        }
    }

    @Override
    @SuppressWarnings("unchecked")
    public WrapperObsType[] reset(int seed, Options options) {
        return (WrapperObsType[]) observations(env.reset(seed, options));
    }

    @Override
    @SuppressWarnings("unchecked")
    public VectorStepResult<WrapperObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);
        return new VectorStepResult<>(
                (WrapperObsType[]) observations(result.observations()),
                result.rewards(),
                result.terminations(),
                result.truncations(),
                result.infos());
    }

    /**
     * Define the vector observation transformation.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code VectorObservationWrapper.observations}.</p>
     *
     * @param observations the batched observations from the environment
     * @return the transformed observations
     */
    public Object observations(Object observations) {
        throw new UnsupportedOperationException(
                getClass().getSimpleName() + " must override observations(...)");
    }
}
