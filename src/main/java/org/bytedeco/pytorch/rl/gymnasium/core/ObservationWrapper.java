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
package org.bytedeco.pytorch.rl.gymnasium.core;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Base class for wrappers that transform observations.
 *
 * <p>
 * Observation wrappers modify the observations returned by the environment.
 * They transform observations before they are returned to the agent.
 *
 * <h2>Example Usage</h2>
 *
 * <pre>{@code
 * // Create an observation wrapper that normalizes observations
 * public class NormalizeObservation extends ObservationWrapper {
 *
 *     private final Tensor mean;
 *     private final Tensor std;
 *
 *     public NormalizeObservation(Env<Tensor, ?> env, Tensor mean, Tensor std) {
 *         super(env);
 *         this.mean = mean;
 *         this.std = std;
 *     }
 *
 *     @Override
 *     protected Tensor observation(Tensor obs) {
 *         return obs.sub(mean).div(std.add(1e-8));
 *     }
 * }
 * }</pre>
 *
 * @param <ObsType> The observation type
 * @param <ActType> The action type
 */
public abstract class ObservationWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /**
     * Create a new observation wrapper.
     *
     * @param env The environment to wrap
     */
    public ObservationWrapper(Env<ObsType, ActType> env) {
        super(env);
    }

    /**
     * Transform an observation.
     *
     * <p>
     * This method is called to transform each observation before it is
     * returned to the agent. Override this method to implement custom
     * observation transformations.
     *
     * @param observation The original observation
     * @return The transformed observation
     */
    protected abstract ObsType observation(ObsType observation);

    /**
     * Get the transformed observation space.
     *
     * <p>★ Python parity ★ — upstream's {@code ObservationWrapper} does
     * <b>not</b> override the {@code observation_space} property, so the
     * wrapper inherits the base class behaviour: a wrapper that sets its own
     * space (via {@link #setObservationSpace}) advertises the new space,
     * otherwise the inner environment's space is used.  The previous Java
     * port hard-delegated to the inner environment here, which silently
     * discarded the override and made every observation-transforming wrapper
     * advertise a space it did not honour.</p>
     *
     * @return the transformed observation space
     */
    @Override
    public Space<ObsType> getObservationSpace() {
        return super.getObservationSpace();
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        return result.withObservation(observation(result.observation()));
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        return new ObsResult<>(observation(result.observation()), result.info());
    }
}
