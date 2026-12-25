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

import java.util.Map;

import org.bytedeco.pytorch.data.numpy.NPRandomGen;
import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.utils.RecordConstructorArgs;

/**
 * Wraps a vectorized environment to allow a modular transformation.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/vector_env.py}
 * {@code class VectorWrapper}:</p>
 *
 * <pre>{@code
 * class VectorWrapper(
 *     VectorEnv[WrapperObsType, WrapperActType, ArrayType],
 *     Generic[WrapperObsType, WrapperActType, ObsType, ActType, ArrayType],
 * ):
 *     env: VectorEnv[ObsType, ActType, ArrayType]
 *
 *     def __init__(self, env: VectorEnv[ObsType, ActType, ArrayType]) -> None:
 *         self.env = env
 *         if not isinstance(env, VectorEnv):
 *             raise TypeError(...)
 *         self._observation_space = None
 *         self._action_space = None
 *         self._single_observation_space = None
 *         self._single_action_space = None
 *         self._metadata = None
 *
 *     def reset(self, *, seed=None, options=None):
 *         return cast(..., self.env.reset(seed=seed, options=options))
 *
 *     def step(self, actions):
 *         return cast(..., self.env.step(cast("ActType", actions)))
 *
 *     def render(self):
 *         return self.env.render()
 *
 *     def close(self, **kwargs):
 *         return self.env.close(**kwargs)
 *
 *     def close_extras(self, **kwargs):
 *         return self.env.close_extras(**kwargs)
 *
 *     @property
 *     def unwrapped(self): return self.env.unwrapped
 *
 *     @property
 *     def observation_space(self):
 *         if self._observation_space is None: return self.env.observation_space
 *         return self._observation_space
 *     # ... the same pattern for action_space, single_observation_space,
 *     #     single_action_space and metadata
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the wrapper has its <b>own</b> space overrides
 * ({@code _observation_space}, {@code _action_space},
 * {@code _single_observation_space}, {@code _single_action_space},
 * {@code _metadata}), each of which falls back to the inner environment's
 * value when it has not been set.  This is what allows a vector wrapper to
 * change the advertised spaces without touching the wrapped environment.</p>
 *
 * <p>★ Note ★ — the reward / termination / truncation arrays share their type
 * between the wrapper and the wrapped environment; in Java this is expressed
 * by the {@code VectorStepResult} record, which is common to both.</p>
 *
 * @param <ObsType> the observation type of the wrapped environment
 * @param <ActType> the action type of the wrapped environment
 * @param <WrapperObsType> the observation type exposed by this wrapper
 * @param <WrapperActType> the action type exposed by this wrapper
 */
public class VectorWrapper<ObsType, ActType, WrapperObsType, WrapperActType>
        extends RecordConstructorArgs implements VectorEnv<WrapperObsType, WrapperActType> {

    /** The wrapped vector environment. */
    protected final VectorEnv<ObsType, ActType> env;

    /** The overridden batched observation space, or {@code null}. */
    private Space<?> observationSpaceOverride;

    /** The overridden batched action space, or {@code null}. */
    private Space<?> actionSpaceOverride;

    /** The overridden single observation space, or {@code null}. */
    private Space<?> singleObservationSpaceOverride;

    /** The overridden single action space, or {@code null}. */
    private Space<?> singleActionSpaceOverride;

    /** The overridden metadata, or {@code null}. */
    private Map<String, Object> metadataOverride;

    /** Whether the vector environment has been closed. */
    private boolean closed;

    /**
     * Create a vector wrapper.
     *
     * @param env the vector environment to wrap
     * @throws IllegalArgumentException if {@code env} is not a
     *                                  {@link VectorEnv}
     */
    public VectorWrapper(VectorEnv<ObsType, ActType> env) {
        if (env == null) {
            throw new IllegalArgumentException(
                    "Expected env to be a `gymnasium.vector.VectorEnv` but got null");
        }
        this.env = env;
    }

    @Override
    @SuppressWarnings("unchecked")
    public WrapperObsType[] reset(int seed, Options options) {
        // ★ The wrapper exposes the *wrapper's* observation type; the
        //   concrete subclass is responsible for transforming the values
        //   (see VectorObservationWrapper).  The base class only re-exposes
        //   the inner environment's observations.
        return (WrapperObsType[]) env.reset(seed, options);
    }

    @Override
    @SuppressWarnings("unchecked")
    public VectorStepResult<WrapperObsType> step(WrapperActType[] actions) {
        VectorStepResult<ObsType> result = env.step((ActType[]) actions);
        return new VectorStepResult<>(
                (WrapperObsType[]) result.observations(),
                result.rewards(),
                result.terminations(),
                result.truncations(),
                result.infos());
    }

    @Override
    public Object[] render() {
        return env.render();
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closeExtras();
        closed = true;
    }

    @Override
    public void closeExtras() {
        env.closeExtras();
    }

    @Override
    public VectorEnv<WrapperObsType, WrapperActType> unwrapped() {
        @SuppressWarnings("unchecked")
        VectorEnv<WrapperObsType, WrapperActType> inner =
                (VectorEnv<WrapperObsType, WrapperActType>) (VectorEnv<?, ?>) env.unwrapped();
        return inner;
    }

    @Override
    public int getNumEnvs() {
        return env.getNumEnvs();
    }

    @Override
    public Space<?> getObservationSpace() {
        return observationSpaceOverride != null ? observationSpaceOverride : env.getObservationSpace();
    }

    /**
     * Override the batched observation space.
     *
     * @param space the new space, or {@code null} to fall back to the inner
     *              environment's space
     */
    public void setObservationSpace(Space<?> space) {
        this.observationSpaceOverride = space;
    }

    @Override
    public Space<?> getActionSpace() {
        return actionSpaceOverride != null ? actionSpaceOverride : env.getActionSpace();
    }

    /**
     * Override the batched action space.
     *
     * @param space the new space, or {@code null} to fall back to the inner
     *              environment's space
     */
    public void setActionSpace(Space<?> space) {
        this.actionSpaceOverride = space;
    }

    @Override
    public Space<?> getSingleObservationSpace() {
        return singleObservationSpaceOverride != null
                ? singleObservationSpaceOverride : env.getSingleObservationSpace();
    }

    /**
     * Override the single (per sub-environment) observation space.
     *
     * @param space the new space, or {@code null} to fall back to the inner
     *              environment's space
     */
    public void setSingleObservationSpace(Space<?> space) {
        this.singleObservationSpaceOverride = space;
    }

    @Override
    public Space<?> getSingleActionSpace() {
        return singleActionSpaceOverride != null ? singleActionSpaceOverride : env.getSingleActionSpace();
    }

    /**
     * Override the single (per sub-environment) action space.
     *
     * @param space the new space, or {@code null} to fall back to the inner
     *              environment's space
     */
    public void setSingleActionSpace(Space<?> space) {
        this.singleActionSpaceOverride = space;
    }

    @Override
    public Map<String, Object> getMetadata() {
        return metadataOverride != null ? metadataOverride : env.getMetadata();
    }

    /**
     * Override the metadata.
     *
     * @param metadata the new metadata, or {@code null} to fall back to the
     *                 inner environment's metadata
     */
    public void setMetadata(Map<String, Object> metadata) {
        this.metadataOverride = metadata;
    }

    @Override
    public NPRandomGen.Generator getNpRandom() {
        return env.getNpRandom();
    }

    @Override
    public long getNpRandomSeed() {
        return env.getNpRandomSeed();
    }

    @Override
    public void setNpRandom(NPRandomGen.Generator generator) {
        env.setNpRandom(generator);
    }

    @Override
    public EnvSpec<?, ?> getSpec() {
        return env.getSpec();
    }

    @Override
    public String getRenderMode() {
        return env.getRenderMode();
    }

    @Override
    public int[] getRenderFrameSize() {
        return env.getRenderFrameSize();
    }

    @Override
    public boolean isClosed() {
        return closed;
    }

    @Override
    public void setClosed(boolean closed) {
        this.closed = closed;
    }

    @Override
    public String toString() {
        return "<" + this.getClass().getSimpleName() + ", " + env + ">";
    }
}
