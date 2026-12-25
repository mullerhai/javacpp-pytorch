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

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorObservationWrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;
import org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils;

/**
 * Vectorizes a single-agent transform observation wrapper for vector
 * environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/vectorize_observation.py}
 * {@code class VectorizeTransformObservation}:</p>
 *
 * <pre>{@code
 * class VectorizeTransformObservation(VectorObservationWrapper):
 *     class _SingleEnv(Env):
 *         """Fake single-agent environment used for the single-agent wrapper."""
 *         def __init__(self, observation_space: Space) -> None:
 *             self.observation_space = observation_space
 *
 *     def __init__(self, env, wrapper, **kwargs):
 *         # Skips `VectorObservationWrapper.__init__` as it rejects same-step autoreset
 *         VectorWrapper.__init__(self, env)
 *
 *         if "autoreset_mode" not in env.metadata:
 *             warn(f"Vector environment ({env}) is missing `autoreset_mode` metadata key.")
 *             self.autoreset_mode = AutoresetMode.NEXT_STEP
 *         else:
 *             self.autoreset_mode = env.metadata["autoreset_mode"]
 *
 *         self.wrapper = wrapper(self._SingleEnv(self.env.single_observation_space), **kwargs)
 *         self.single_observation_space = self.wrapper.observation_space
 *         self.observation_space = batch_space(self.single_observation_space, self.num_envs)
 *
 *         self.same_out = self.observation_space == self.env.observation_space
 *         self.out = create_empty_array(self.single_observation_space, self.num_envs)
 *
 *     def step(self, actions):
 *         obs, rewards, terminations, truncations, infos = self.env.step(actions)
 *         obs = self.observations(obs)
 *
 *         if self.autoreset_mode == AutoresetMode.SAME_STEP and "final_obs" in infos:
 *             final_obs = infos["final_obs"]
 *             for i, (sub_obs, has_final_obs) in enumerate(zip(final_obs, infos["_final_obs"], strict=True)):
 *                 if has_final_obs:
 *                     final_obs[i] = self.wrapper.observation(sub_obs)
 *
 *         return obs, rewards, terminations, truncations, infos
 *
 *     def observations(self, observations):
 *         if self.same_out:
 *             observations_out = concatenate(
 *                 self.single_observation_space,
 *                 tuple(self.wrapper.func(obs) for obs in iterate(self.observation_space, observations)),
 *                 observations,
 *             )
 *         else:
 *             observations_out = deepcopy(
 *                 concatenate(
 *                     self.single_observation_space,
 *                     tuple(self.wrapper.func(obs) for obs in iterate(self.env.observation_space, observations)),
 *                     self.out,
 *                 )
 *             )
 *         return observations_out
 * }</pre>
 *
 * <p>★ Key behaviour ★ — the single-agent wrapper is instantiated with a
 * <b>fake</b> single environment ({@code _SingleEnv}) that only carries the
 * single observation space.  This lets the very same wrapper class be reused
 * for the single-agent and the vectorized case, exactly as upstream does.</p>
 *
 * @param <ObsType> the observation type of the wrapped environment
 * @param <ActType> the action type
 * @param <WrapperObsType> the observation type exposed by this wrapper
 */
public class VectorizeTransformObservation<ObsType, ActType, WrapperObsType>
        extends VectorObservationWrapper<ObsType, ActType, WrapperObsType> {

    /** The single-agent wrapper this vector wrapper delegates to. */
    private final SingleEnvWrapper wrapper;

    /** The single (per sub-environment) observation space. */
    private Space<?> singleObservationSpace;

    /** The batched observation space. */
    private Space<?> observationSpace;

    /** Whether the transformed observations have the same space as the input. */
    private final boolean sameOut;

    /** The scratch array used to build the transformed observations. */
    private final Object out;

    /** The autoreset mode of the wrapped environment. */
    private AutoresetMode autoresetMode;

    /**
     * Create a vectorized transform observation wrapper.
     *
     * @param env the vector environment to wrap
     * @param wrapperFactory a factory producing the single-agent wrapper from
     *                       the fake single environment and the extra
     *                       arguments
     * @param args the extra arguments forwarded to the single-agent wrapper
     */
    public VectorizeTransformObservation(VectorEnv<ObsType, ActType> env,
                                         SingleEnvWrapperFactory<WrapperObsType> wrapperFactory,
                                         Object... args) {
        super(env);
        // ★ Python parity — upstream deliberately skips
        // VectorObservationWrapper.__init__'s same-step autoreset rejection,
        // because this wrapper handles `info["final_obs"]` itself.
        Object mode = env.getMetadata() == null ? null : env.getMetadata().get("autoreset_mode");
        if (mode == null) {
            autoresetMode = AutoresetMode.NEXT_STEP;
        } else if (mode instanceof AutoresetMode) {
            autoresetMode = (AutoresetMode) mode;
        } else {
            autoresetMode = AutoresetMode.valueOf(String.valueOf(mode));
        }

        this.wrapper = wrapperFactory.create(new SingleEnv(env.getSingleObservationSpace()), args);
        this.singleObservationSpace = wrapper.getObservationSpace();
        this.observationSpace = VectorSpaceUtils.batchSpace(singleObservationSpace, env.getNumEnvs());
        setObservationSpace(this.observationSpace);
        setSingleObservationSpace(this.singleObservationSpace);

        this.sameOut = this.observationSpace.equals(env.getObservationSpace());
        this.out = VectorSpaceUtils.createEmptyArray(singleObservationSpace, env.getNumEnvs());
    }

    @Override
    @SuppressWarnings("unchecked")
    public VectorStepResult<WrapperObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);
        Object obs = observations(result.observations());

        // ★ Python parity — with same-step autoreset the final observations
        // stored in the info dictionary are transformed individually.
        Map<String, Object> infos = result.infos() instanceof Map
                ? (Map<String, Object>) result.infos() : null;
        if (autoresetMode == AutoresetMode.SAME_STEP && infos != null) {
            Object finalObs = infos.get("final_obs");
            Object mask = infos.get("_final_obs");
            if (finalObs instanceof Object[] && mask instanceof boolean[]) {
                Object[] finals = (Object[]) finalObs;
                boolean[] flags = (boolean[]) mask;
                for (int i = 0; i < finals.length && i < flags.length; i++) {
                    if (flags[i]) {
                        finals[i] = wrapper.observation(finals[i]);
                    }
                }
            }
        }
        return new VectorStepResult<>((WrapperObsType[]) obs, result.rewards(),
                result.terminations(), result.truncations(), result.infos());
    }

    @Override
    @SuppressWarnings("unchecked")
    public WrapperObsType[] reset(int seed, Options options) {
        return (WrapperObsType[]) observations(env.reset(seed, options));
    }

    @Override
    public Object observations(Object observations) {
        // ★ Python parity — the observations are iterated per sub-environment,
        // transformed by the single-agent wrapper and concatenated again.
        Iterable<Object> elements = sameOut
                ? VectorSpaceUtils.iterate(observationSpace, observations)
                : VectorSpaceUtils.iterate(env.getObservationSpace(), observations);
        List<Object> transformed = new ArrayList<>();
        for (Object element : elements) {
            transformed.add(wrapper.getFunc().apply(element));
        }
        Object target = sameOut ? observations : out;
        return VectorSpaceUtils.concatenate(singleObservationSpace, transformed, target);
    }

    /**
     * The single-agent wrapper this vector wrapper delegates to.
     *
     * @return the wrapper
     */
    public SingleEnvWrapper getWrapper() {
        return wrapper;
    }

    /**
     * The single (per sub-environment) observation space.
     *
     * @return the single observation space
     */
    public Space<?> getSingleObservationSpace() {
        return singleObservationSpace;
    }

    /**
     * The autoreset mode of the wrapped environment.
     *
     * @return the autoreset mode
     */
    public AutoresetMode getAutoresetMode() {
        return autoresetMode;
    }

    /**
     * Whether the transformed observations keep the original space.
     *
     * @return {@code true} when the space is unchanged
     */
    public boolean isSameOut() {
        return sameOut;
    }

    /**
     * The interface of the single-agent wrapper that this vector wrapper
     * delegates to.
     *
     * <p>★ Python parity ★ — upstream passes the concrete
     * {@code transform_observation.TransformObservation} class.  In Java the
     * class cannot be parameterised directly, so the behaviour is expressed
     * through this interface.</p>
     */
    public interface SingleEnvWrapper {

        /**
         * Transform a single observation.
         *
         * @param observation the observation
         * @return the transformed observation
         */
        Object observation(Object observation);

        /**
         * The transformation function.
         *
         * @return the function
         */
        Function<Object, Object> getFunc();

        /**
         * The observation space exposed by the single-agent wrapper.
         *
         * @return the observation space
         */
        Space<?> getObservationSpace();
    }

    /**
     * The factory producing the single-agent wrapper.
     *
     * @param <T> the observation type exposed by the single-agent wrapper
     */
    @FunctionalInterface
    public interface SingleEnvWrapperFactory<T> {

        /**
         * Create the single-agent wrapper.
         *
         * @param env the fake single environment
         * @param args the extra arguments
         * @return the wrapper
         */
        SingleEnvWrapper create(SingleEnv env, Object... args);
    }

    /**
     * The fake single-agent environment used to instantiate the single-agent
     * wrapper.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code VectorizeTransformObservation._SingleEnv}.</p>
     */
    public static class SingleEnv implements Env<Object, Object> {

        /** The single observation space. */
        private final Space<?> observationSpace;

        /**
         * Create the fake single environment.
         *
         * @param observationSpace the single observation space
         */
        public SingleEnv(Space<?> observationSpace) {
            this.observationSpace = observationSpace;
        }

        @Override
        public Space<Object> getObservationSpace() {
            @SuppressWarnings("unchecked")
            Space<Object> space = (Space<Object>) observationSpace;
            return space;
        }

        @Override
        public Space<Object> getActionSpace() {
            return null;
        }

        @Override
        public org.bytedeco.pytorch.rl.gymnasium.core.StepResult<Object> step(Object action) {
            throw new UnsupportedOperationException("_SingleEnv is a fake environment and cannot be stepped");
        }

        @Override
        public org.bytedeco.pytorch.rl.gymnasium.core.ObsResult<Object> reset(int seed, Options options) {
            throw new UnsupportedOperationException("_SingleEnv is a fake environment and cannot be reset");
        }

        @Override
        public void close() {
            // A fake environment has nothing to close.
        }
    }
}
