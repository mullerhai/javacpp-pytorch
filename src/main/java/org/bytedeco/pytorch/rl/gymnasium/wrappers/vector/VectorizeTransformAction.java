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
import java.util.function.Function;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorActionWrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils;

/**
 * Vectorizes a single-agent transform action wrapper for vector environments.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/vectorize_action.py}
 * {@code class VectorizeTransformAction}:</p>
 *
 * <pre>{@code
 * class VectorizeTransformAction(VectorActionWrapper):
 *     class _SingleEnv(Env):
 *         """Fake single-agent environment used for the single-agent wrapper."""
 *         def __init__(self, action_space: Space) -> None:
 *             self.action_space = action_space
 *
 *     def __init__(self, env, wrapper, **kwargs):
 *         super().__init__(env)
 *         self.wrapper = wrapper(self._SingleEnv(self.env.single_action_space), **kwargs)
 *         self.single_action_space = self.wrapper.action_space
 *         self.action_space = batch_space(self.single_action_space, self.num_envs)
 *         self.out = create_empty_array(self.env.single_action_space, self.num_envs)
 *
 *     def actions(self, actions):
 *         # The transformed actions are written into `self.out` rather than `actions`
 *         # to avoid mutating the caller's actions
 *         actions_out = deepcopy(
 *             concatenate(
 *                 self.env.single_action_space,
 *                 tuple(self.wrapper.func(action) for action in iterate(self.action_space, actions)),
 *                 self.out,
 *             )
 *         )
 *         return actions_out
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type of the wrapped environment
 * @param <WrapperActType> the action type exposed by this wrapper
 */
public class VectorizeTransformAction<ObsType, ActType, WrapperActType>
        extends VectorActionWrapper<ObsType, ActType, WrapperActType> {

    /** The single-agent wrapper this vector wrapper delegates to. */
    private final SingleEnvWrapper wrapper;

    /** The single (per sub-environment) action space. */
    private final Space<?> singleActionSpace;

    /** The batched action space. */
    private final Space<?> actionSpace;

    /** The scratch array used to build the transformed actions. */
    private final Object out;

    /**
     * Create a vectorized transform action wrapper.
     *
     * @param env the vector environment to wrap
     * @param wrapperFactory a factory producing the single-agent wrapper from
     *                       the fake single environment and the extra
     *                       arguments
     * @param args the extra arguments forwarded to the single-agent wrapper
     */
    public VectorizeTransformAction(VectorEnv<ObsType, ActType> env,
                                    SingleEnvWrapperFactory<WrapperActType> wrapperFactory,
                                    Object... args) {
        super(env);
        this.wrapper = wrapperFactory.create(new SingleEnv(env.getSingleActionSpace()), args);
        this.singleActionSpace = wrapper.getActionSpace();
        this.actionSpace = VectorSpaceUtils.batchSpace(singleActionSpace, env.getNumEnvs());
        setActionSpace(this.actionSpace);
        setSingleActionSpace(this.singleActionSpace);
        this.out = VectorSpaceUtils.createEmptyArray(env.getSingleActionSpace(), env.getNumEnvs());
    }

    @Override
    @SuppressWarnings("unchecked")
    public Object actions(Object actions) {
        // ★ Python parity — the transformed actions are written into a fresh
        // array rather than mutating the caller's actions.
        Iterable<Object> elements = VectorSpaceUtils.iterate(actionSpace, actions);
        List<Object> transformed = new ArrayList<>();
        for (Object element : elements) {
            transformed.add(wrapper.getFunc().apply(element));
        }
        return VectorSpaceUtils.concatenate(env.getSingleActionSpace(), transformed, out);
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
     * The single (per sub-environment) action space.
     *
     * @return the single action space
     */
    public Space<?> getSingleActionSpace() {
        return singleActionSpace;
    }

    /**
     * The interface of the single-agent wrapper that this vector wrapper
     * delegates to.
     */
    public interface SingleEnvWrapper {

        /**
         * The transformation function.
         *
         * @return the function
         */
        Function<Object, Object> getFunc();

        /**
         * The action space exposed by the single-agent wrapper.
         *
         * @return the action space
         */
        Space<?> getActionSpace();
    }

    /**
     * The factory producing the single-agent wrapper.
     *
     * @param <T> the action type exposed by the single-agent wrapper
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
     * {@code VectorizeTransformAction._SingleEnv}.</p>
     */
    public static class SingleEnv implements Env<Object, Object> {

        /** The single action space. */
        private final Space<?> actionSpace;

        /**
         * Create the fake single environment.
         *
         * @param actionSpace the single action space
         */
        public SingleEnv(Space<?> actionSpace) {
            this.actionSpace = actionSpace;
        }

        @Override
        public Space<Object> getObservationSpace() {
            return null;
        }

        @Override
        public Space<Object> getActionSpace() {
            @SuppressWarnings("unchecked")
            Space<Object> space = (Space<Object>) actionSpace;
            return space;
        }

        @Override
        public StepResult<Object> step(Object action) {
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
