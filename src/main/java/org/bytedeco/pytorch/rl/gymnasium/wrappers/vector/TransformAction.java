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
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorActionWrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.utils.VectorSpaceUtils;

/**
 * Transforms the actions of a vectorized environment via a function provided to
 * the wrapper.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/vectorize_action.py}
 * {@code class TransformAction}:</p>
 *
 * <pre>{@code
 * class TransformAction(VectorActionWrapper):
 *     single_action_space: Space
 *     action_space: Space
 *     func: Callable[[WrapperActType], ActType]
 *
 *     def __init__(self, env, func, action_space=None, single_action_space=None):
 *         super().__init__(env)
 *
 *         if action_space is None:
 *             if single_action_space is not None:
 *                 self.single_action_space = single_action_space
 *                 self.action_space = batch_space(single_action_space, self.num_envs)
 *         else:
 *             self.action_space = action_space
 *             if single_action_space is not None:
 *                 self.single_action_space = single_action_space
 *
 *         self.func = func
 *
 *     def actions(self, actions):
 *         """Applies the :attr:`func` to the actions."""
 *         return self.func(actions)
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type of the wrapped environment
 * @param <WrapperActType> the action type exposed by this wrapper
 */
public class TransformAction<ObsType, ActType, WrapperActType>
        extends VectorActionWrapper<ObsType, ActType, WrapperActType> {

    /** The transformation applied to the whole batch of actions. */
    private final Function<Object, Object> func;

    /** The single (per sub-environment) action space. */
    private Space<?> singleActionSpace;

    /** The batched action space. */
    private Space<?> actionSpace;

    /**
     * Create a vector transform action wrapper.
     *
     * @param env the vector environment to wrap
     * @param func the transformation applied to the batched actions
     * @param actionSpace the batched action space, or {@code null} to derive
     *                    it from {@code singleActionSpace}
     * @param singleActionSpace the single action space, or {@code null} to
     *                          keep the inner environment's space
     */
    public TransformAction(VectorEnv<ObsType, ActType> env,
                            Function<Object, Object> func,
                            Space<?> actionSpace,
                            Space<?> singleActionSpace) {
        super(env);
        if (func == null) {
            throw new IllegalArgumentException("func cannot be null");
        }
        this.func = func;

        if (actionSpace == null) {
            if (singleActionSpace != null) {
                this.singleActionSpace = singleActionSpace;
                this.actionSpace = VectorSpaceUtils.batchSpace(singleActionSpace, env.getNumEnvs());
            } else {
                this.singleActionSpace = env.getSingleActionSpace();
                this.actionSpace = env.getActionSpace();
            }
        } else {
            this.actionSpace = actionSpace;
            this.singleActionSpace = singleActionSpace != null
                    ? singleActionSpace : env.getSingleActionSpace();
        }
        setActionSpace(this.actionSpace);
        setSingleActionSpace(this.singleActionSpace);
    }

    /**
     * Create a vector transform action wrapper that keeps the inner
     * environment's spaces.
     *
     * @param env the vector environment to wrap
     * @param func the transformation applied to the batched actions
     */
    public TransformAction(VectorEnv<ObsType, ActType> env, Function<Object, Object> func) {
        this(env, func, null, null);
    }

    @Override
    public Object actions(Object actions) {
        return func.apply(actions);
    }

    /**
     * The transformation applied to the batched actions.
     *
     * @return the function
     */
    public Function<Object, Object> getFunc() {
        return func;
    }

    /**
     * The single (per sub-environment) action space.
     *
     * @return the single action space
     */
    public Space<?> getSingleActionSpace() {
        return singleActionSpace;
    }
}
