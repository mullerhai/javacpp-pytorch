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
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Applies a function to the {@code action} before passing the modified value
 * to the environment's {@code step} method.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_action.py}
 * {@code class TransformAction}:</p>
 *
 * <pre>{@code
 * class TransformAction(gym.ActionWrapper[ObsType, WrapperActType, ActType]):
 *     def __init__(self, env, func, action_space):
 *         gym.Wrapper.__init__(self, env)
 *         if action_space is not None:
 *             self.action_space = action_space
 *         self.func = func
 *
 *     def action(self, action):
 *         return self.func(action)
 * }</pre>
 *
 * <p>★ Note ★ — upstream's generic signature is
 * {@code ActionWrapper[ObsType, WrapperActType, ActType]}: the <i>outer</i>
 * action type (what the agent supplies) and the <i>inner</i> one (what the
 * environment receives) differ, because the transform may change the action's
 * structure.  The Java port keeps the same distinction via the
 * {@code WrapperActType} parameter.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type expected by the inner environment
 * @param <WrapperActType> the action type accepted by this wrapper
 */
public class TransformActionWrapper<ObsType, ActType, WrapperActType>
        extends TransformAction<ObsType, ActType, WrapperActType> {

    /**
     * Create a transform action wrapper.
     *
     * @param env the environment to wrap
     * @param func the transformation to apply to every action
     * @param actionSpace the action space exposed by this wrapper, or
     *                    {@code null} to keep the inner environment's space
     */
    public TransformActionWrapper(Env<ObsType, ?> env,
                                  Function<WrapperActType, ActType> func,
                                  Space<WrapperActType> actionSpace) {
        super(env, func, actionSpace);
    }

    /**
     * Create a transform action wrapper that overrides {@link #action}
     * directly instead of supplying a function.
     *
     * @param env the environment to wrap
     * @param actionSpace the action space exposed by this wrapper, or
     *                    {@code null} to keep the inner environment's space
     */
    protected TransformActionWrapper(Env<ObsType, ?> env, Space<WrapperActType> actionSpace) {
        super(env, actionSpace);
    }

    @Override
    public ActType action(WrapperActType action) {
        return super.action(action);
    }
}
