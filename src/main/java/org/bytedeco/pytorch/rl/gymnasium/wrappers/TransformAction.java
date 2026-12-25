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
 * class TransformAction(
 *     gym.ActionWrapper[ObsType, WrapperActType, ActType], gym.utils.RecordConstructorArgs
 * ):
 *     def __init__(self, env, func, action_space):
 *         gym.utils.RecordConstructorArgs.__init__(self, func=func, action_space=action_space)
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
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * Env<float[], float[]> scaled = new TransformAction<>(
 *         env, a -> new float[]{a[0] * 2f}, env.getActionSpace());
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type expected by the inner environment
 * @param <WrapperActType> the action type accepted by this wrapper
 */
public class TransformAction<ObsType, ActType, WrapperActType>
        extends Wrapper<ObsType, WrapperActType> {

    /** The transformation applied to every action, or {@code null} if the subclass overrides {@link #action}. */
    private final Function<WrapperActType, ActType> func;

    /** The inner environment, whose actions are fed to {@link #func}. */
    protected final Env<ObsType, ?> innerEnv;

    /**
     * Create a transform action wrapper.
     *
     * @param env the environment to wrap
     * @param func the transformation to apply to every action
     * @param actionSpace the action space exposed by this wrapper, or
     *                    {@code null} to keep the inner environment's space
     */
    @SuppressWarnings("unchecked")
    public TransformAction(Env<ObsType, ?> env,
                           Function<WrapperActType, ActType> func,
                           Space<WrapperActType> actionSpace) {
        super((Env<ObsType, WrapperActType>) env);
        this.func = func;
        this.innerEnv = env;
        if (actionSpace != null) {
            setActionSpace(actionSpace);
        }
    }

    /**
     * Create a transform action wrapper that overrides {@link #action}
     * directly instead of supplying a function.
     *
     * @param env the environment to wrap
     * @param actionSpace the action space exposed by this wrapper, or
     *                    {@code null} to keep the inner environment's space
     */
    @SuppressWarnings("unchecked")
    protected TransformAction(Env<ObsType, ?> env, Space<WrapperActType> actionSpace) {
        super((Env<ObsType, WrapperActType>) env);
        this.func = null;
        this.innerEnv = env;
        if (actionSpace != null) {
            setActionSpace(actionSpace);
        }
    }

    /**
     * Transform an action before it is sent to the environment.
     *
     * @param action the original action
     * @return the transformed action
     */
    public ActType action(WrapperActType action) {
        if (func == null) {
            throw new UnsupportedOperationException(
                    getClass().getSimpleName() + " must override action(...) or supply a function");
        }
        return func.apply(action);
    }

    /**
     * Transform an action before it is sent to the environment.
     *
     * <p>★ Python parity ★ — direct port of the {@code action} method of
     * {@code TransformAction}.  Python's leading underscore marks a
     * protected method; this alias keeps the Python visible name
     * available.</p>
     *
     * @param action the original action
     * @return the transformed action
     */
    public ActType actions(WrapperActType action) {
        return action(action);
    }

    @Override
    @SuppressWarnings({"unchecked", "rawtypes"})
    public StepResult<ObsType> step(WrapperActType action) {
        return ((Env) innerEnv).step(action(action));
    }
}
