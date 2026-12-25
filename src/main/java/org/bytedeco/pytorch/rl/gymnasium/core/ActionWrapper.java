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
 * Base class for wrappers that transform actions before they are sent to the environment.
 *
 * <p>
 * Action wrappers modify actions from the agent before they are passed
 * to the underlying environment. This allows for actions to be preprocessed,
 * clipped, rescaled, or otherwise transformed.
 *
 * <h2>Example Usage</h2>
 *
 * <pre>{@code
 * // Create an action wrapper that clips actions to the valid range
 * public class ClipActionWrapper extends ActionWrapper<Float[], Integer> {
 *
 *     private final float[] low;
 *     private final float[] high;
 *
 *     public ClipActionWrapper(Env<Tensor, float[]> env, float[] low, float[] high) {
 *         super(env);
 *         this.low = low;
 *         this.high = high;
 *     }
 *
 *     @Override
 *     protected float[] action(float[] action) {
 *         for (int i = 0; i < action.length; i++) {
 *             action[i] = Math.max(low[i], Math.min(high[i], action[i]));
 *         }
 *         return action;
 *     }
 * }
 * }</pre>
 *
 * @param <ObsType> The observation type
 * @param <ActType> The action type
 */
public abstract class ActionWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /**
     * Create a new action wrapper.
     *
     * @param env The environment to wrap
     */
    public ActionWrapper(Env<ObsType, ActType> env) {
        super(env);
    }

    /**
     * Transform an action before it is sent to the environment.
     *
     * <p>
     * This method is called to transform each action before it is
     * passed to the underlying environment. Override this method to
     * implement custom action transformations.
     *
     * @param action The original action from the agent
     * @return The transformed action to send to the environment
     */
    protected abstract ActType action(ActType action);

    /**
     * Get the transformed action space.
     *
     * <p>★ Python parity ★ — upstream's {@code ActionWrapper} does <b>not</b>
     * override the {@code action_space} property, so the wrapper inherits the
     * base class behaviour: a wrapper that sets its own space (via
     * {@link #setActionSpace}) advertises the new space, otherwise the inner
     * environment's space is used.  The previous Java port hard-delegated to
     * the inner environment here, which silently discarded the override.</p>
     *
     * @return the transformed action space
     */
    @Override
    public Space<ActType> getActionSpace() {
        return super.getActionSpace();
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        return env.step(action(action));
    }
}
