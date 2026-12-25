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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.error.ResetNeeded;

/**
 * Produces an error if {@code step} or {@code render} is called before
 * {@code reset}.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/wrappers/common.py} {@code class OrderEnforcing}:</p>
 *
 * <pre>{@code
 * class OrderEnforcing(gym.Wrapper):
 *     def __init__(self, env, disable_render_order_enforcing=False):
 *         self._has_reset: bool = False
 *         self._disable_render_order_enforcing: bool = disable_render_order_enforcing
 *
 *     def step(self, action):
 *         if not self._has_reset:
 *             raise ResetNeeded("Cannot call env.step() before calling env.reset()")
 *         return super().step(action)
 *
 *     def reset(self, *, seed=None, options=None):
 *         self._has_reset = True
 *         return super().reset(seed=seed, options=options)
 *
 *     def render(self):
 *         if not self._disable_render_order_enforcing and not self._has_reset:
 *             raise ResetNeeded(
 *                 "Cannot call `env.render()` before calling `env.reset()`, if this is an intended action, "
 *                 "set `disable_render_order_enforcing=True` on the OrderEnforcer wrapper."
 *             )
 *         return super().render()
 *
 *     @property
 *     def has_reset(self):
 *         return self._has_reset
 * }</pre>
 *
 * <p>★ Why this matters ★ — {@code gym.make()} installs this wrapper below
 * the {@code TimeLimit} wrapper.  Without it, a Java program that forgot to
 * call {@code reset()} would read uninitialised state and produce a
 * meaningless trajectory instead of failing loudly.</p>
 *
 * @param <ObsType> Observation type
 * @param <ActType> Action type
 */
public class OrderEnforcingWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** Whether {@code reset()} has been called since construction. */
    private boolean hasReset = false;

    /** Whether the render order enforcement is disabled. */
    private final boolean disableRenderOrderEnforcing;

    /**
     * Create an OrderEnforcing wrapper.
     *
     * @param env the environment to wrap
     */
    public OrderEnforcingWrapper(Env<ObsType, ActType> env) {
        this(env, false);
    }

    /**
     * Create an OrderEnforcing wrapper.
     *
     * @param env the environment to wrap
     * @param disableRenderOrderEnforcing whether to allow {@code render()}
     *                                   before {@code reset()}
     */
    public OrderEnforcingWrapper(Env<ObsType, ActType> env, boolean disableRenderOrderEnforcing) {
        super(env);
        this.disableRenderOrderEnforcing = disableRenderOrderEnforcing;
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        if (!hasReset) {
            throw new ResetNeeded("Cannot call env.step() before calling env.reset()");
        }
        return env.step(action);
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        hasReset = true;
        return env.reset(seed, options);
    }

    @Override
    public Object render() {
        if (!disableRenderOrderEnforcing && !hasReset) {
            throw new ResetNeeded(
                "Cannot call `env.render()` before calling `env.reset()`, if this is an intended action, "
                + "set `disable_render_order_enforcing=True` on the OrderEnforcer wrapper.");
        }
        return env.render();
    }

    /**
     * Whether the environment has been reset before.
     *
     * <p>★ Python parity ★ — the {@code has_reset} property.</p>
     *
     * @return {@code true} if {@code reset()} has been called
     */
    public boolean hasReset() {
        return hasReset;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("has_reset".equals(name)) {
            return hasReset;
        }
        return super.localWrapperAttr(name);
    }
}
