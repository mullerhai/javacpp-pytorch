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
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/common.py}
 * {@code class OrderEnforcing}:</p>
 *
 * <pre>{@code
 * class OrderEnforcing(gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, disable_render_order_enforcing=False):
 *         gym.utils.RecordConstructorArgs.__init__(
 *             self, disable_render_order_enforcing=disable_render_order_enforcing)
 *         gym.Wrapper.__init__(self, env)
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
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class OrderEnforcing<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** Whether {@code reset()} has been called since construction. */
    private boolean hasReset = false;

    /** Whether the render order enforcement is disabled. */
    private final boolean disableRenderOrderEnforcing;

    /**
     * Create an order enforcing wrapper.
     *
     * @param env the environment to wrap
     */
    public OrderEnforcing(Env<ObsType, ActType> env) {
        this(env, false);
    }

    /**
     * Create an order enforcing wrapper.
     *
     * @param env the environment to wrap
     * @param disableRenderOrderEnforcing whether to allow {@code render()}
     *                                   before {@code reset()}
     */
    public OrderEnforcing(Env<ObsType, ActType> env, boolean disableRenderOrderEnforcing) {
        super(env);
        this.disableRenderOrderEnforcing = disableRenderOrderEnforcing;
        recordConstructorArgs("disable_render_order_enforcing", disableRenderOrderEnforcing);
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

    /**
     * Whether the render order enforcement is disabled.
     *
     * @return {@code true} if {@code render()} may be called before
     *         {@code reset()}
     */
    public boolean isDisableRenderOrderEnforcing() {
        return disableRenderOrderEnforcing;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("has_reset".equals(name)) {
            return hasReset;
        }
        return super.localWrapperAttr(name);
    }
}
