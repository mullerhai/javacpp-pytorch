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

/**
 * A passive wrapper that surrounds the {@code step}, {@code reset} and
 * {@code render} functions to check they follow Gymnasium's API.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/common.py}
 * {@code class PassiveEnvChecker}:</p>
 *
 * <pre>{@code
 * class PassiveEnvChecker(
 *     gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs
 * ):
 *     def __init__(self, env: gym.Env[ObsType, ActType]):
 *         gym.utils.RecordConstructorArgs.__init__(self)
 *         gym.Wrapper.__init__(self, env)
 *
 *         if not isinstance(env, gym.Env):
 *             ...
 *         if not hasattr(env, "action_space"):
 *             raise AttributeError(...)
 *         check_action_space(env.action_space)
 *         if not hasattr(env, "observation_space"):
 *             raise AttributeError(...)
 *         check_observation_space(env.observation_space)
 *
 *         self.checked_reset: bool = False
 *         self.checked_step: bool = False
 *         self.checked_render: bool = False
 *         self.close_called: bool = False
 *         self.checked_data_reuse: bool = False
 *         self._previous_data: tuple[ObsType, dict[str, Any]] | None = None
 *
 *     def step(self, action):
 *         if self.checked_step is False:
 *             self.checked_step = True
 *             result = env_step_passive_checker(self.env, action)
 *             obs, reward, terminated, truncated, info = result
 *             env_data_reuse_passive_checker(self._previous_data, (obs, info), "reset", "step")
 *             self._previous_data = (obs, info)
 *             return result
 *         else:
 *             result = self.env.step(action)
 *             if self.checked_data_reuse is False:
 *                 obs, reward, terminated, truncated, info = result
 *                 env_data_reuse_passive_checker(self._previous_data, (obs, info), "step", "step")
 *                 self._previous_data = None
 *                 self.checked_data_reuse = True
 *             return result
 *
 *     def reset(self, *, seed=None, options=None):
 *         if self.checked_reset is False:
 *             self.checked_reset = True
 *             self._previous_data = env_reset_passive_checker(self.env, seed=seed, options=options)
 *             return self._previous_data
 *         else:
 *             return self.env.reset(seed=seed, options=options)
 *
 *     def render(self):
 *         if self.checked_render is False:
 *             self.checked_render = True
 *             return env_render_passive_checker(self.env)
 *         else:
 *             return self.env.render()
 *
 *     @property
 *     def spec(self) -> EnvSpec | None:
 *         ...
 *
 *     def close(self):
 *         ...
 * }</pre>
 *
 * <p>This wrapper is automatically applied during {@code gym.make()} and can
 * be disabled with {@code disable_env_checker = true}.  There is no vector
 * version of this wrapper.</p>
 *
 * <p>★ Example ★</p>
 *
 * <pre>{@code
 * Env<String, Integer> env = new PassiveEnvChecker<>(rawEnv);
 * env.reset(42, null);
 * StepResult<String> result = env.step(0);
 * }</pre>
 *
 * @param <ObsType> Observation type
 * @param <ActType> Action type
 * @see PassiveEnvCheckerWrapper
 */
public class PassiveEnvChecker<ObsType, ActType>
        extends PassiveEnvCheckerWrapper<ObsType, ActType> {

    /**
     * Create a PassiveEnvChecker wrapper.
     *
     * <p>The observation and action spaces are validated at construction
     * time, exactly like upstream.</p>
     *
     * @param env the environment to wrap
     */
    public PassiveEnvChecker(Env<ObsType, ActType> env) {
        super(env);
    }
}
