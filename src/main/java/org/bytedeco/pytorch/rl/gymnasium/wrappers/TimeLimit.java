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

/**
 * Limits the number of steps for an environment through truncating the
 * environment if a maximum number of timesteps is exceeded.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/common.py}
 * {@code class TimeLimit}:</p>
 *
 * <pre>{@code
 * class TimeLimit(gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env: gym.Env, max_episode_steps: int):
 *         if not isinstance(max_episode_steps, int):
 *             raise TypeError(...)
 *         if max_episode_steps <= 0:
 *             raise ValueError(...)
 *         gym.utils.RecordConstructorArgs.__init__(self, max_episode_steps=max_episode_steps)
 *         gym.Wrapper.__init__(self, env)
 *         self._max_episode_steps = max_episode_steps
 *         self._elapsed_steps = None
 *
 *     def step(self, action):
 *         observation, reward, terminated, truncated, info = self.env.step(action)
 *         self._elapsed_steps += 1
 *         if self._elapsed_steps >= self._max_episode_steps:
 *             truncated = True
 *         return observation, reward, terminated, truncated, info
 *
 *     def reset(self, *, seed=None, options=None):
 *         self._elapsed_steps = 0
 *         return super().reset(seed=seed, options=options)
 * }</pre>
 *
 * <p>★ Note ★ — if a truncation is not defined inside the environment itself,
 * this is the only place that the truncation signal is issued.  Critically,
 * this is <b>different</b> from the {@code terminated} signal that originates
 * from the underlying environment as part of the MDP.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class TimeLimit<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The maximum number of steps per episode. */
    private final int maxEpisodeSteps;

    /** The number of steps elapsed in the current episode. */
    private int elapsedSteps;

    /** Callback invoked when the episode is truncated. */
    private Runnable truncateCallback;

    /**
     * Create a time limit wrapper.
     *
     * @param env the environment to wrap
     * @param maxEpisodeSteps the environment step after which the episode is
     *                        truncated ({@code elapsed >= max_episode_steps})
     * @throws IllegalArgumentException if {@code maxEpisodeSteps} is not positive
     */
    public TimeLimit(Env<ObsType, ActType> env, int maxEpisodeSteps) {
        super(env);
        if (maxEpisodeSteps <= 0) {
            throw new IllegalArgumentException(
                    "Expect the `max_episode_steps` to be positive, actually: " + maxEpisodeSteps);
        }
        this.maxEpisodeSteps = maxEpisodeSteps;
        this.elapsedSteps = 0;
        recordConstructorArgs("max_episode_steps", maxEpisodeSteps);
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        elapsedSteps = 0;
        return env.reset(seed, options);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        elapsedSteps++;

        // ★ Python parity — upstream sets `truncated = True` unconditionally
        //   once the limit is reached (it does not clear `terminated`), which
        //   is why a step can be both terminated and truncated.
        if (elapsedSteps >= maxEpisodeSteps) {
            if (truncateCallback != null) {
                truncateCallback.run();
            }
            return result.withTruncated(true);
        }
        return result;
    }

    /**
     * Get the maximum steps per episode.
     *
     * @return the maximum number of steps
     */
    public int getMaxEpisodeSteps() {
        return maxEpisodeSteps;
    }

    /**
     * Get the current step count.
     *
     * <p>★ The return type is {@code long} to match
     * {@link org.bytedeco.pytorch.rl.gymnasium.core.Env#getElapsedSteps()},
     * which every other {@code Env} implementation uses.</p>
     *
     * @return the elapsed steps in the current episode
     */
    @Override
    public long getElapsedSteps() {
        return elapsedSteps;
    }

    /**
     * Set a callback to be invoked when the episode is truncated.
     *
     * @param callback the callback
     */
    public void setTruncateCallback(Runnable callback) {
        this.truncateCallback = callback;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("max_episode_steps".equals(name)) {
            return maxEpisodeSteps;
        }
        if ("elapsed_steps".equals(name)) {
            return elapsedSteps;
        }
        return super.localWrapperAttr(name);
    }
}
