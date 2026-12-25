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

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Limit the number of steps per episode.
 *
 * <p>
 * This wrapper truncates the episode after max_steps have been executed.
 * When the step count reaches max_steps, the episode is truncated regardless
 * of the environment's internal termination conditions.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<Tensor, Integer> env = new CartPoleEnv(null);
 * env = new TimeLimitWrapper<>(env, 100);  // Limit to 100 steps
 *
 * ObsResult<Tensor> result = env.reset(42, null);
 * for (int step = 0; step < 200; step++) {
 *     StepResult<Tensor> sr = env.step(action);
 *     if (sr.truncated()) {
 *         // Episode was truncated due to step limit
 *         env.reset(-1, null);
 *     }
 * }
 * }</pre>
 *
 * @param <ObsType> Observation type
 * @param <ActType> Action type
 */
public class TimeLimitWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** Maximum steps per episode */
    private final int maxSteps;

    /** Current step count in episode */
    private int currentSteps;

    /** Callback when episode is truncated */
    private Runnable truncateCallback;

    /**
     * Create a TimeLimitWrapper.
     *
     * @param env The environment to wrap
     * @param maxSteps Maximum number of steps per episode
     */
    public TimeLimitWrapper(Env<ObsType, ActType> env, int maxSteps) {
        super(env);
        if (maxSteps <= 0) {
            throw new IllegalArgumentException("maxSteps must be positive, got " + maxSteps);
        }
        this.maxSteps = maxSteps;
        this.currentSteps = 0;
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        currentSteps = 0;
        return env.reset(seed, options);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        currentSteps++;

        // ★ Python parity: `gymnasium.wrappers.TimeLimit.step()` sets
        //   `truncated = not terminated` when the elapsed time exceeds the
        //   limit.  The previous Java code only added an info entry and left
        //   the `truncated` flag untouched — so `truncated` was NEVER true,
        //   which made the 5-tuple diverge from Python on every timeout.
        if (currentSteps >= maxSteps && !result.terminated()) {
            if (truncateCallback != null) {
                truncateCallback.run();
            }
            // Return result with the truncated flag set and info about truncation
            return result.withTruncated(true)
                        .withAddedInfo(Map.of("TimeLimit.truncated", true));
        }

        return result;
    }

    /**
     * Get the maximum steps per episode.
     *
     * @return Maximum steps
     */
    public int getMaxSteps() {
        return maxSteps;
    }

    /**
     * Get the current step count.
     *
     * @return Current steps in episode
     */
    public int getCurrentSteps() {
        return currentSteps;
    }

    /**
     * Set a callback to be called when the episode is truncated.
     *
     * @param callback The callback
     */
    public void setTruncateCallback(Runnable callback) {
        this.truncateCallback = callback;
    }
}
