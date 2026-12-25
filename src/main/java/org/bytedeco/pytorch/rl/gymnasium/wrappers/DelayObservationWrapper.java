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

import java.util.ArrayDeque;
import java.util.Deque;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Adds a delay to the observation returned by the environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_observation.py}
 * {@code class DelayObservation}:</p>
 *
 * <pre>{@code
 * class DelayObservation(gym.ObservationWrapper):
 *     def __init__(self, env, delay):
 *         if not 0 <= delay:
 *             raise ValueError(...)
 *         self.delay = int(delay)
 *         self.observation_queue = deque()
 *
 *     def reset(self, *, seed=None, options=None):
 *         self.observation_queue.clear()
 *         return super().reset(seed=seed, options=options)
 *
 *     def observation(self, observation):
 *         self.observation_queue.append(observation)
 *         if len(self.observation_queue) > self.delay:
 *             return self.observation_queue.popleft()
 *         else:
 *             return create_zero_array(self.observation_space)
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class DelayObservationWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The number of timesteps to delay observations by. */
    private final int delay;

    /** The rolling queue of pending observations. */
    private final Deque<ObsType> observationQueue;

    /**
     * Create a delay observation wrapper.
     *
     * @param env the environment to wrap
     * @param delay the number of timesteps to delay observations by
     * @throws IllegalArgumentException if {@code delay} is negative
     */
    public DelayObservationWrapper(Env<ObsType, ActType> env, int delay) {
        super(env);
        if (delay < 0) {
            throw new IllegalArgumentException(
                    "The delay needs to be greater than zero, actual value: " + delay);
        }
        this.delay = delay;
        this.observationQueue = new ArrayDeque<>(delay + 1);
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        observationQueue.clear();
        return env.reset(seed, options);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        observationQueue.addLast(result.observation());
        if (observationQueue.size() > delay) {
            return result.withObservation(observationQueue.removeFirst());
        }
        return result.withObservation(zeroObservation());
    }

    /**
     * Get the configured delay.
     *
     * @return the number of delayed timesteps
     */
    public int getDelay() {
        return delay;
    }

    /**
     * Build a zero-like observation that is valid for the observation space.
     *
     * @return the zero observation
     */
    @SuppressWarnings("unchecked")
    private ObsType zeroObservation() {
        Object zero = org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.WrapperUtils
                .createZeroArray(env.getObservationSpace());
        return (ObsType) zero;
    }
}
