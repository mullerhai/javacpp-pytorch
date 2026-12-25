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
 * Adds a delay to the returned observation from the environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_observation.py}
 * {@code class DelayObservation}:</p>
 *
 * <pre>{@code
 * class DelayObservation(gym.ObservationWrapper[ObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, delay):
 *         if not np.issubdtype(type(delay), np.integer):
 *             raise TypeError(...)
 *         if not 0 <= delay:
 *             raise ValueError(...)
 *         gym.utils.RecordConstructorArgs.__init__(self, delay=delay)
 *         gym.ObservationWrapper.__init__(self, env)
 *         self.delay: Final[int] = int(delay)
 *         self.observation_queue: Final[deque] = deque()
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
 * <p>★ Note ★ — before reaching the {@code delay} number of timesteps, the
 * returned observation is an array of zeros with the same shape as the
 * observation space.  This does <b>not</b> support random delay values.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class DelayObservation<ObsType, ActType> extends Wrapper<ObsType, ActType> {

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
    public DelayObservation(Env<ObsType, ActType> env, int delay) {
        super(env);
        if (delay < 0) {
            throw new IllegalArgumentException(
                    "The delay needs to be greater than zero, actual value: " + delay);
        }
        this.delay = delay;
        this.observationQueue = new ArrayDeque<>(delay + 1);
        recordConstructorArgs("delay", delay);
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
     * Python's {@code observation(observation)} — push an observation into the
     * delay queue and return the (possibly delayed) observation.
     *
     * <pre>{@code
     * def observation(self, observation):
     *     self.observation_queue.append(observation)
     *     if len(self.observation_queue) > self.delay:
     *         return self.observation_queue.popleft()
     *     else:
     *         return create_zero_array(self.observation_space)
     * }</pre>
     *
     * @param observation the incoming observation
     * @return the delayed observation, or a zero observation while the queue
     *         has not yet reached the configured delay
     */
    public ObsType observation(ObsType observation) {
        observationQueue.addLast(observation);
        if (observationQueue.size() > delay) {
            return observationQueue.removeFirst();
        }
        return zeroObservation();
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

    @Override
    protected Object localWrapperAttr(String name) {
        if ("delay".equals(name)) {
            return delay;
        }
        return super.localWrapperAttr(name);
    }
}
