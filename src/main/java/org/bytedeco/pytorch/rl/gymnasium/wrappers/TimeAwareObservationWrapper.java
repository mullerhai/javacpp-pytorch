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

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Augments the observation with the number of time steps taken within an
 * episode.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_observation.py}
 * {@code class TimeAwareObservation}:</p>
 *
 * <pre>{@code
 * class TimeAwareObservation(gym.ObservationWrapper):
 *     def __init__(self, env, flatten=True, normalize_time=False, *, dict_time_key="time"):
 *         ...
 *         self.timesteps = 0
 *         if self.normalize_time:
 *             self._time_preprocess_func = lambda time: np.array([time / self.max_timesteps], dtype=np.float32)
 *             time_space = Box(0.0, 1.0)
 *         else:
 *             self._time_preprocess_func = lambda time: np.array([time], dtype=np.int32)
 *             time_space = Box(0, self.max_timesteps, dtype=np.int32)
 *         ...
 * }</pre>
 *
 * <p>★ Note ★ — for {@code Dict} observation spaces the time information is
 * added under the key {@code "time"}; for a non-{@code Dict}, non-{@code Tuple}
 * space the observation space becomes a {@code Dict} with the keys
 * {@code "obs"} and {@code "time"}.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class TimeAwareObservationWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The maximum number of timesteps in an episode. */
    private final int maxTimesteps;

    /** The number of timesteps taken so far. */
    private int timesteps;

    /** Whether the time is normalised into {@code [0, 1]}. */
    private final boolean normalizeTime;

    /** Whether the observation is flattened into a single {@link Box}. */
    private final boolean flatten;

    /** The key under which the time is stored in a {@code Dict} space. */
    private final String dictTimeKey;

    /**
     * Create a time-aware observation wrapper.
     *
     * @param env the environment to wrap
     * @param maxTimesteps the maximum number of timesteps in an episode
     * @param flatten whether the observation is flattened into a single {@link Box}
     * @param normalizeTime whether the time is normalised into {@code [0, 1]}
     * @param dictTimeKey the key under which the time is stored
     */
    @SuppressWarnings("unchecked")
    public TimeAwareObservationWrapper(Env<ObsType, ActType> env, int maxTimesteps,
                                       boolean flatten, boolean normalizeTime,
                                       String dictTimeKey) {
        super(env);
        if (maxTimesteps <= 0) {
            throw new IllegalArgumentException(
                    "The environment must be wrapped by a TimeLimit wrapper or the spec specify a "
                    + "`max_episode_steps`.");
        }
        this.maxTimesteps = maxTimesteps;
        this.flatten = flatten;
        this.normalizeTime = normalizeTime;
        this.dictTimeKey = dictTimeKey;
        this.timesteps = 0;

        Space<ObsType> obsSpace = env.getObservationSpace();
        Box timeSpace = normalizeTime
                ? new Box(0f, 1f, new long[]{1}, "float32")
                : new Box(0f, maxTimesteps, new long[]{1}, "int32");

        if (obsSpace instanceof Dict) {
            Dict<?> dict = (Dict<?>) obsSpace;
            if (dict.getSpace(dictTimeKey) != null) {
                throw new IllegalArgumentException("The `dict_time_key` (" + dictTimeKey
                        + ") already exists in the observation space.");
            }
            Map<String, Space<?>> spaces = new LinkedHashMap<>();
            spaces.put(dictTimeKey, timeSpace);
            for (Map.Entry<String, Space<?>> e : dict.getSpaces().entrySet()) {
                spaces.put(e.getKey(), e.getValue());
            }
            setObservationSpace((Space<ObsType>) new Dict<>(spaces));
        } else {
            Map<String, Space<?>> spaces = new LinkedHashMap<>();
            spaces.put("obs", obsSpace);
            spaces.put(dictTimeKey, timeSpace);
            setObservationSpace((Space<ObsType>) new Dict<>(spaces));
        }
    }

    /**
     * Create a time-aware observation wrapper with the default options.
     *
     * @param env the environment to wrap
     * @param maxTimesteps the maximum number of timesteps in an episode
     */
    public TimeAwareObservationWrapper(Env<ObsType, ActType> env, int maxTimesteps) {
        this(env, maxTimesteps, true, false, "time");
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        ObsResult<ObsType> result = env.reset(seed, options);
        timesteps = 0;
        return new ObsResult<>(augment(result.observation()), result.info());
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        timesteps++;
        return result.withObservation(augment(result.observation()));
    }

    /**
     * Get the number of timesteps taken so far.
     *
     * @return the timestep counter
     */
    public int getTimesteps() {
        return timesteps;
    }

    /**
     * Get the maximum number of timesteps in an episode.
     *
     * @return the timestep limit
     */
    public int getMaxTimesteps() {
        return maxTimesteps;
    }

    /**
     * Build the time feature.
     *
     * @return the time feature
     */
    private float[] timeFeature() {
        if (normalizeTime) {
            return new float[]{(float) timesteps / maxTimesteps};
        }
        return new float[]{timesteps};
    }

    /**
     * Augment an observation with the time information.
     *
     * @param observation the original observation
     * @return the augmented observation
     */
    @SuppressWarnings("unchecked")
    private ObsType augment(ObsType observation) {
        float[] time = timeFeature();
        Space<ObsType> obsSpace = env.getObservationSpace();
        if (obsSpace instanceof Dict) {
            Map<String, Object> map = new LinkedHashMap<>();
            if (observation instanceof Map) {
                map.putAll((Map<String, Object>) observation);
            }
            map.put(dictTimeKey, time);
            return (ObsType) map;
        }
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("obs", observation);
        map.put(dictTimeKey, time);
        return (ObsType) map;
    }
}
