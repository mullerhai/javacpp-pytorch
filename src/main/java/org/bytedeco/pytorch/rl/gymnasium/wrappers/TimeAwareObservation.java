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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Tuple;
import org.bytedeco.pytorch.rl.gymnasium.spaces.utils.SpaceUtils;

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
 * class TimeAwareObservation(gym.ObservationWrapper[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, flatten=True, normalize_time=False, *, dict_time_key="time"):
 *         gym.utils.RecordConstructorArgs.__init__(
 *             self, flatten=flatten, normalize_time=normalize_time, dict_time_key=dict_time_key)
 *         gym.ObservationWrapper.__init__(self, env)
 *         self.flatten = flatten
 *         self.normalize_time = normalize_time
 *
 *         if env.spec is not None and env.spec.max_episode_steps is not None:
 *             self.max_timesteps = env.spec.max_episode_steps
 *         else:
 *             wrapped_env = env
 *             while isinstance(wrapped_env, gym.Wrapper):
 *                 if isinstance(wrapped_env, gym.wrappers.TimeLimit):
 *                     self.max_timesteps = wrapped_env._max_episode_steps
 *                     break
 *                 wrapped_env = wrapped_env.env
 *             if not isinstance(wrapped_env, gym.wrappers.TimeLimit):
 *                 raise ValueError(
 *                     "The environment must be wrapped by a TimeLimit wrapper or the spec specify a `max_episode_steps`."
 *                 )
 *
 *         self.timesteps: int = 0
 *
 *         if self.normalize_time:
 *             self._time_preprocess_func = lambda time: np.array([time / self.max_timesteps], dtype=np.float32)
 *             time_space = Box(0.0, 1.0)
 *         else:
 *             self._time_preprocess_func = lambda time: np.array([time], dtype=np.int32)
 *             time_space = Box(0, self.max_timesteps, dtype=np.int32)
 *
 *         if isinstance(env.observation_space, Dict):
 *             if dict_time_key in env.observation_space.keys():
 *                 raise ValueError(f"The `dict_time_key` ({dict_time_key!r}) already exists in the observation space.")
 *             observation_space = Dict({dict_time_key: time_space, **env.observation_space.spaces})
 *             self._append_data_func = lambda obs, time: {dict_time_key: time, **obs}
 *         elif isinstance(env.observation_space, Tuple):
 *             observation_space = Tuple(env.observation_space.spaces + (time_space,))
 *             self._append_data_func = lambda obs, time: obs + (time,)
 *         else:
 *             observation_space = Dict(obs=env.observation_space, time=time_space)
 *             self._append_data_func = lambda obs, time: {"obs": obs, "time": time}
 *
 *         if self.flatten:
 *             self.observation_space = spaces.flatten_space(observation_space)
 *             self._obs_postprocess_func = lambda obs: spaces.flatten(observation_space, obs)
 *         else:
 *             self.observation_space = observation_space
 *             self._obs_postprocess_func = lambda obs: obs
 *
 *     def observation(self, observation):
 *         return self._obs_postprocess_func(
 *             self._append_data_func(observation, self._time_preprocess_func(self.timesteps)))
 *
 *     def step(self, action):
 *         self.timesteps += 1
 *         return super().step(action)
 *
 *     def reset(self, *, seed=None, options=None):
 *         self.timesteps = 0
 *         return super().reset(seed=seed, options=options)
 * }</pre>
 *
 * <p>★ Note ★ — for {@code Dict} observation spaces the time information is
 * added under the key {@code "time"} (configurable via
 * {@code dict_time_key}); for a {@code Tuple} observation space, the time
 * information is added as the final element in the tuple; otherwise the
 * observation space is transformed into a {@code Dict} observation space with
 * two keys, {@code "obs"} and {@code "time"}.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class TimeAwareObservation<ObsType, ActType> extends Wrapper<ObsType, ActType> {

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
    public TimeAwareObservation(Env<ObsType, ActType> env, int maxTimesteps,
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

        recordConstructorArgs("flatten", flatten, "normalize_time", normalizeTime,
                "dict_time_key", dictTimeKey);

        Space<ObsType> obsSpace = env.getObservationSpace();
        Box timeSpace = normalizeTime
                ? new Box(0f, 1f, new long[]{1}, "float32")
                : new Box(0f, maxTimesteps, new long[]{1}, "int32");

        Space<?> newSpace;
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
            newSpace = new Dict<>(spaces);
        } else if (obsSpace instanceof Tuple) {
            Tuple<?> tuple = (Tuple<?>) obsSpace;
            Space<?>[] spaces = new Space<?>[tuple.size() + 1];
            System.arraycopy(tuple.getSpaces(), 0, spaces, 0, tuple.size());
            spaces[tuple.size()] = timeSpace;
            newSpace = new Tuple<>(spaces);
        } else {
            Map<String, Space<?>> spaces = new LinkedHashMap<>();
            spaces.put("obs", obsSpace);
            spaces.put(dictTimeKey, timeSpace);
            newSpace = new Dict<>(spaces);
        }

        if (flatten) {
            Space<?> flat = SpaceUtils.flattenSpace(newSpace);
            if (!(flat instanceof Box)) {
                throw new IllegalArgumentException(
                        "TimeAwareObservation requires a numpy-flattenable observation space, got " + newSpace);
            }
            setObservationSpace((Space<ObsType>) flat);
        } else {
            setObservationSpace((Space<ObsType>) newSpace);
        }
    }

    /**
     * Create a time-aware observation wrapper with the default options.
     *
     * @param env the environment to wrap
     * @param maxTimesteps the maximum number of timesteps in an episode
     */
    public TimeAwareObservation(Env<ObsType, ActType> env, int maxTimesteps) {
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
     * Python's {@code observation(observation)} — augment an observation with
     * the time information.
     *
     * <pre>{@code
     * def observation(self, observation):
     *     return self._append_data_func(observation, self._time_preprocess_func(self.timesteps))
     * }</pre>
     *
     * @param observation the original observation
     * @return the observation augmented with the time feature
     */
    public ObsType observation(ObsType observation) {
        return augment(observation);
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
        Object augmented;
        if (obsSpace instanceof Dict) {
            Map<String, Object> map = new LinkedHashMap<>();
            map.put(dictTimeKey, time);
            if (observation instanceof Map) {
                map.putAll((Map<String, Object>) observation);
            }
            augmented = map;
        } else if (obsSpace instanceof Tuple) {
            Object[] array = observation instanceof Object[]
                    ? ((Object[]) observation).clone() : new Object[0];
            Object[] out = new Object[array.length + 1];
            System.arraycopy(array, 0, out, 0, array.length);
            out[array.length] = time;
            augmented = out;
        } else {
            Map<String, Object> map = new LinkedHashMap<>();
            map.put("obs", observation);
            map.put(dictTimeKey, time);
            augmented = map;
        }

        if (flatten) {
            Space<?> flatSpace = getObservationSpace();
            if (flatSpace instanceof Box) {
                // ★ Python parity — upstream flattens with the *unflattened*
                //   observation space's layout, so the augmented structure is
                //   rebuilt from the inner space.
                Object flat = SpaceUtils.flatten(innerAugmentedSpace(), augmented);
                if (flat instanceof float[]) {
                    return (ObsType) flat;
                }
            }
        }
        return (ObsType) augmented;
    }

    /**
     * The un-flattened observation space used for the flattening step.
     *
     * @return the augmented (unflattened) space
     */
    private Space<?> innerAugmentedSpace() {
        Space<ObsType> obsSpace = env.getObservationSpace();
        Box timeSpace = normalizeTime
                ? new Box(0f, 1f, new long[]{1}, "float32")
                : new Box(0f, maxTimesteps, new long[]{1}, "int32");
        if (obsSpace instanceof Dict) {
            Map<String, Space<?>> spaces = new LinkedHashMap<>();
            spaces.put(dictTimeKey, timeSpace);
            for (Map.Entry<String, Space<?>> e : ((Dict<?>) obsSpace).getSpaces().entrySet()) {
                spaces.put(e.getKey(), e.getValue());
            }
            return new Dict<>(spaces);
        }
        if (obsSpace instanceof Tuple) {
            Tuple<?> tuple = (Tuple<?>) obsSpace;
            Space<?>[] spaces = new Space<?>[tuple.size() + 1];
            System.arraycopy(tuple.getSpaces(), 0, spaces, 0, tuple.size());
            spaces[tuple.size()] = timeSpace;
            return new Tuple<>(spaces);
        }
        Map<String, Space<?>> spaces = new LinkedHashMap<>();
        spaces.put("obs", obsSpace);
        spaces.put(dictTimeKey, timeSpace);
        return new Dict<>(spaces);
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "timesteps":
                return timesteps;
            case "max_timesteps":
                return maxTimesteps;
            case "flatten":
                return flatten;
            case "normalize_time":
                return normalizeTime;
            case "dict_time_key":
                return dictTimeKey;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
