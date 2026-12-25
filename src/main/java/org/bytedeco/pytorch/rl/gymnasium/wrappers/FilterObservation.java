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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Tuple;

/**
 * Filters a {@link Dict} or {@link Tuple} observation space by a set of keys
 * or indexes.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/transform_observation.py}
 * {@code class FilterObservation}:</p>
 *
 * <pre>{@code
 * class FilterObservation(TransformObservation[WrapperObsType, ActType, ObsType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, filter_keys):
 *         if isinstance(env.observation_space, spaces.Dict):
 *             if not all(isinstance(key, str) for key in filter_keys):
 *                 raise TypeError(...)
 *             if any(key not in env.observation_space.spaces.keys() for key in filter_keys):
 *                 raise ValueError(...)
 *             new_observation_space = spaces.Dict({key: env.observation_space[key] for key in filter_keys})
 *             if len(new_observation_space) == 0:
 *                 raise ValueError("The observation space is empty due to filtering all of the keys.")
 *             TransformObservation.__init__(self, env=env,
 *                                          func=lambda obs: {key: obs[key] for key in filter_keys},
 *                                          observation_space=new_observation_space)
 *         elif isinstance(env.observation_space, spaces.Tuple):
 *             ...
 * }</pre>
 *
 * <p>★ Key behaviour ★ — for a {@code Dict} space the filter keys must be
 * strings; for a {@code Tuple} space they must be integers.  Mixing them up
 * raises, exactly like upstream, instead of silently filtering nothing.</p>
 *
 * @param <ActType> the action type
 */
public class FilterObservation<ActType> extends TransformObservation<Object, ActType, Object> {

    /** The filter keys. */
    private final Object[] filterKeys;

    /**
     * Create a filter observation wrapper.
     *
     * @param env the environment to wrap
     * @param filterKeys the set of subspaces to be <i>included</i> — strings
     *                   for a {@link Dict} space, integers for a {@link Tuple}
     *                   space
     * @throws IllegalArgumentException if the keys do not match the observation
     *                                  space's type, are missing, or filter
     *                                  everything away
     */
    @SuppressWarnings("unchecked")
    public FilterObservation(Env<?, ActType> env, Object[] filterKeys) {
        super((Env<Object, ActType>) env, o -> null, (Space<Object>) null);
        this.filterKeys = filterKeys.clone();
        Space<?> obsSpace = env.getObservationSpace();
        if (obsSpace instanceof Dict) {
            Map<String, Space<?>> spaces = ((Dict<?>) obsSpace).getSpaces();
            Map<String, Space<?>> filtered = new LinkedHashMap<>();
            for (Object key : filterKeys) {
                if (!(key instanceof String)) {
                    throw new IllegalArgumentException(
                            "All filter keys must be strings for a Dict space, got " + java.util.Arrays.toString(filterKeys));
                }
                String name = (String) key;
                if (!spaces.containsKey(name)) {
                    throw new IllegalArgumentException("All the `filter_keys` must be included in the observation space.\n"
                            + "Filter keys: " + java.util.Arrays.toString(filterKeys) + "\n"
                            + "Observation keys: " + spaces.keySet());
                }
                filtered.put(name, spaces.get(name));
            }
            if (filtered.isEmpty()) {
                throw new IllegalArgumentException("The observation space is empty due to filtering all of the keys.");
            }
            setObservationSpace((Space<Object>) new Dict<Object>(filtered));
        } else if (obsSpace instanceof Tuple) {
            Tuple<?> tuple = (Tuple<?>) obsSpace;
            Space<?>[] spaces = tuple.getSpaces();
            Space<?>[] filtered = new Space<?>[filterKeys.length];
            java.util.Set<Integer> seen = new java.util.LinkedHashSet<>();
            for (int i = 0; i < filterKeys.length; i++) {
                Object key = filterKeys[i];
                if (!(key instanceof Integer)) {
                    throw new IllegalArgumentException(
                            "All filter keys must be integers for a Tuple space, got " + java.util.Arrays.toString(filterKeys));
                }
                int index = (Integer) key;
                if (!seen.add(index)) {
                    throw new IllegalArgumentException("Duplicate keys exist, filter_keys: "
                            + java.util.Arrays.toString(filterKeys));
                }
                if (index < 0 || index >= spaces.length) {
                    throw new IllegalArgumentException(
                            "All the `filter_keys` must be included in the length of the observation space.\n"
                            + "Filter keys: " + java.util.Arrays.toString(filterKeys)
                            + ", length of observation: " + spaces.length);
                }
                filtered[i] = spaces[index];
            }
            if (filtered.length == 0) {
                throw new IllegalArgumentException("The observation space is empty due to filtering all keys.");
            }
            setObservationSpace((Space<Object>) new Tuple<Object>(filtered));
        } else {
            throw new IllegalArgumentException(
                    "FilterObservation wrapper is only usable with `Dict` and `Tuple` observations, actual type: "
                            + obsSpace.getClass().getSimpleName());
        }
    }

    @Override
    public Object observation(Object observation) {
        if (observation instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> map = (Map<String, Object>) observation;
            Map<String, Object> out = new LinkedHashMap<>();
            for (Object key : filterKeys) {
                out.put((String) key, map.get(key));
            }
            return out;
        }
        if (observation instanceof Object[]) {
            Object[] arr = (Object[]) observation;
            Object[] out = new Object[filterKeys.length];
            for (int i = 0; i < filterKeys.length; i++) {
                out[i] = arr[(Integer) filterKeys[i]];
            }
            return out;
        }
        throw new IllegalArgumentException("Cannot filter observation of type "
                + (observation == null ? "null" : observation.getClass().getName()));
    }

    /**
     * The filter keys.
     *
     * @return the keys
     */
    public Object[] getFilterKeys() {
        return filterKeys.clone();
    }
}
