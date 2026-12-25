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
package org.bytedeco.pytorch.rl.gymnasium.spaces;

import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;
import java.util.Objects;

/**
 * A dictionary of Spaces.
 *
 * <p>
 * Represents a dictionary where keys are space names and values are
 * Space instances. Useful for environments with multiple observations
 * or actions of different types.
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Map<String, Space<?>> spaces = new HashMap<>();
 * spaces.put("position", new Box(-1, 1, new long[]{3}));
 * spaces.put("velocity", new Box(-10, 10, new long[]{3}));
 * Space<Map<String, Object>> space = new Dict(spaces);
 *
 * // Sample
 * Map<String, Object> sample = space.sample();
 * float[] pos = (float[]) sample.get("position");
 * }</pre>
 *
 * @param <T> The type of values in this space (typically Map&lt;String, Object&gt;)
 */
public class Dict<T> extends Space<T> {

    /** The subspaces keyed by name */
    private final Map<String, Space<?>> spaces;

    /** Ordered keys */
    private String[] keys;

    /**
     * Create a Dict space from a map of subspaces.
     *
     * @param spaces Map from names to spaces
     */
    public Dict(Map<String, Space<?>> spaces) {
        super(computeShape(spaces));
        Objects.requireNonNull(spaces, "spaces cannot be null");

        this.spaces = Collections.unmodifiableMap(new HashMap<>(spaces));
        this.keys = spaces.keySet().toArray(new String[0]);

        if (spaces.isEmpty()) {
            throw new IllegalArgumentException("Dict space cannot be empty");
        }
    }

    /**
     * Sample from each subspace and combine into a map.
     *
     * @return Map of samples
     */
    @Override
    @SuppressWarnings("unchecked")
    public T sample() {
        Map<String, Object> result = new HashMap<>();
        for (Map.Entry<String, Space<?>> entry : spaces.entrySet()) {
            result.put(entry.getKey(), entry.getValue().sample());
        }
        return (T) Collections.unmodifiableMap(result);
    }

    /**
     * Check if a value is valid according to all subspaces.
     *
     * @param x The value to check
     * @return true if all subspace values are valid
     */
    @Override
    @SuppressWarnings("unchecked")
    public boolean contains(T x) {
        if (!(x instanceof Map)) {
            return false;
        }
        Map<String, Object> dict = (Map<String, Object>) x;

        // Check all keys match
        if (!dict.keySet().equals(spaces.keySet())) {
            return false;
        }

        // Check each subspace
        for (Map.Entry<String, Space<?>> entry : spaces.entrySet()) {
            Object value = dict.get(entry.getKey());
            Space<?> space = entry.getValue();
            if (value == null || !spaceContains(space, value)) {
                return false;
            }
        }
        return true;
    }

    /**
     * Helper to check if a space contains a value (avoiding wildcard issues).
     */
    @SuppressWarnings("unchecked")
    private static boolean spaceContains(Space<?> space, Object value) {
        if (space instanceof Box) {
            return ((Box) space).contains((float[]) value);
        } else if (space instanceof Discrete) {
            if (value instanceof Integer) {
                return ((Discrete) space).contains((Integer) value);
            }
        } else if (space instanceof MultiDiscrete) {
            if (value instanceof int[]) {
                return ((MultiDiscrete) space).contains((int[]) value);
            }
        }
        return false;
    }

    /**
     * Get the subspaces.
     *
     * @return Unmodifiable map of spaces
     */
    public Map<String, Space<?>> getSpaces() {
        return spaces;
    }

    /**
     * Get a specific subspace.
     *
     * @param key The subspace key
     * @return The space for that key
     */
    public Space<?> getSpace(String key) {
        return spaces.get(key);
    }

    /**
     * Get the keys.
     *
     * @return Array of key names
     */
    public String[] getKeys() {
        return keys.clone();
    }

    /**
     * Get the number of subspaces.
     *
     * @return Number of subspaces
     */
    public int size() {
        return spaces.size();
    }

    @Override
    public int getDim() {
        int total = 0;
        for (Space<?> space : spaces.values()) {
            total += space.getDim();
        }
        return total;
    }

    @Override
    public String getDtype() {
        return "dict";
    }

    /**
     * Flatten the dictionary to a single array.
     *
     * @param x The dictionary to flatten
     * @return Flattened array
     */
    @SuppressWarnings("unchecked")
    public float[] flatten(T x) {
        if (!(x instanceof Map)) {
            throw new IllegalArgumentException("Expected Map, got " + x.getClass());
        }
        Map<String, Object> dict = (Map<String, Object>) x;

        int totalDim = getDim();
        float[] result = new float[totalDim];
        int idx = 0;

        for (String key : keys) {
            Space<?> space = spaces.get(key);
            Object value = dict.get(key);

            if (value instanceof float[]) {
                float[] arr = (float[]) value;
                System.arraycopy(arr, 0, result, idx, arr.length);
                idx += arr.length;
            } else if (value instanceof double[]) {
                double[] arr = (double[]) value;
                for (double v : arr) {
                    result[idx++] = (float) v;
                }
            } else if (value instanceof int[]) {
                int[] arr = (int[]) value;
                for (int v : arr) {
                    result[idx++] = v;
                }
            } else if (value instanceof Integer) {
                result[idx++] = (Integer) value;
            }
        }
        return result;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("Dict({\n");
        for (Map.Entry<String, Space<?>> entry : spaces.entrySet()) {
            sb.append("  '").append(entry.getKey()).append("': ")
              .append(entry.getValue().toString().replace("\n", "\n  "))
              .append(",\n");
        }
        sb.append("})");
        return sb.toString();
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) return true;
        if (!(obj instanceof Dict)) return false;
        Dict<?> other = (Dict<?>) obj;
        return spaces.equals(other.spaces);
    }

    @Override
    public int hashCode() {
        return spaces.hashCode();
    }

    /**
     * Get an iterator over the subspace keys.
     *
     * <p>★ Python parity ★ — direct port of {@code Dict.__iter__}:</p>
     *
     * <pre>{@code
     * def __iter__(self) -> Iterator[str]:
     *     yield from self.spaces
     * }</pre>
     *
     * @return an iterator over the keys, in insertion order
     */
    public Iterator<String> iterator() {
        return Collections.unmodifiableSet(spaces.keySet()).iterator();
    }

    /**
     * Set (or replace) a subspace.
     *
     * <p>★ Python parity ★ — direct port of {@code Dict.__setitem__}:</p>
     *
     * <pre>{@code
     * def __setitem__(self, key: str, space: Space[Any]) -> None:
     *     self.spaces[key] = space
     * }</pre>
     *
     * @param key the subspace key
     * @param space the new subspace
     */
    public void setSpace(String key, Space<?> space) {
        spaces.put(key, space);
        keys = spaces.keySet().toArray(new String[0]);
    }

    /**
     * Remove a subspace.
     *
     * <p>★ Python parity ★ — direct port of {@code Dict.__delitem__}:</p>
     *
     * <pre>{@code
     * def __delitem__(self, key: str) -> None:
     *     del self.spaces[key]
     * }</pre>
     *
     * @param key the subspace key to remove
     */
    public void removeSpace(String key) {
        spaces.remove(key);
        keys = spaces.keySet().toArray(new String[0]);
    }

    /**
     * Set a subspace.
     *
     * <p>★ Python parity ★ — direct port of {@code Dict.__setitem__}:</p>
     *
     * <pre>{@code
     * def __setitem__(self, key: str, space: Space[Any]) -> None:
     *     self.spaces[key] = space
     * }</pre>
     *
     * <p>★ Java note ★ — Java cannot overload an operator, so the Python
     * subscript syntax is expressed as a method named {@code setItem},
     * mirroring Python's own {@code __setitem__}.</p>
     *
     * @param key   the subspace key
     * @param space the new subspace
     */
    public void setItem(String key, Space<?> space) {
        setSpace(key, space);
    }

    @Override
    public void setState(Map<String, Object> state) {
        super.setState(state);
        if (state == null) {
            return;
        }
        Object subspaces = state.get("spaces");
        if (subspaces instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Space<?>> restored = (Map<String, Space<?>>) subspaces;
            spaces.clear();
            spaces.putAll(restored);
            keys = spaces.keySet().toArray(new String[0]);
        }
    }

    private static long[] computeShape(Map<String, Space<?>> spaces) {
        // Dict doesn't have a simple shape, return empty
        return new long[0];
    }
    /**
     * Whether this space can be flattened to a {@link Box}.
     *
     * <p>★ Python parity ★ — {@code all(space.is_np_flattenable for space in self.spaces.values())}.</p>
     *
     * @return {@code true} if every subspace is numpy-flattenable
     */
    @Override
    public boolean isNpFlattenable() {
        for (Space<?> s : spaces.values()) {
            if (!s.isNpFlattenable()) {
                return false;
            }
        }
        return true;
    }

}
