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
package org.bytedeco.pytorch.rl.gymnasium.core;

import java.util.Map;

/**
 * Options for environment reset.
 *
 * <p>
 * This class provides a way to pass additional options when resetting
 * an environment. Subclasses can define specific option fields.
 *
 * @see Env#reset(int, Options)
 */
public class Options {
    /**
     * The environment-construction keyword arguments.
     *
     * <p>★ Python parity ★ — {@code gym.make("FrozenLake-v1",
     * is_slippery=False)} forwards {@code is_slippery} to the environment
     * constructor, whereas {@code env.reset(options={...})} forwards them
     * to {@code reset()}.  Java has a single {@link Options} type for both
     * paths, so the same map is inspected by both sides: the constructor
     * reads the keys it understands and ignores the rest, and {@code reset()}
     * reads the keys it understands and ignores the rest.  Unknown keys are
     * silently ignored rather than raising, which matches Python's behaviour
     * for keyword arguments that a given environment does not declare.</p>
     */
    private final java.util.Map<String, Object> kwargs;

    /**
     * Create default options with no additional settings.
     */
    public Options() {
        this.kwargs = new java.util.LinkedHashMap<>();
    }

    /**
     * Create options carrying the given keyword arguments.
     *
     * @param kwargs the keyword arguments
     */
    public Options(java.util.Map<String, Object> kwargs) {
        this.kwargs = new java.util.LinkedHashMap<>(kwargs);
    }

    /**
     * Get the keyword arguments as an unmodifiable view.
     *
     * @return the keyword arguments
     */
    public java.util.Map<String, Object> kwargs() {
        return java.util.Collections.unmodifiableMap(kwargs);
    }

    /**
     * Look up a keyword argument.
     *
     * @param key the argument name
     * @return the value, or {@code null} when absent
     */
    public Object get(String key) {
        return kwargs.get(key);
    }

    /**
     * Whether a keyword argument is present.
     *
     * @param key the argument name
     * @return {@code true} when the key is present
     */
    public boolean containsKey(String key) {
        return kwargs.containsKey(key);
    }

    /**
     * Look up a keyword argument with a fallback.
     *
     * @param key the argument name
     * @param fallback the value to return when the key is absent
     * @return the value or the fallback
     */
    public Object getOr(String key, Object fallback) {
        Object v = kwargs.get(key);
        return v != null ? v : fallback;
    }

    /**
     * Look up a boolean keyword argument.
     *
     * @param key the argument name
     * @param fallback the value to return when the key is absent
     * @return the boolean value
     */
    public boolean getBoolean(String key, boolean fallback) {
        Object v = kwargs.get(key);
        if (v instanceof Boolean) return (Boolean) v;
        if (v instanceof String) return Boolean.parseBoolean((String) v);
        return fallback;
    }

    /**
     * Look up an integer keyword argument.
     *
     * @param key the argument name
     * @param fallback the value to return when the key is absent
     * @return the integer value
     */
    public int getInt(String key, int fallback) {
        Object v = kwargs.get(key);
        if (v instanceof Number) return ((Number) v).intValue();
        if (v instanceof String) {
            try {
                return Integer.parseInt(((String) v).trim());
            } catch (NumberFormatException ignored) {
                return fallback;
            }
        }
        return fallback;
    }

    /**
     * Look up a double keyword argument.
     *
     * @param key the argument name
     * @param fallback the value to return when the key is absent
     * @return the double value
     */
    public double getDouble(String key, double fallback) {
        Object v = kwargs.get(key);
        if (v instanceof Number) return ((Number) v).doubleValue();
        if (v instanceof String) {
            try {
                return Double.parseDouble(((String) v).trim());
            } catch (NumberFormatException ignored) {
                return fallback;
            }
        }
        return fallback;
    }

    /**
     * Look up a string keyword argument.
     *
     * <p>Only a {@link String} value is accepted; any other type yields the
     * fallback.  This keeps {@code getString("desc", "4x4")} from turning a
     * {@code String[]} map into its {@code toString()} representation.</p>
     *
     * @param key the argument name
     * @param fallback the value to return when the key is absent or not a string
     * @return the string value
     */
    public String getString(String key, String fallback) {
        Object v = kwargs.get(key);
        return v instanceof String ? (String) v : fallback;
    }

    /**
     * Add or replace a keyword argument.
     *
     * <p>★ Python parity ★ — upstream's {@code make()} merges the spec's
     * keyword arguments with the caller's, so the caller's values win.</p>
     *
     * @param key the argument name
     * @param value the argument value
     */
    public void putKwargs(String key, Object value) {
        kwargs.put(key, value);
    }

    /**
     * Look up a map-description keyword argument.
     *
     * <p>Python's toy-text environments accept {@code desc} either as a map
     * name ({@code "4x4"} / {@code "8x8"}) or as a list of row strings.  The
     * Java port accepts the same two shapes.</p>
     *
     * @param key the argument name
     * @param fallback the map name to use when the key is absent
     * @return the map description
     */
    public String[] getDesc(String key, String fallback) {
        Object v = kwargs.get(key);
        if (v instanceof String[]) return ((String[]) v).clone();
        if (v instanceof java.util.List) {
            java.util.List<?> l = (java.util.List<?>) v;
            String[] out = new String[l.size()];
            for (int i = 0; i < out.length; i++) out[i] = String.valueOf(l.get(i));
            return out;
        }
        if (v instanceof String) return new String[]{((String) v).isEmpty() ? fallback : (String) v};
        // Absent → the fallback is a *map name* ("4x4" / "8x8"), which the
        // environment resolves against its built-in maps.
        return new String[]{fallback};
    }

    /**
     * Options for Atari-style environments with framestack.
     */
    public static class AtariOptions extends Options {
        private final int frameskip;
        private final double repeatActionProbability;

        public AtariOptions() {
            this(4, 0.0);
        }

        public AtariOptions(int frameskip, double repeatActionProbability) {
            this.frameskip = frameskip;
            this.repeatActionProbability = repeatActionProbability;
        }

        public int getFrameskip() {
            return frameskip;
        }

        public double getRepeatActionProbability() {
            return repeatActionProbability;
        }
    }

    /**
     * Options for vectorized environment reset.
     */
    public static class VectorOptions extends Options {
        private final int[] seeds;
        private final Map<Integer, Options> options;

        public VectorOptions(int[] seeds, Map<Integer, Options> options) {
            this.seeds = seeds;
            this.options = options;
        }

        public VectorOptions(int[] seeds) {
            this(seeds, null);
        }

        public int[] getSeeds() {
            return seeds;
        }

        public Map<Integer, Options> getOptions() {
            return options;
        }

        public Options getOptions(int index) {
            if (options == null) return null;
            return options.get(index);
        }
    }
}
