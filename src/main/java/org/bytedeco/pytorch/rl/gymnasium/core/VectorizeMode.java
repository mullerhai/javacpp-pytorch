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

/**
 * All possible vectorization modes used in {@code make_vec}, passed as its
 * {@code vectorization_mode} argument.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/registration.py}
 * {@code class VectorizeMode}:</p>
 *
 * <pre>{@code
 * class VectorizeMode(Enum):
 *     """All possible vectorization modes used in :func:`gymnasium.make_vec`."""
 *     ASYNC = "async"
 *     SYNC = "sync"
 *     VECTOR_ENTRY_POINT = "vector_entry_point"
 * }</pre>
 */
public enum VectorizeMode {

    /**
     * The asynchronous vectorization mode.
     *
     * <p>★ Python parity ★ — {@code VectorizeMode.ASYNC}.  Each
     * sub-environment runs in its own thread, which is the mode used by
     * {@code AsyncVectorEnv}.</p>
     */
    ASYNC("async"),

    /**
     * The synchronous vectorization mode.
     *
     * <p>★ Python parity ★ — {@code VectorizeMode.SYNC}.  All
     * sub-environments are stepped sequentially in the calling thread, which
     * is the mode used by {@code SyncVectorEnv}.</p>
     */
    SYNC("sync"),

    /**
     * The native vector-environment mode.
     *
     * <p>★ Python parity ★ — {@code VectorizeMode.VECTOR_ENTRY_POINT}.  The
     * environment provides its own vectorised implementation through its
     * {@code vector_entry_point}.</p>
     */
    VECTOR_ENTRY_POINT("vector_entry_point");

    /** The string value used in the API and in the environment metadata. */
    private final String value;

    /**
     * Create a vectorization mode.
     *
     * @param value the string representation
     */
    VectorizeMode(String value) {
        this.value = value;
    }

    /**
     * The string value of this mode.
     *
     * <p>★ Python parity ★ — {@code VectorizeMode.value}.</p>
     *
     * @return the string value, e.g. {@code "sync"}
     */
    public String getValue() {
        return value;
    }

    /**
     * Convert a string into a vectorization mode.
     *
     * <p>★ Python parity ★ — direct port of {@code VectorizeMode(value)},
     * which raises a {@code ValueError} for an unknown value.</p>
     *
     * @param value the string value
     * @return the matching mode
     * @throws IllegalArgumentException if the value does not name a mode
     */
    public static VectorizeMode fromValue(String value) {
        for (VectorizeMode mode : values()) {
            if (mode.value.equalsIgnoreCase(value)) {
                return mode;
            }
        }
        throw new IllegalArgumentException(
                "'" + value + "' is not a valid VectorizeMode (expected one of async, sync, vector_entry_point)");
    }

    @Override
    public String toString() {
        return value;
    }
}
