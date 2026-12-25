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
package org.bytedeco.pytorch.rl.gymnasium.vector;

/**
 * The {@link AsyncVectorEnv} possible states given the different actions.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/async_vector_env.py}
 * {@code class AsyncState(Enum)}:</p>
 *
 * <pre>{@code
 * class AsyncState(Enum):
 *     """The AsyncVectorEnv possible states given the different actions."""
 *
 *     DEFAULT = "default"
 *     WAITING_RESET = "reset"
 *     WAITING_STEP = "step"
 *     WAITING_CALL = "call"
 * }</pre>
 *
 * <p>★ Why it matters ★ — the asynchronous vector environment is a
 * <b>state machine</b>: a {@code reset} or {@code step} request may only be
 * issued when the environment is in the matching waiting state.  Issuing a
 * request in the wrong state raises {@code AlreadyPendingCallError}, and
 * waiting for a result that was never requested raises
 * {@code NoAsyncCallError}.</p>
 */
public enum AsyncState {

    /**
     * The default state — no request is in flight.
     *
     * <p>★ Python parity ★ — {@code AsyncState.DEFAULT}.</p>
     */
    DEFAULT("default"),

    /**
     * A reset request is in flight.
     *
     * <p>★ Python parity ★ — {@code AsyncState.WAITING_RESET}.</p>
     */
    WAITING_RESET("reset"),

    /**
     * A step request is in flight.
     *
     * <p>★ Python parity ★ — {@code AsyncState.WAITING_STEP}.</p>
     */
    WAITING_STEP("step"),

    /**
     * A generic call request is in flight.
     *
     * <p>★ Python parity ★ — {@code AsyncState.WAITING_CALL}.</p>
     */
    WAITING_CALL("call");

    /** The string value used in the error messages. */
    private final String value;

    /**
     * Create an async state.
     *
     * @param value the string representation
     */
    AsyncState(String value) {
        this.value = value;
    }

    /**
     * The string value of this state.
     *
     * <p>★ Python parity ★ — {@code AsyncState.value}.</p>
     *
     * @return the string value, e.g. {@code "step"}
     */
    public String getValue() {
        return value;
    }

    /**
     * Convert a string into an async state.
     *
     * @param value the string value
     * @return the matching state
     * @throws IllegalArgumentException if the value does not name a state
     */
    public static AsyncState fromValue(String value) {
        for (AsyncState state : values()) {
            if (state.value.equalsIgnoreCase(value)) {
                return state;
            }
        }
        throw new IllegalArgumentException(
                "'" + value + "' is not a valid AsyncState (expected one of default, reset, step, call)");
    }

    @Override
    public String toString() {
        return value;
    }
}
