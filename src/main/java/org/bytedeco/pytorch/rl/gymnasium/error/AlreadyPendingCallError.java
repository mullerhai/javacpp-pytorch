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
package org.bytedeco.pytorch.rl.gymnasium.error;

/**
 * Raised when {@code reset}, or {@code step} is called asynchronously and a
 * second asynchronous call is started before the first one completed.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/error.py}:</p>
 *
 * <pre>{@code
 * class AlreadyPendingCallError(Exception):
 *     name: str
 *
 *     def __init__(self, message: str, name: str):
 *         super().__init__(message)
 *         self.name = name
 * }</pre>
 *
 * <p>Python derives this from plain {@code Exception} rather than from
 * {@link Error}: it is a vector-environment protocol violation, not a
 * registration or usage error.  The Java port keeps that separation.</p>
 */
public class AlreadyPendingCallError extends RuntimeException {

    /** Serialisation version. */
    private static final long serialVersionUID = 1L;

    /** The name of the pending call ({@code "reset"} or {@code "step"}). */
    private final String name;

    /**
     * Create the error.
     *
     * @param message the error message
     * @param name the name of the pending call
     */
    public AlreadyPendingCallError(String message, String name) {
        super(message);
        this.name = name;
    }

    /**
     * The name of the pending call.
     *
     * @return {@code "reset"} or {@code "step"}
     */
    public String getName() {
        return name;
    }
}
