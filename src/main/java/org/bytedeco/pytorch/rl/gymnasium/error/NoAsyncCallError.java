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
 * Raised when an asynchronous {@code reset}, or {@code step} is not running,
 * but {@code reset_wait}, or {@code step_wait} is called.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/error.py}:</p>
 *
 * <pre>{@code
 * class NoAsyncCallError(Exception):
 *     name: str
 *
 *     def __init__(self, message: str, name: str):
 *         super().__init__(message)
 *         self.name = name
 * }</pre>
 */
public class NoAsyncCallError extends RuntimeException {

    /** Serialisation version. */
    private static final long serialVersionUID = 1L;

    /** The name of the call that was expected to be pending ({@code "reset"} or {@code "step"}). */
    private final String name;

    /**
     * Create the error.
     *
     * @param message the error message
     * @param name the name of the expected call
     */
    public NoAsyncCallError(String message, String name) {
        super(message);
        this.name = name;
    }

    /**
     * The name of the expected call.
     *
     * @return {@code "reset"} or {@code "step"}
     */
    public String getName() {
        return name;
    }
}
