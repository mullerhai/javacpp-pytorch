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
 * Error superclass — the root of Gymnasium's exception hierarchy.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/error.py}:</p>
 *
 * <pre>{@code
 * class Error(Exception):
 *     """Error superclass."""
 * }</pre>
 *
 * <p>In Python every Gymnasium-specific failure derives from {@code Error},
 * which allows user code to catch the whole family with a single
 * {@code except gymnasium.error.Error}.  Java's checked exceptions would
 * force every {@code step()}/{@code reset()} call site to declare the
 * failure, so this hierarchy deliberately extends
 * {@link RuntimeException}: Gymnasium errors are programming/usage errors,
 * not conditions a caller can meaningfully recover from mid-episode.</p>
 *
 * @see UnregisteredEnv
 * @see RegistrationError
 * @see DependencyNotInstalled
 * @see UnsupportedMode
 * @see InvalidMetadata
 * @see ResetNeeded
 * @see InvalidAction
 * @see MissingArgument
 * @see InvalidProbability
 * @see InvalidBound
 */
public class Error extends RuntimeException {

    /** Serialisation version. */
    private static final long serialVersionUID = 1L;

    /**
     * Create an error with a message.
     *
     * @param message the error message
     */
    public Error(String message) {
        super(message);
    }

    /**
     * Create an error with a message and a cause.
     *
     * @param message the error message
     * @param cause the underlying cause
     */
    public Error(String message, Throwable cause) {
        super(message, cause);
    }
}
