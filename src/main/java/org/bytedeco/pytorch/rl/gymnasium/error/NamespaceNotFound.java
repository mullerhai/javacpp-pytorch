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
 * Raised when the user requests an env from the registry where the namespace doesn't exist.
 *
 * <p>★ Python parity ★ — direct port of `gymnasium/error.py`:</p>
 *
 * <pre>{@code
 * class NamespaceNotFound(UnregisteredEnv):
 *     """Raised when the user requests an env from the registry where the namespace doesn't exist."""
 * }</pre>
 *
 * @see Error
 */
public class NamespaceNotFound extends UnregisteredEnv {

    /** Serialisation version. */
    private static final long serialVersionUID = 1L;

    /**
     * Create the error with a message.
     *
     * @param message the error message
     */
    public NamespaceNotFound(String message) {
        super(message);
    }

    /**
     * Create the error with a message and a cause.
     *
     * @param message the error message
     * @param cause the underlying cause
     */
    public NamespaceNotFound(String message, Throwable cause) {
        super(message, cause);
    }
}
