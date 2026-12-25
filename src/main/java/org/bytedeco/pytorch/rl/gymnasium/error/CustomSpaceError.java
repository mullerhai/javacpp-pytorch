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
 * The space is a custom {@code gymnasium.Space} instance and is therefore not
 * supported by {@code AsyncVectorEnv} with {@code shared_memory=True}.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/error.py}:</p>
 *
 * <pre>{@code
 * class CustomSpaceError(Exception):
 *     """The space is a custom gymnasium.Space instance, and is not supported by `AsyncVectorEnv` with `shared_memory=True`."""
 * }</pre>
 */
public class CustomSpaceError extends RuntimeException {

    /** Serialisation version. */
    private static final long serialVersionUID = 1L;

    /**
     * Create the error with a message.
     *
     * @param message the error message
     */
    public CustomSpaceError(String message) {
        super(message);
    }
}
