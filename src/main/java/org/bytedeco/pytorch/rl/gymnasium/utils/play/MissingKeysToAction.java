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
package org.bytedeco.pytorch.rl.gymnasium.utils.play;

/**
 * Raised when the environment does not have a default {@code keys_to_action}
 * mapping.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/utils/play.py}
 * {@code class MissingKeysToAction(Exception)}:</p>
 *
 * <pre>{@code
 * class MissingKeysToAction(Exception):
 *     """Raised when the environment does not have a default ``keys_to_action`` mapping."""
 * }</pre>
 */
public class MissingKeysToAction extends RuntimeException {

    /** The serial version UID. */
    private static final long serialVersionUID = 1L;

    /**
     * Create the exception.
     *
     * @param message the detail message
     */
    public MissingKeysToAction(String message) {
        super(message);
    }

    /**
     * Create the exception.
     *
     * @param message the detail message
     * @param cause the cause
     */
    public MissingKeysToAction(String message, Throwable cause) {
        super(message, cause);
    }
}
