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
 * Error message for importing an old version of a wrapper.
 *
 * <p>★ Python parity ★ — direct port of {@code gymnasium/error.py}:</p>
 *
 * <pre>{@code
 * class DeprecatedWrapper(ImportError):
 *     """Error message for importing an old version of a wrapper."""
 * }</pre>
 *
 * <p>Note that Python derives this from {@code ImportError} — <b>not</b>
 * from {@code Error}.  That is deliberate: the failure happens at
 * <i>import</i> time, when the user asks for a wrapper that was moved or
 * renamed, and the Python code catches it with {@code except ImportError}.
 *
 * <p>Java has no {@code ImportError}, so this class extends
 * {@link RuntimeException} directly.  It is deliberately <b>not</b> a
 * subclass of {@link Error}, so that {@code catch (Error e)} does not
 * accidentally swallow it — the same separation Python's hierarchy
 * expresses.</p>
 */
public class DeprecatedWrapper extends RuntimeException {

    /** Serialisation version. */
    private static final long serialVersionUID = 1L;

    /**
     * Create the error with a message.
     *
     * @param message the error message
     */
    public DeprecatedWrapper(String message) {
        super(message);
    }
}
