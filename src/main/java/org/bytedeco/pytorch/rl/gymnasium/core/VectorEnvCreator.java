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

import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;

/**
 * The function type expected for a vectorized environment.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/envs/registration.py}
 * {@code class VectorEnvCreator(Protocol)}:</p>
 *
 * <pre>{@code
 * class VectorEnvCreator(Protocol):
 *     """Function type expected for an environment."""
 *
 *     def __call__(self, **kwargs: Any) -> gym.vector.VectorEnv: ...
 * }</pre>
 */
@FunctionalInterface
public interface VectorEnvCreator {

    /**
     * Create the vectorized environment.
     *
     * @param kwargs the keyword arguments passed to the environment
     *                constructor
     * @return the created vector environment
     */
    VectorEnv<?, ?> create(Map<String, Object> kwargs);

    /**
     * Create the vectorized environment.
     *
     * <p>★ Python parity ★ — Python's {@code EnvCreator} protocol declares
     * a single {@code __call__} method.  The Java port names the abstract
     * method {@link #create(Map)} (so that the interface stays
     * {@link FunctionalInterface}) and exposes the Python-style
     * {@code call} name as a default method.</p>
     *
     * @param kwargs the keyword arguments passed to the environment
     *                constructor
     * @return the created vector environment
     */
    default VectorEnv<?, ?> call(Map<String, Object> kwargs) {
        return create(kwargs);
    }
}
