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
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Wraps a JAX-based environment such that it can be interacted with using
 * NumPy arrays.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/jax_to_numpy.py}
 * {@code class JaxToNumpy}:</p>
 *
 * <pre>{@code
 * class JaxToNumpy(ArrayConversion):
 *     def __init__(self, env: gym.Env[ObsType, ActType]):
 *         if jnp is None:
 *             raise DependencyNotInstalled(...)
 *         gym.utils.RecordConstructorArgs.__init__(self)
 *         super().__init__(env=env, env_xp=jnp, target_xp=np)
 * }</pre>
 *
 * <p>★ Note ★ — upstream explicitly records the constructor arguments
 * <i>here</i>, before delegating to {@code ArrayConversion}, because
 * {@code ArrayConversion}'s four arguments are not part of this
 * constructor's signature.  The "first call wins" rule of
 * {@code RecordConstructorArgs} then discards the base class's recording.
 * The Java port reproduces this ordering exactly.</p>
 *
 * <p>★ Note ★ — the JAX → NumPy → JAX roundtrip is <b>not</b> guaranteed to
 * be lossless: JAX does not support non-array values, so
 * {@code jnp.int32(5) → numpy.int32(5) → jnp.int32(5)} can change the
 * concrete dtype.  The Java port has the same caveat, which is why the JAX
 * namespace is represented by the project's NumPy {@code NDArray}.</p>
 *
 * @param <EnvObsType> the inner environment's observation type
 * @param <EnvActType> the inner environment's action type
 */
public class JaxToNumpy<EnvObsType, EnvActType>
        extends ArrayConversion<EnvObsType, EnvActType, Object, Object> {

    /**
     * Create a JAX-to-NumPy wrapper.
     *
     * @param env the JAX-based environment to wrap
     */
    public JaxToNumpy(Env<EnvObsType, EnvActType> env) {
        super(env, ArrayApi.JAX, ArrayApi.NUMPY);
    }
}
