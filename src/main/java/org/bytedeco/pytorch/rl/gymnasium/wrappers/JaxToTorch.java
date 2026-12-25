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

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Wraps a JAX-based environment so that it can be interacted with using
 * PyTorch tensors.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/jax_to_torch.py}
 * {@code class JaxToTorch}:</p>
 *
 * <pre>{@code
 * class JaxToTorch(ArrayConversion):
 *     def __init__(self, env: gym.Env, device: Device | None = None):
 *         gym.utils.RecordConstructorArgs.__init__(self, device=device)
 *         super().__init__(env=env, env_xp=jnp, target_xp=torch, target_device=device)
 *         self.device: Device | None = device
 * }</pre>
 *
 * <p>★ Note ★ — upstream's {@code device} argument was part of the public
 * API and is kept for backward compatibility, even though the base class
 * now owns {@code _env_device} / {@code _target_device}.  The Java port
 * keeps the {@code device} accessor with the same semantics.</p>
 *
 * @param <EnvObsType> the inner environment's observation type
 * @param <EnvActType> the inner environment's action type
 */
public class JaxToTorch<EnvObsType, EnvActType>
        extends ArrayConversion<EnvObsType, EnvActType, Tensor, Tensor> {

    /** The device the produced tensors should be moved to (may be {@code null}). */
    private final String device;

    /**
     * Create a JAX-to-Torch wrapper.
     *
     * @param env the JAX-based environment to wrap
     */
    public JaxToTorch(Env<EnvObsType, EnvActType> env) {
        this(env, null);
    }

    /**
     * Create a JAX-to-Torch wrapper.
     *
     * @param env the JAX-based environment to wrap
     * @param device the device the produced tensors should be moved to, e.g.
     *               {@code "cpu"} or {@code "cuda:0"}; may be {@code null}
     */
    public JaxToTorch(Env<EnvObsType, EnvActType> env, String device) {
        super(env, ArrayApi.JAX, ArrayApi.TORCH, null, device);
        this.device = device;

        // ★ Python parity — upstream records `device` here and the base
        //   class's own recording is then ignored ("first call wins").
        Map<String, Object> kwargs = new LinkedHashMap<>();
        kwargs.put("device", device);
        recordConstructorArgs(kwargs);
    }

    /**
     * Get the device the produced tensors live on.
     *
     * <p>★ Python parity ★ — upstream's {@code device} attribute.</p>
     *
     * @return the device name, or {@code null} if no device was requested
     */
    public String getDevice() {
        return device;
    }
}
