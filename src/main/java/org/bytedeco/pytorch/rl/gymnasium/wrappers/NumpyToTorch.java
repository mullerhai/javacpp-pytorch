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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;

/**
 * Wraps a NumPy-based environment such that it can be interacted with using
 * PyTorch tensors.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/numpy_to_torch.py}
 * {@code class NumpyToTorch}:</p>
 *
 * <pre>{@code
 * class NumpyToTorch(ArrayConversion):
 *     def __init__(self, env: gym.Env, device: Device | None = None):
 *         gym.utils.RecordConstructorArgs.__init__(self, device=device)
 *         super().__init__(env=env, env_xp=np, target_xp=torch, target_device=device)
 *         self.device: Device | None = device
 * }</pre>
 *
 * <h2>★ Why this wrapper matters ★</h2>
 *
 * <p>This is the <b>only</b> sanctioned bridge between Gymnasium and PyTorch.
 * It performs a pure <i>data-format</i> conversion — it does not define any
 * network, does not track gradients, and does not inherit from
 * {@code torch.nn.Module}.  The RL algorithms that <i>do</i> inherit from
 * {@code nn.Module} live one layer up, in Stable-Baselines3.</p>
 *
 * <p>★ Note ★ — upstream keeps the {@code device} argument in the recorded
 * constructor arguments <i>instead of</i> in the base class's four
 * arguments, so that {@code gym.make(spec)} can rebuild the wrapper.  The
 * Java port reproduces this by recording {@code device} first; the base
 * class's recording is then ignored, exactly as upstream's
 * "first call wins" rule prescribes.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * Env<Tensor, Tensor> torchEnv = new NumpyToTorch<>(env);
 *
 * ObsResult<Tensor> result = torchEnv.reset(42, null);
 * Tensor obs = result.observation();              // a torch.Tensor
 * StepResult<Tensor> step = torchEnv.step(torch.tensor(new int[]{0}));
 * }</pre>
 *
 * @param <EnvObsType> the inner environment's observation type
 * @param <EnvActType> the inner environment's action type
 */
public class NumpyToTorch<EnvObsType, EnvActType>
        extends ArrayConversion<EnvObsType, EnvActType,
                org.bytedeco.pytorch.Tensor, org.bytedeco.pytorch.Tensor> {

    /** The device the produced tensors should be moved to (may be {@code null}). */
    private final String device;

    /**
     * Create a NumPy-to-Torch wrapper.
     *
     * @param env the NumPy-based environment to wrap
     */
    public NumpyToTorch(Env<EnvObsType, EnvActType> env) {
        this(env, null);
    }

    /**
     * Create a NumPy-to-Torch wrapper.
     *
     * @param env the NumPy-based environment to wrap
     * @param device the device the produced tensors should be moved to, e.g.
     *               {@code "cpu"} or {@code "cuda:0"}; may be {@code null}
     */
    public NumpyToTorch(Env<EnvObsType, EnvActType> env, String device) {
        super(env, ArrayApi.NUMPY, ArrayApi.TORCH, null, device);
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
