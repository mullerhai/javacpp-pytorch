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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.numpy.NDArray;
import org.bytedeco.pytorch.data.numpy.NP;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Wraps a NumPy-based environment such that it can be interacted with using
 * PyTorch Tensors.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/numpy_to_torch.py}
 * {@code class NumpyToTorch} and of its base class
 * {@code gymnasium/wrappers/array_conversion.py}
 * {@code class ArrayConversion}:</p>
 *
 * <pre>{@code
 * class ArrayConversion(gym.Wrapper):
 *     def __init__(self, env, env_xp, target_xp, env_device=None, target_device=None):
 *         ...
 *
 *     def step(self, action):
 *         action = array_conversion(action, xp=self._env_xp, device=self._env_device)
 *         obs, reward, terminated, truncated, info = self.env.step(action)
 *         return (
 *             array_conversion(obs, xp=self._target_xp, device=self._target_device),
 *             float(reward),
 *             bool(terminated),
 *             bool(truncated),
 *             array_conversion(info, xp=self._target_xp, device=self._target_device),
 *         )
 *
 *     def reset(self, *, seed=None, options=None):
 *         if options:
 *             options = array_conversion(options, self._env_xp, self._env_device)
 *         return array_conversion(self.env.reset(seed=seed, options=options),
 *                                 self._target_xp, self._target_device)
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
 * <p>Because the conversion is driven by the environment's declared spaces,
 * the wrapper is <b>type-preserving</b>: a {@code Box} observation becomes a
 * floating-point tensor, a {@code Discrete} observation becomes a 64-bit
 * integer tensor, and so on.</p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * Env<float[], Integer> env = new CartPoleEnv(null);
 * Env<Tensor, Tensor> torchEnv = new NumpyToTorchWrapper<>(env);
 *
 * ObsResult<Tensor> result = torchEnv.reset(42, null);
 * Tensor obs = result.observation();              // a torch.Tensor
 * StepResult<Tensor> step = torchEnv.step(torch.tensor(new int[]{0}));
 * }</pre>
 *
 * @param <ObsType> the inner environment's observation type
 * @param <ActType> the inner environment's action type
 */
public class NumpyToTorchWrapper<ObsType, ActType> extends Wrapper<Tensor, Tensor> {

    /** The inner environment, whose observations / actions are converted. */
    private final Env<ObsType, ActType> innerEnv;

    /** The device the produced tensors should live on (may be {@code null}). */
    private final String device;

    /**
     * Create a NumPy-to-Torch wrapper.
     *
     * @param env the NumPy-based environment to wrap
     */
    public NumpyToTorchWrapper(Env<ObsType, ActType> env) {
        this(env, null);
    }

    /**
     * Create a NumPy-to-Torch wrapper.
     *
     * @param env the NumPy-based environment to wrap
     * @param device the device the produced tensors should be moved to, e.g.
     *               {@code "cpu"} or {@code "cuda:0"}; may be {@code null}
     */
    @SuppressWarnings("unchecked")
    public NumpyToTorchWrapper(Env<ObsType, ActType> env, String device) {
        super((Env<Tensor, Tensor>) env);
        this.innerEnv = env;
        this.device = device;
    }

    /**
     * Get the device the produced tensors live on.
     *
     * @return the device name, or {@code null} if no device was requested
     */
    public String getDevice() {
        return device;
    }

    @Override
    @SuppressWarnings({"unchecked", "rawtypes"})
    public StepResult<Tensor> step(Tensor action) {
        StepResult<ObsType> result = ((Env) innerEnv).step(convertAction(action));
        return new StepResult<>(toTorch(result.observation()), result.reward(),
                result.terminated(), result.truncated(), infoToTorch(result.info()));
    }

    @Override
    public ObsResult<Tensor> reset(int seed, Options options) {
        ObsResult<ObsType> result = innerEnv.reset(seed, options);
        return new ObsResult<>(toTorch(result.observation()), infoToTorch(result.info()));
    }

    /**
     * Convert a {@link Tensor} action into the inner environment's action type.
     *
     * <p>The conversion is driven by the inner environment's declared action
     * space, so the resulting Java object has exactly the type the
     * environment expects: an {@code Integer} for a {@code Discrete} space, a
     * {@code float[]} for a {@code Box} space, an {@code int[]} for
     * {@code MultiDiscrete} / {@code MultiBinary}.</p>
     *
     * @param action the tensor action
     * @return the converted action
     */
    public Object convertAction(Tensor action) {
        if (action == null) {
            return null;
        }
        Space<?> space = innerEnv.getActionSpace();
        NDArray arr = NP.fromTensor(action);
        if (space instanceof Discrete) {
            return (int) arr.getLong(0);
        }
        if (space instanceof MultiDiscrete || space instanceof MultiBinary) {
            return arr.asIntArray();
        }
        if (space instanceof Box) {
            return arr.asFloatArray();
        }
        return numpyFromTensor(action);
    }

    /**
     * Convert a NumPy-flavoured observation into a {@link Tensor}.
     *
     * @param observation the observation
     * @return the tensor, or {@code null} if the observation was {@code null}
     */
    public Tensor toTorch(Object observation) {
        if (observation == null) {
            return null;
        }
        if (observation instanceof Tensor) {
            return moveToDevice((Tensor) observation);
        }
        if (observation instanceof float[]) {
            return moveToDevice(torch.tensor((float[]) observation));
        }
        if (observation instanceof double[]) {
            return moveToDevice(torch.tensor((double[]) observation));
        }
        if (observation instanceof int[]) {
            return moveToDevice(torch.tensor((int[]) observation));
        }
        if (observation instanceof long[]) {
            return moveToDevice(torch.tensor((long[]) observation));
        }
        if (observation instanceof byte[]) {
            return moveToDevice(torch.tensor((byte[]) observation));
        }
        if (observation instanceof boolean[]) {
            boolean[] b = (boolean[]) observation;
            long[] mask = new long[b.length];
            for (int i = 0; i < b.length; i++) {
                mask[i] = b[i] ? 1 : 0;
            }
            return moveToDevice(torch.tensor(mask));
        }
        if (observation instanceof Integer) {
            return moveToDevice(torch.tensor(new long[]{(Integer) observation}));
        }
        if (observation instanceof Number) {
            return moveToDevice(torch.tensor(new double[]{((Number) observation).doubleValue()}));
        }
        if (observation instanceof NDArray) {
            return moveToDevice(((NDArray) observation).toTensor());
        }
        if (observation instanceof Map) {
            Map<?, ?> map = (Map<?, ?>) observation;
            Map<String, Object> converted = new LinkedHashMap<>();
            for (Map.Entry<?, ?> e : map.entrySet()) {
                converted.put(String.valueOf(e.getKey()), toTorch(e.getValue()));
            }
            return tensorsToTensor(converted);
        }
        if (observation instanceof Object[]) {
            Object[] arr = (Object[]) observation;
            List<Object> converted = new ArrayList<>(arr.length);
            for (Object o : arr) {
                converted.add(toTorch(o));
            }
            return tensorsToTensor(converted);
        }
        if (observation instanceof List) {
            List<?> list = (List<?>) observation;
            List<Object> converted = new ArrayList<>(list.size());
            for (Object o : list) {
                converted.add(toTorch(o));
            }
            return tensorsToTensor(converted);
        }
        throw new IllegalArgumentException("No known conversion for ("
                + observation.getClass().getName() + ") to torch Tensor registered.");
    }

    /**
     * Convert a {@link Tensor} back into the inner environment's action type.
     *
     * @param action the tensor action
     * @return the NumPy-flavoured action
     */
    public Object numpyFromTensor(Tensor action) {
        if (action == null) {
            return null;
        }
        NDArray arr = NP.fromTensor(action);
        if (arr == null) {
            return null;
        }
        switch (arr.dtype) {
            case FLOAT64:
                return arr.asDoubleArray();
            case FLOAT32:
            case FLOAT16:
                return arr.asFloatArray();
            case INT64:
                return arr.asLongArray();
            case INT32:
            case INT16:
            case INT8:
            case UINT8:
            case BOOL:
                return arr.asIntArray();
            default:
                return arr.asDoubleArray();
        }
    }

    /**
     * Convert an info dictionary, converting its array entries into tensors.
     *
     * @param info the info dictionary
     * @return the converted info dictionary
     */
    public Map<String, Object> infoToTorch(Map<String, Object> info) {
        if (info == null) {
            return new LinkedHashMap<>();
        }
        Map<String, Object> out = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : info.entrySet()) {
            Object v = e.getValue();
            if (v == null || v instanceof Number || v instanceof String || v instanceof Boolean) {
                out.put(e.getKey(), v);
            } else {
                out.put(e.getKey(), toTorch(v));
            }
        }
        return out;
    }

    /**
     * Move a tensor to the wrapper's device, if one was requested.
     *
     * @param t the tensor
     * @return the (possibly moved) tensor
     */
    private Tensor moveToDevice(Tensor t) {
        if (t == null || device == null) {
            return t;
        }
        String d = device.toLowerCase();
        if (d.startsWith("cuda")) {
            return t.cuda();
        }
        if (d.startsWith("cpu")) {
            return t.cpu();
        }
        return t;
    }

    /**
     * Stack a collection of tensors into a single tensor.
     *
     * <p>For a {@code Map}, the values are stacked along a new leading axis;
     * for a {@code List}, the same applies.</p>
     *
     * @param values the tensors
     * @return the stacked tensor
     */
    private static Tensor tensorsToTensor(Object values) {
        List<?> list = values instanceof Map ? new ArrayList<>(((Map<?, ?>) values).values()) : (List<?>) values;
        if (list.isEmpty()) {
            return torch.zeros(new long[]{0});
        }
        List<Tensor> tensors = new ArrayList<>(list.size());
        for (Object v : list) {
            tensors.add((Tensor) v);
        }
        return torch.stack(new org.bytedeco.pytorch.TensorVector(tensors.toArray(new Tensor[0])), 0);
    }
}
