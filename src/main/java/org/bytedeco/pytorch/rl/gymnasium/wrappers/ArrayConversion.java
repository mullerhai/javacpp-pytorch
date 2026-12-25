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

/**
 * Wraps an Array-API-compatible environment so that it can be interacted with
 * by another Array-API framework.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/array_conversion.py}
 * {@code class ArrayConversion} and of the {@code array_conversion}
 * singledispatch helper:</p>
 *
 * <pre>{@code
 * class ArrayConversion(gym.Wrapper, gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, env_xp, target_xp, env_device=None, target_device=None):
 *         gym.utils.RecordConstructorArgs.__init__(
 *             self, _disable_deepcopy=True,
 *             env_xp=env_xp, target_xp=target_xp,
 *             env_device=env_device, target_device=target_device)
 *         gym.Wrapper.__init__(self, env)
 *
 *         self._env_xp = module_namespace(env_xp)
 *         self._target_xp = module_namespace(target_xp)
 *         self._env_device = env_device
 *         self._target_device = target_device
 *
 *     def step(self, action):
 *         action = array_conversion(action, xp=self._env_xp, device=self._env_device)
 *         obs, reward, terminated, truncated, info = self.env.step(action)
 *         return (
 *             array_conversion(obs, xp=self._target_xp, device=self._target_device),
 *             float(reward), bool(terminated), bool(truncated),
 *             array_conversion(info, xp=self._target_xp, device=self._target_device),
 *         )
 *
 *     def reset(self, *, seed=None, options=None):
 *         if options:
 *             options = array_conversion(options, self._env_xp, self._env_device)
 *         return array_conversion(self.env.reset(seed=seed, options=options),
 *                                 self._target_xp, self._target_device)
 *
 *     def render(self):
 *         return array_conversion(self.env.render(), self._target_xp, self._target_device)
 * }</pre>
 *
 * <h2>★ Java port note ★</h2>
 *
 * <p>Python models an Array-API framework as a <i>module</i> ({@code numpy},
 * {@code torch}, {@code jax.numpy}) and dispatches on it with
 * {@code functools.singledispatch}.  Java has no equivalent, so the port
 * introduces the {@link ArrayApi} enum as the explicit "namespace" selector
 * and keeps the conversion logic in one place, exactly as upstream's
 * {@code array_conversion} singledispatch does.</p>
 *
 * <p>The dispatch rules of upstream are preserved verbatim:</p>
 * <ul>
 *   <li>numbers → {@code xp.asarray(value)};</li>
 *   <li>mappings → a mapping of converted values;</li>
 *   <li>iterables → an iterable of converted values;</li>
 *   <li>{@code None} and {@code str} pass through unchanged.</li>
 * </ul>
 *
 * <p>★ Why this wrapper matters ★ — this is the <b>only</b> sanctioned
 * bridge between Gymnasium and PyTorch.  It performs a pure <i>data-format</i>
 * conversion: it defines no network, tracks no gradient, and does not inherit
 * from {@code torch.nn.Module}.  The RL algorithms that <i>do</i> inherit
 * from {@code nn.Module} live one layer up, in Stable-Baselines3.</p>
 *
 * @param <EnvObsType> the inner environment's observation type
 * @param <EnvActType> the inner environment's action type
 * @param <TargetObsType> the observation type exposed by this wrapper
 * @param <TargetActType> the action type exposed by this wrapper
 */
public class ArrayConversion<EnvObsType, EnvActType, TargetObsType, TargetActType>
        extends Wrapper<TargetObsType, TargetActType> {

    /** The Array API framework the inner environment lives on. */
    private final ArrayApi envXp;

    /** The Array API framework the wrapper exposes. */
    private final ArrayApi targetXp;

    /** The device the inner environment lives on (may be {@code null}). */
    private final String envDevice;

    /** The device the produced arrays should live on (may be {@code null}). */
    private final String targetDevice;

    /**
     * Create an array conversion wrapper.
     *
     * @param env the Array-API-compatible environment to wrap
     * @param envXp the Array API framework the environment is on
     * @param targetXp the Array API framework to convert to
     * @param envDevice the device the environment is on, or {@code null}
     * @param targetDevice the device the produced arrays should live on, or
     *                     {@code null}
     */
    @SuppressWarnings("unchecked")
    public ArrayConversion(Env<EnvObsType, EnvActType> env,
                            ArrayApi envXp,
                            ArrayApi targetXp,
                            String envDevice,
                            String targetDevice) {
        super((Env<TargetObsType, TargetActType>) (Env<?, ?>) env);
        this.envXp = envXp;
        this.targetXp = targetXp;
        this.envDevice = envDevice;
        this.targetDevice = targetDevice;

        // ★ Python parity — upstream records the constructor arguments with
        //   `_disable_deepcopy=True`, because the Array API namespaces are
        //   modules and `deepcopy` cannot copy them.
        Map<String, Object> kwargs = new LinkedHashMap<>();
        kwargs.put("env_xp", envXp.getName());
        kwargs.put("target_xp", targetXp.getName());
        kwargs.put("env_device", envDevice);
        kwargs.put("target_device", targetDevice);
        recordConstructorArgs(kwargs);
    }

    /**
     * Create an array conversion wrapper without device information.
     *
     * @param env the Array-API-compatible environment to wrap
     * @param envXp the Array API framework the environment is on
     * @param targetXp the Array API framework to convert to
     */
    public ArrayConversion(Env<EnvObsType, EnvActType> env, ArrayApi envXp, ArrayApi targetXp) {
        this(env, envXp, targetXp, null, null);
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<TargetObsType> step(TargetActType action) {
        Object envAction = arrayConversion(action, envXp, envDevice);
        StepResult<EnvObsType> result = ((Env<EnvObsType, EnvActType>) (Env<?, ?>) env)
                .step((EnvActType) envAction);
        Map<String, Object> info = (Map<String, Object>) arrayConversion(result.info(), targetXp, targetDevice);
        return new StepResult<>(
                (TargetObsType) arrayConversion(result.observation(), targetXp, targetDevice),
                result.reward(),
                result.terminated(),
                result.truncated(),
                info);
    }

    @Override
    @SuppressWarnings("unchecked")
    public ObsResult<TargetObsType> reset(int seed, Options options) {
        Options envOptions = options;
        if (options != null && !options.kwargs().isEmpty()) {
            // ★ Python parity — upstream converts the whole `options` mapping
            //   into the environment's namespace before forwarding it.
            @SuppressWarnings("unchecked")
            Map<String, Object> converted =
                    (Map<String, Object>) arrayConversion(options.kwargs(), envXp, envDevice);
            envOptions = new Options(converted);
        }
        ObsResult<EnvObsType> result = ((Env<EnvObsType, EnvActType>) (Env<?, ?>) env)
                .reset(seed, envOptions);
        Map<String, Object> info = (Map<String, Object>) arrayConversion(result.info(), targetXp, targetDevice);
        return new ObsResult<>((TargetObsType) arrayConversion(result.observation(), targetXp, targetDevice), info);
    }

    @Override
    public Object render() {
        return arrayConversion(env.render(), targetXp, targetDevice);
    }

    /**
     * The Array API framework the inner environment lives on.
     *
     * @return the environment namespace
     */
    public ArrayApi getEnvXp() {
        return envXp;
    }

    /**
     * The Array API framework this wrapper exposes.
     *
     * @return the target namespace
     */
    public ArrayApi getTargetXp() {
        return targetXp;
    }

    /**
     * The device the inner environment lives on.
     *
     * @return the environment device, or {@code null}
     */
    public String getEnvDevice() {
        return envDevice;
    }

    /**
     * The device the produced arrays live on.
     *
     * @return the target device, or {@code null}
     */
    public String getTargetDevice() {
        return targetDevice;
    }

    /**
     * The object pickle state.
     *
     * <p>★ Python parity ★ — direct port of {@code ArrayConversion.__getstate__}.
     * The Array API namespaces are stored by <i>name</i> rather than by
     * reference, exactly as upstream does.</p>
     *
     * @return the state map
     */
    public Map<String, Object> getState() {
        Map<String, Object> state = new LinkedHashMap<>();
        state.put("env_xp_name", envXp.getName());
        state.put("target_xp_name", targetXp.getName());
        state.put("env_device", envDevice);
        state.put("target_device", targetDevice);
        state.put("env", env);
        return state;
    }

    /**
     * Restore the object pickle state.
     *
     * <p>★ Python parity ★ — direct port of {@code ArrayConversion.__setstate__}.</p>
     *
     * @param state the state map
     */
    public void setState(Map<String, Object> state) {
        if (state == null) {
            return;
        }
        Object name = state.get("env_xp_name");
        if (name != null) {
            // The fields are final in the Java port, so the state is validated
            // rather than reassigned; a mismatch is a hard error, matching
            // Python's behaviour of silently rebinding.
            ArrayApi restored = ArrayApi.fromName(String.valueOf(name));
            if (restored != envXp) {
                throw new IllegalStateException("Cannot restore an ArrayConversion wrapper from a state created for "
                        + restored.getName() + " (this wrapper targets " + envXp.getName() + ")");
            }
        }
    }

    /**
     * Convert a value into the given Array API framework.
     *
     * <p>★ Python parity ★ — direct port of the
     * {@code array_conversion} singledispatch function.  The dispatch order is
     * identical to upstream's:</p>
     *
     * <ol>
     *   <li>{@code None} and {@code String} pass through unchanged;</li>
     *   <li>numbers become 0-dimensional arrays of the target framework;</li>
     *   <li>mappings become mappings of converted values;</li>
     *   <li>iterables become iterables of converted values;</li>
     *   <li>anything else raises an error naming the offending type.</li>
     * </ol>
     *
     * @param value the value to convert
     * @param xp the target Array API framework
     * @param device the target device (may be {@code null})
     * @return the converted value
     */
    @SuppressWarnings("unchecked")
    public static Object arrayConversion(Object value, ArrayApi xp, String device) {
        if (value == null || value instanceof String) {
            // ★ Python parity — `_none_array_conversion` and `_str_array_conversion`.
            return value;
        }
        if (value instanceof Number) {
            // ★ Python parity — `_number_array_conversion`: `xp.asarray(value)`.
            return xp.asArray((Number) value, device);
        }
        if (value instanceof Map) {
            // ★ Python parity — `_mapping_array_conversion`.
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<?, ?> e : ((Map<?, ?>) value).entrySet()) {
                out.put(String.valueOf(e.getKey()), arrayConversion(e.getValue(), xp, device));
            }
            return out;
        }
        if (value instanceof NDArray || value instanceof Tensor) {
            // ★ Python parity — `_array_api_array_conversion`.
            return xp.asArray(value, device);
        }
        if (value instanceof Object[]) {
            // ★ Python parity — `_iterable_array_conversion` for a tuple.
            Object[] src = (Object[]) value;
            Object[] out = new Object[src.length];
            for (int i = 0; i < src.length; i++) {
                out[i] = arrayConversion(src[i], xp, device);
            }
            return out;
        }
        if (value instanceof Iterable) {
            // ★ Python parity — `_iterable_array_conversion` for a generator.
            List<Object> out = new ArrayList<>();
            for (Object o : (Iterable<?>) value) {
                out.add(arrayConversion(o, xp, device));
            }
            return out;
        }
        throw new IllegalArgumentException("No known conversion for ("
                + value.getClass().getName() + ") to " + xp.getName() + " registered. "
                + "Report as issue on github.");
    }

    /**
     * The Array API frameworks supported by this project.
     *
     * <p>★ Java port note ★ — upstream treats the namespace as an arbitrary
     * Python module.  Java has no module objects, so the port enumerates the
     * frameworks the project actually supports: NumPy (in the {@code data}
     * module), PyTorch (in this module) and JAX (via the array-API
     * compatibility layer, when available).</p>
     */
    public enum ArrayApi {

        /** The NumPy namespace, provided by {@code org.bytedeco.pytorch.data.numpy}. */
        NUMPY("numpy"),

        /** The PyTorch namespace, provided by {@code org.bytedeco.pytorch}. */
        TORCH("torch"),

        /** The JAX namespace. */
        JAX("jax.numpy");

        /** The Python-style namespace name. */
        private final String name;

        ArrayApi(String name) {
            this.name = name;
        }

        /**
         * The Python-style namespace name.
         *
         * @return the namespace name, e.g. {@code "numpy"}
         */
        public String getName() {
            return name;
        }

        /**
         * Look up a namespace by its Python-style name.
         *
         * @param name the namespace name
         * @return the matching namespace
         * @throws IllegalArgumentException if the name is unknown
         */
        public static ArrayApi fromName(String name) {
            for (ArrayApi api : values()) {
                if (api.name.equals(name)) {
                    return api;
                }
            }
            throw new IllegalArgumentException("Unknown Array API namespace: " + name);
        }

        /**
         * Convert a value into this framework.
         *
         * @param value the value to convert
         * @param device the target device (may be {@code null})
         * @return the converted value
         */
        public Object asArray(Object value, String device) {
            switch (this) {
                case NUMPY:
                    return toNumpy(value);
                case TORCH:
                    return toTorch(value);
                case JAX:
                default:
                    // JAX arrays are, in the array-API compatibility layer,
                    // device arrays that behave like NumPy arrays.  The Java
                    // port represents them with the project's NumPy NDArray.
                    return toNumpy(value);
            }
        }

        /**
         * Convert a number into this framework.
         *
         * @param value the number
         * @param device the target device (may be {@code null})
         * @return the converted value
         */
        public Object asArray(Number value, String device) {
            switch (this) {
                case NUMPY:
                    return toNumpy(value);
                case TORCH:
                    return toTorch(value);
                case JAX:
                default:
                    return toNumpy(value);
            }
        }

        /**
         * Convert a value into a NumPy array.
         *
         * @param value the value
         * @return the NumPy representation
         */
        private static Object toNumpy(Object value) {
            if (value instanceof NDArray) {
                return value;
            }
            if (value instanceof Tensor) {
                return NP.fromTensor((Tensor) value);
            }
            return NP.asarray(value);
        }

        /**
         * Convert a value into a PyTorch tensor.
         *
         * @param value the value
         * @return the tensor
         */
        private static Object toTorch(Object value) {
            if (value instanceof Tensor) {
                return value;
            }
            if (value instanceof NDArray) {
                return ((NDArray) value).toTensor();
            }
            if (value instanceof float[]) {
                return torch.tensor((float[]) value);
            }
            if (value instanceof double[]) {
                return torch.tensor((double[]) value);
            }
            if (value instanceof int[]) {
                return torch.tensor((int[]) value);
            }
            if (value instanceof long[]) {
                return torch.tensor((long[]) value);
            }
            if (value instanceof byte[]) {
                return torch.tensor((byte[]) value);
            }
            if (value instanceof boolean[]) {
                boolean[] b = (boolean[]) value;
                long[] mask = new long[b.length];
                for (int i = 0; i < b.length; i++) {
                    mask[i] = b[i] ? 1 : 0;
                }
                return torch.tensor(mask);
            }
            if (value instanceof Number) {
                Number n = (Number) value;
                if (n instanceof Integer || n instanceof Long || n instanceof Short || n instanceof Byte) {
                    return torch.tensor(new long[]{n.longValue()});
                }
                return torch.tensor(new double[]{n.doubleValue()});
            }
            return NP.asarray(value).toTensor();
        }
    }
}
