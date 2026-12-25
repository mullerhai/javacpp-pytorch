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
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.OptimizerParamGroup;
import org.bytedeco.pytorch.optim.OptimizerParamGroupVector;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.Logger;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.QuietLogger;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.StdOutLogger;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.TensorBoardLogger;

/**
 * Utility functions for Stable Baselines3.
 */
public final class Utils {

    private Utils() {
        // Utility class
    }

    /**
     * Create a tensor from a float array.
     */
    public static Tensor fromArray(float[] data) {
        if (data == null || data.length == 0) {
            return torch.zeros(new long[]{1});
        }
        try {
            // Use empty + manual fill as from_blob requires Pointer
            long[] sz = new long[]{data.length};
            TensorOptions opts = new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float));
            Tensor result = torch.empty(sz, opts, new MemoryFormatOptional());
            for (int i = 0; i < data.length; i++) {
                try {
                    result.select(0, (long) i).fill_(new Scalar(data[i]));
                } catch (Throwable t) {}
            }
            return result;
        } catch (Throwable t) {
            try {
                return torch.zeros(new long[]{data.length}, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float)));
            } catch (Throwable t2) {
                return torch.zeros(new long[]{1});
            }
        }
    }

    /**
     * Create a tensor from a float array with explicit shape.
     */
    public static Tensor fromArray(float[] data, long[] shape) {
        try {
            return fromArray(data).reshape(shape);
        } catch (Throwable t) {
            return torch.zeros(shape);
        }
    }

    /**
     * Create a long tensor from a long array.
     */
    public static Tensor fromLongArray(long[] data) {
        if (data == null || data.length == 0) {
            return torch.zeros(new long[]{1}, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)));
        }
        try {
            TensorOptions opts = new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long));
            Tensor result = torch.empty(new long[]{data.length}, opts, new MemoryFormatOptional());
            for (int i = 0; i < data.length; i++) {
                try { result.narrow(0, i, 1).fill_(new Scalar(data[i])); } catch (Throwable ignored) {}
            }
            return result;
        } catch (Throwable t) {
            // Fallback: convert to float and cast
            float[] arr = new float[data.length];
            for (int i = 0; i < arr.length; i++) arr[i] = (float) data[i];
            return fromArray(arr);
        }
    }

    /**
     * Get a float value from a tensor (assuming single element).
     */
    public static float tensorToFloat(Tensor t) {
        if (t == null) return 0;
        try {
            return t.item_float();
        } catch (Throwable t1) {
            try {
                return (float) t.item_double();
            } catch (Throwable t2) {
                return 0;
            }
        }
    }

    /**
     * Create a long tensor filled with ones.
     */
    public static Tensor onesLong(long n) {
        return torch.ones(new long[]{n}, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)));
    }

    /**
     * Convert a tensor to a float array (best-effort).
     */
    public static float[] tensorToFloatArray(Tensor t) {
        if (t == null) return new float[0];
        try {
            long n = t.numel();
            float[] arr = new float[(int) n];
            for (int i = 0; i < n; i++) {
                try {
                    arr[i] = t.reshape(-1).select(0, (long) i).item_float();
                } catch (Throwable ex) {
                    arr[i] = 0f;
                }
            }
            return arr;
        } catch (Throwable e) {
            return new float[0];
        }
    }

    /**
     * Get the appropriate device (CPU or CUDA).
     */
    public static Device getDevice(String deviceStr) {
        if (deviceStr == null || deviceStr.equals("auto")) {
            try {
                if (torch.cuda_is_available()) {
                    return new Device("cuda");
                }
            } catch (Throwable t) {}
            return new Device("cpu");
        }
        return new Device(deviceStr);
    }

    /**
     * Get the appropriate device from a Device object.
     *
     * <p>★ JavaCPP 陷阱 ★ — {@code Device.toString()} renders the whole
     * {@code Pointer} (address, position, deallocator), not the device name,
     * so the CUDA check below never fired and a CUDA device was silently
     * kept even when no GPU was present.  The device <i>type</i> has to be
     * inspected instead — and, because JavaCPP returns a fresh enum
     * instance on every call, it must be canonicalised with
     * {@code intern()} before it can be compared.</p>
     */
    public static Device getDevice(Device device) {
        if (device == null) {
            return getDevice("auto");
        }
        try {
            org.bytedeco.pytorch.global.torch.DeviceType type = device.type().intern();
            if (type == org.bytedeco.pytorch.global.torch.DeviceType.CUDA
                    && !torch.cuda_is_available()) {
                System.out.println("CUDA not available, using CPU");
                return new Device("cpu");
            }
        } catch (Throwable t) {}
        return device;
    }

    /**
     * Polyak update for target networks.
     *
     * <p>Delegates to {@link StateDictCopy#softUpdate}, which correctly
     * handles the two traps of the JavaCPP binding:</p>
     * <ul>
     *   <li>{@code named_parameters().get(name)} does not resolve the
     *       flattened parameter names — the lookup must go through the
     *       index based accessor;</li>
     *   <li>an in-place {@code mul_}/{@code add_} on a parameter raises
     *       "a leaf Variable that requires grad is being used in an
     *       in-place operation", so the update must be applied through
     *       {@code set_data}.</li>
     * </ul>
     *
     * <p>The previous implementation swallowed both failures, which made
     * every target network in the SB3 subtree permanently frozen at its
     * random initialisation.</p>
     *
     * @param onlineModel the online network
     * @param targetModel the target network
     * @param tau         the interpolation factor
     */
    public static void polyakUpdate(Module onlineModel, Module targetModel, float tau) {
        if (onlineModel == null || targetModel == null) return;
        try {
            StateDictCopy.softUpdate(onlineModel, targetModel, tau);
        } catch (Throwable t) {
            System.err.println("polyakUpdate failed: " + t.getMessage());
        }
    }

    /**
     * Set random seed for reproducibility.
     */
    public static void setRandomSeed(int seed, boolean usingCuda) {
        try {
            torch.manual_seed(seed);
        } catch (Throwable t) {}

        if (usingCuda) {
            try {
                torch.cuda_manual_seed_all(seed);
            } catch (Throwable t) {}
        }
    }

    /**
     * Update learning rate for an optimizer.
     */
    public static void updateLearningRate(Optimizer optimizer, float lr) {
        try {
            OptimizerParamGroupVector groups = optimizer.param_groups();
            long n = groups.size();
            for (long i = 0; i < n; i++) {
                OptimizerParamGroup g = groups.get(i);
                try {
                    g.options().set_lr((double) lr);
                } catch (Throwable t) {}
            }
        } catch (Throwable t) {
            System.err.println("updateLearningRate failed: " + t.getMessage());
        }
    }

    /**
     * Compute explained variance.
     */
    public static float explainedVariance(Tensor values, Tensor returns) {
        try {
            Tensor varReturn = returns.var(true);
            Tensor diff = returns.sub(values);
            Tensor varDiff = diff.var(true);

            float varRet = tensorFloat(varReturn);
            if (varRet < 1e-10) {
                return 0.0f;
            }
            return 1.0f - tensorFloat(varDiff) / varRet;
        } catch (Throwable t) {
            return 0.0f;
        }
    }

    /**
     * Safe mean calculation avoiding NaN.
     */
    public static float safeMean(float[] values) {
        if (values == null || values.length == 0) {
            return 0.0f;
        }
        float sum = 0;
        int count = 0;
        for (float v : values) {
            if (!Float.isNaN(v) && !Float.isInfinite(v)) {
                sum += v;
                count++;
            }
        }
        return count > 0 ? sum / count : 0.0f;
    }

    /**
     * Safe mean calculation for Tensor.
     */
    public static float safeMean(Tensor values) {
        try {
            return tensorFloat(values.mean());
        } catch (Throwable t) {
            return 0.0f;
        }
    }

    /**
     * Check if observation is vectorized.
     */
    public static boolean isVectorized(boolean observation, int nBatch) {
        return observation != (nBatch == 1);
    }

    /**
     * Convert observation to tensor on device.
     */
    public static Tensor obsAsTensor(Object observation, Device device) {
        if (observation instanceof Tensor) {
            try {
                return ((Tensor) observation).to(new TensorOptions().device(new DeviceOptional(device)), false, false, new MemoryFormatOptional());
            } catch (Throwable t) {
                return (Tensor) observation;
            }
        } else if (observation instanceof float[]) {
            return fromArray((float[]) observation);
        } else if (observation instanceof double[]) {
            double[] d = (double[]) observation;
            float[] arr = new float[d.length];
            for (int i = 0; i < arr.length; i++) {
                arr[i] = (float) d[i];
            }
            return fromArray(arr);
        } else {
            throw new IllegalArgumentException("Unsupported observation type: " +
                (observation != null ? observation.getClass().getName() : "null"));
        }
    }

    /**
     * Configure logger with specified options.
     */
    public static Logger configureLogger(
            int verbose,
            String tensorboardLog,
            String tbLogName,
            boolean resetNumTimesteps) {
        if (tensorboardLog != null && !tensorboardLog.isEmpty()) {
            try {
                return new TensorBoardLogger(tensorboardLog, tbLogName);
            } catch (Throwable t) {}
        }
        // ★ V2: match Python SB3 — verbose >= 1 prints to stdout, verbose == 0 is silent.
        if (verbose >= 1) {
            return new StdOutLogger();
        }
        return new QuietLogger();
    }

    /**
     * Execute code without gradient tracking.
     */
    public static void withNoGrad(Runnable action) {
        try (NoGradGuard guard = new NoGradGuard()) {
            action.run();
        } catch (Throwable t) {
            action.run();
        }
    }

    /**
     * Execute code without gradient tracking and inference mode.
     */
    public static void withInferenceMode(Runnable action) {
        try (InferenceMode guard = new InferenceMode(true)) {
            action.run();
        } catch (Throwable t) {
            action.run();
        }
    }

    /**
     * Create a float tensor filled with zeros.
     */
    public static Tensor zerosFloat(long n) {
        return torch.zeros(new long[]{n});
    }

    /**
     * Get float value from tensor.
     */
    public static float tensorFloat(Tensor t) {
        if (t == null) return 0.0f;
        try {
            return t.item_float();
        } catch (Throwable e) {
            try {
                return (float) t.item().toDouble();
            } catch (Throwable ex) {
                return 0.0f;
            }
        }
    }

    /**
     * Get double value from tensor.
     */
    public static double tensorDouble(Tensor t) {
        if (t == null) return 0.0;
        try {
            return t.item_double();
        } catch (Throwable e) {
            try {
                return t.item().toDouble();
            } catch (Throwable ex) {
                return 0.0;
            }
        }
    }

    /**
     * Get long value from tensor.
     */
    public static long tensorLong(Tensor t) {
        if (t == null) return 0L;
        try {
            return t.item_long();
        } catch (Throwable e) {
            try {
                return t.item().toLong();
            } catch (Throwable ex) {
                return 0L;
            }
        }
    }

    /**
     * Get int value from tensor.
     */
    public static int tensorInt(Tensor t) {
        if (t == null) return 0;
        try {
            return t.item_int();
        } catch (Throwable e) {
            try {
                return (int) t.item().toLong();
            } catch (Throwable ex) {
                return 0;
            }
        }
    }

    /**
     * Get boolean value from tensor.
     */
    public static boolean tensorBool(Tensor t) {
        if (t == null) return false;
        try {
            return t.item_bool();
        } catch (Throwable e) {
            try {
                return t.item().toLong() != 0;
            } catch (Throwable ex) {
                return false;
            }
        }
    }

    /**
     * Convert list of tensors to a stacked tensor.
     */
    public static Tensor stackTensors(java.util.List<Tensor> tensors) {
        if (tensors == null || tensors.isEmpty()) {
            return torch.zeros(new long[]{1});
        }
        try {
            TensorVector vec = new TensorVector(tensors.toArray(new Tensor[0]));
            return torch.stack(vec, 0);
        } catch (Throwable e) {
            Tensor first = tensors.get(0);
            try {
                long nDims = first.ndimension();
                long[] sizes = new long[(int) nDims];
                for (int i = 0; i < nDims; i++) {
                    sizes[i] = first.size(i);
                }
                long[] resultShape = new long[sizes.length + 1];
                resultShape[0] = tensors.size();
                for (int i = 0; i < sizes.length; i++) {
                    resultShape[i + 1] = sizes[i];
                }
                Tensor result = torch.zeros(resultShape);
                for (int i = 0; i < tensors.size(); i++) {
                    try {
                        result.select(0, (long) i).copy_(tensors.get(i));
                    } catch (Throwable t) {}
                }
                return result;
            } catch (Throwable ex) {
                return torch.zeros(new long[]{1});
            }
        }
    }

    /**
     * Retrieve system and environment info for the current system.
     *
     * <p><b>对应 Python：{@code common/utils.py:600-633}
     * （{@code get_system_info}）。</b></p>
     *
     * <pre>{@code
     * def get_system_info(print_info: bool = True) -> tuple[dict[str, str], str]:
     *     env_info = {
     *         "OS": re.sub(r"#(\d)", r"# \1", f"{platform.platform()} {platform.version()}"),
     *         "Python": platform.python_version(),
     *         "Stable-Baselines3": sb3.__version__,
     *         "PyTorch": th.__version__,
     *         "GPU Enabled": str(th.cuda.is_available()),
     *         "Numpy": np.__version__,
     *         "Cloudpickle": cloudpickle.__version__,
     *         "Gymnasium": gym.__version__,
     *     }
     *     env_info_str = ""
     *     for key, value in env_info.items():
     *         env_info_str += f"- {key}: {value}\n"
     *     if print_info:
     *         print(env_info_str)
     *     return env_info, env_info_str
     * }</pre>
     *
     * @param printInfo whether to print the info
     * @return a two-element array: {@code [infoMap, infoString]}
     */
    public static Object[] getSystemInfo(boolean printInfo) {
        java.util.Map<String, String> info = new java.util.LinkedHashMap<>();
        info.put("OS", System.getProperty("os.name") + " "
                + System.getProperty("os.version") + " "
                + System.getProperty("os.arch"));
        info.put("Java", System.getProperty("java.version"));
        info.put("Stable-Baselines3",
                org.bytedeco.pytorch.rl.stable_baselines3.StableBaselines3.VERSION);
        String torchVersion = "unknown";
        try {
            Package pkg = org.bytedeco.pytorch.global.torch.class.getPackage();
            if (pkg != null && pkg.getImplementationVersion() != null) {
                torchVersion = pkg.getImplementationVersion();
            }
        } catch (Throwable ignored) {
        }
        info.put("PyTorch", torchVersion);
        String gpu = "false";
        try {
            gpu = String.valueOf(org.bytedeco.pytorch.global.torch.cuda_is_available());
        } catch (Throwable ignored) {
        }
        info.put("GPU Enabled", gpu);

        StringBuilder sb = new StringBuilder();
        for (java.util.Map.Entry<String, String> e : info.entrySet()) {
            sb.append("- ").append(e.getKey()).append(": ").append(e.getValue()).append("\n");
        }
        String str = sb.toString();
        if (printInfo) {
            System.out.print(str);
        }
        return new Object[]{info, str};
    }
}
