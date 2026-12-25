/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided by the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.amp;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.DeviceType;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Automatic Mixed Precision (autocast) context for PyTorch.
 *
 * <p>Drives the <b>native</b> {@code at::autocast} state machine, so operators
 * inside the context automatically run in the requested precision — exactly like
 * Python's {@code torch.autocast(device_type="cuda", dtype=torch.float16)}.
 *
 * <p>The native autocast bindings were already generated
 * ({@code torch.java:70403-70413}) but were never used, which meant the
 * previous implementation only offered a manual {@code tensor.to(dtype)} helper
 * and produced <b>no</b> precision change inside a forward pass.
 *
 * <h2>Lifecycle</h2>
 * <ul>
 *   <li>Entering saves the previous {@code enabled} flag and {@code dtype} for
 *       the device type, then enables autocast and sets the dtype.</li>
 *   <li>Exiting restores the saved state (strict LIFO). The restore happens
 *       even when the body threw, via try-with-resources semantics.</li>
 *   <li>Nesting is supported: each context restores exactly what it saved.</li>
 * </ul>
 *
 * <h2>Device types</h2>
 * Python's {@code torch.autocast} is keyed by device type. This class keys the
 * native state by the device type of the context's device, so a CUDA context
 * and a CPU context can be active independently.
 *
 * <pre>{@code
 * try (AutocastContext ctx = AutocastContext.cudaFp16()) {
 *     // Operators inside now automatically use FP16 on CUDA
 *     Tensor out = model.forward(input);
 * }
 * // native autocast state restored
 * }</pre>
 */
public class AutocastContext implements AutoCloseable {

    /**
     * Disabled context singleton.
     *
     * <p>Entering it is a no-op and it never touches the native autocast state.
     */
    public static final AutocastContext DISABLED = new AutocastContext(null, null, null, null, true);

    // ── Native autocast state snapshot (restored on close) ────────────────
    private final DeviceType deviceType;
    private final boolean previousEnabled;
    private final ScalarType previousDtype;
    private final boolean nativeStateCaptured;

    private final AmpManager manager;
    private final Device device;
    private final AmpPrecision forwardPrecision;
    private final AmpPrecision backwardPrecision;
    private final boolean disabled;

    private volatile boolean closed;

    public AutocastContext(AmpManager manager, Device device,
                           AmpPrecision forwardPrecision, AmpPrecision backwardPrecision) {
        this(manager, device, forwardPrecision, backwardPrecision, false);
    }

    private AutocastContext(AmpManager manager, Device device,
                            AmpPrecision forwardPrecision, AmpPrecision backwardPrecision,
                            boolean disabled) {
        this.manager = manager;
        this.device = device;
        this.forwardPrecision = forwardPrecision;
        this.backwardPrecision = backwardPrecision;
        this.disabled = disabled;

        if (disabled) {
            this.deviceType = null;
            this.previousEnabled = false;
            this.previousDtype = null;
            this.nativeStateCaptured = false;
            return;
        }

        this.deviceType = resolveDeviceType(device);
        // Capture the previous native state so that close() can restore it.
        boolean prevEnabled = false;
        ScalarType prevDtype = null;
        boolean captured = false;
        try {
            prevEnabled = torch.is_autocast_enabled(this.deviceType);
            prevDtype = torch.get_autocast_dtype(this.deviceType);
            captured = true;
        } catch (Throwable ignored) {
            // Native autocast unavailable on this build — degrade to the
            // manual-cast-only behaviour rather than failing construction.
        }
        this.previousEnabled = prevEnabled;
        this.previousDtype = prevDtype;
        this.nativeStateCaptured = captured;

        if (captured) {
            try {
                torch.set_autocast_enabled(this.deviceType, true);
                torch.set_autocast_dtype(this.deviceType, toScalarType(forwardPrecision));
                torch.increment_nesting();
            } catch (Throwable ignored) {
                // Best effort: the manual cast helpers still work.
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Factories
    // ═════════════════════════════════════════════════════════════════════════

    /** Create an autocast context for a specific device and precision. */
    public static AutocastContext create(Device device, AmpPrecision precision) {
        return new AutocastContext(null, device, precision, precision, false);
    }

    /**
     * Create an autocast context for a specific device type and precision.
     *
     * <p>Named differently from {@link #create(Device, AmpPrecision)} so that
     * {@code create(null, precision)} remains unambiguous.</p>
     */
    public static AutocastContext createForType(DeviceType deviceType, AmpPrecision precision) {
        return new AutocastContext(null, new Device(deviceType, (byte) 0), precision, precision, false);
    }

    /**
     * Create a disabled autocast context.
     *
     * <p>Equivalent to Python's {@code torch.autocast(enabled=False)}: the
     * native autocast state is left untouched.</p>
     */
    public static AutocastContext disabled() {
        return DISABLED;
    }

    /** Create an autocast context for CUDA with FP16. */
    public static AutocastContext cudaFp16() {
        return new AutocastContext(null, new Device(DeviceType.CUDA, (byte) 0),
                AmpPrecision.FP16, AmpPrecision.FP16, false);
    }

    /** Create an autocast context for CUDA with BF16. */
    public static AutocastContext cudaBf16() {
        return new AutocastContext(null, new Device(DeviceType.CUDA, (byte) 0),
                AmpPrecision.BF16, AmpPrecision.BF16, false);
    }

    /** Create an autocast context for CUDA with FP8 E4M3/E5M2. */
    public static AutocastContext cudaFp8() {
        return new AutocastContext(null, new Device(DeviceType.CUDA, (byte) 0),
                AmpPrecision.FP8_E4M3, AmpPrecision.FP8_E5M2, false);
    }

    /** Create an autocast context for CPU with BF16 (the usual CPU default). */
    public static AutocastContext cpuBf16() {
        return new AutocastContext(null, new Device(DeviceType.CPU),
                AmpPrecision.BF16, AmpPrecision.BF16, false);
    }

    /** Create an autocast context for CPU with FP16. */
    public static AutocastContext cpuFp16() {
        return new AutocastContext(null, new Device(DeviceType.CPU),
                AmpPrecision.FP16, AmpPrecision.FP16, false);
    }

    /** Create an autocast context for MPS with FP16. */
    public static AutocastContext mpsFp16() {
        return new AutocastContext(null, new Device(DeviceType.MPS),
                AmpPrecision.FP16, AmpPrecision.FP16, false);
    }

    /**
     * Create an autocast context for MPS with BF16.
     *
     * <p>BF16 is the recommended precision on Apple Silicon: it has the same
     * exponent range as FP32, so it does not need loss scaling, and every
     * Apple GPU supports the native BF16 matrix kernels.</p>
     */
    public static AutocastContext mpsBf16() {
        return new AutocastContext(null, new Device(DeviceType.MPS),
                AmpPrecision.BF16, AmpPrecision.BF16, false);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // State inspection
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Whether the <b>native</b> autocast is currently enabled for a device type.
     *
     * <p>Mirrors Python's {@code torch.is_autocast_enabled(device_type)}.</p>
     */
    public static boolean isAutocastEnabled(DeviceType deviceType) {
        try {
            return torch.is_autocast_enabled(deviceType);
        } catch (Throwable t) {
            return false;
        }
    }

    /**
     * The native autocast dtype currently configured for a device type.
     *
     * <p>Mirrors Python's {@code torch.get_autocast_dtype(device_type)}.</p>
     *
     * <p><b>Note</b>: the returned {@link ScalarType} is a JavaCPP-mapped
     * constant whose identity does <b>not</b> match the compile-time enum
     * constants (it may carry {@code name == null}). Use
     * {@link org.bytedeco.pytorch.global.torch.ScalarType#intern()} — or
     * compare the {@code toString()} values — to compare reliably.</p>
     */
    public static ScalarType getAutocastDtype(DeviceType deviceType) {
        try {
            return torch.get_autocast_dtype(deviceType);
        } catch (Throwable t) {
            return ScalarType.Float;
        }
    }

    /**
     * The canonical enum constant for a native autocast dtype.
     *
     * <p>JavaCPP maps native enums to synthetic Java constants that are not
     * reference-equal to the declared ones; this helper resolves them so that
     * {@code ==} comparisons behave as expected.</p>
     */
    public static ScalarType canonicalDtype(ScalarType dtype) {
        return dtype == null ? ScalarType.Float : dtype.intern();
    }

    /** Whether this context is a no-op. */
    public boolean isDisabled() {
        return disabled;
    }

    public Device device() {
        return device;
    }

    /** The device type this context configures. */
    public DeviceType deviceType() {
        return deviceType;
    }

    public AmpPrecision forwardPrecision() {
        return forwardPrecision;
    }

    public AmpPrecision backwardPrecision() {
        return backwardPrecision;
    }

    public AmpManager manager() {
        return manager;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Manual cast helpers (still useful for explicit conversions)
    // ═════════════════════════════════════════════════════════════════════════

    /** Cast a tensor to the forward precision. */
    public Tensor cast(Tensor input) {
        return castTo(input, toScalarType(forwardPrecision));
    }

    /** Cast a tensor to the backward precision. */
    public Tensor castBackward(Tensor input) {
        return castTo(input, toScalarType(backwardPrecision));
    }

    /** Cast a tensor to FP32. */
    public Tensor castFp32(Tensor input) {
        return castTo(input, ScalarType.Float);
    }

    /** Cast a tensor to FP16. */
    public Tensor castFp16(Tensor input) {
        return castTo(input, ScalarType.Half);
    }

    /** Cast a tensor to BF16. */
    public Tensor castBf16(Tensor input) {
        return castTo(input, ScalarType.BFloat16);
    }

    private static Tensor castTo(Tensor input, ScalarType target) {
        if (input == null || !input.defined()) {
            return input;
        }
        // JavaCPP maps native enums to synthetic constants that are not
        // reference-equal to the declared ones — compare the interned values.
        if (input.scalar_type().intern() == target.intern()) {
            return input;
        }
        return input.to(target);
    }

    /**
     * Get the target scalar type for a precision.
     */
    public static ScalarType toScalarType(AmpPrecision precision) {
        if (precision == null) {
            return ScalarType.Float;
        }
        switch (precision) {
            case FP16: return ScalarType.Half;
            case BF16: return ScalarType.BFloat16;
            case FP32: return ScalarType.Float;
            case FP64: return ScalarType.Double;
            case FP8_E4M3: return ScalarType.Float8_e4m3fn;
            case FP8_E5M2: return ScalarType.Float8_e5m2;
            case INT8: return ScalarType.QInt8;
            case INT4: return ScalarType.Char;
            default: return ScalarType.Float;
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Op classification (PyTorch autocast op lists)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Check if an operation runs in full precision under autocast.
     *
     * <p>Mirrors the {@code fp32} list of {@code torch.amp.autocast_mode}:</p>
     */
    public static boolean isFp32Operation(String opName) {
        if (opName == null) {
            return false;
        }
        String lower = opName.toLowerCase();
        return lower.contains("layer_norm")
                || lower.contains("layernorm")
                || lower.contains("softmax")
                || lower.contains("loss")
                || lower.contains("cross_entropy")
                || lower.contains("nll_loss")
                || lower.contains("batch_norm")
                || lower.contains("rms_norm")
                || lower.contains("group_norm")
                || lower.contains("instance_norm")
                || lower.contains("log_softmax")
                || lower.contains("cumsum")
                || lower.contains("prod")
                || lower.contains("pow")
                || lower.contains("norm")
                || lower.contains("cosine_similarity")
                || lower.contains("slogdet")
                || lower.contains("solve");
    }

    /**
     * Check if an operation runs in reduced precision under autocast.
     *
     * <p>Mirrors the {@code lower_precision_fp} list of
     * {@code torch.amp.autocast_mode}:</p>
     */
    public static boolean isReducedPrecisionOperation(String opName) {
        if (opName == null) {
            return false;
        }
        String lower = opName.toLowerCase();
        return lower.contains("linear")
                || lower.contains("conv")
                || lower.contains("matmul")
                || lower.contains("bmm")
                || lower.contains("addmm")
                || lower.contains("mm")
                || lower.contains("einsum")
                || lower.contains("scaled_dot_product")
                || lower.contains("baddbmm")
                || lower.contains("addbmm");
    }

    /**
     * Check if an operation runs in a wide (FP32-ish) precision under autocast.
     *
     * <p>Mirrors the {@code fp32_cast_policy} list.</p>
     */
    public static boolean isFp32CastPolicyOperation(String opName) {
        if (opName == null) {
            return false;
        }
        String lower = opName.toLowerCase();
        return lower.contains("softmax")
                || lower.contains("log_softmax")
                || lower.contains("layer_norm")
                || lower.contains("group_norm");
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Lifecycle
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Restore the native autocast state.
     *
     * <p>Safe to call more than once. Never closes tensors owned by the
     * caller.</p>
     */
    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;

        if (disabled || !nativeStateCaptured || deviceType == null) {
            return;
        }
        try {
            try {
                torch.decrement_nesting();
            } catch (Throwable ignored) {
            }
            torch.set_autocast_enabled(deviceType, previousEnabled);
            if (previousDtype != null) {
                torch.set_autocast_dtype(deviceType, previousDtype);
            }
        } catch (Throwable ignored) {
            // Best effort restoration.
        }
    }

    public boolean isClosed() {
        return closed;
    }

    /**
     * Resolve the device type of a device, defaulting to CPU.
     */
    private static DeviceType resolveDeviceType(Device device) {
        if (device == null) {
            return DeviceType.CPU;
        }
        try {
            return device.type();
        } catch (Throwable t) {
            return DeviceType.CPU;
        }
    }
}
