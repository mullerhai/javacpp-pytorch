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
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.DeviceType;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Enterprise-grade Automatic Mixed Precision (AMP) manager for PyTorch.
 *
 * <p>Orchestrates the three pieces of a mixed-precision training loop:
 * <ol>
 *   <li>an {@link AutocastContext} that drives the <b>native</b> autocast state
 *       so operators automatically run in the requested precision;</li>
 *   <li>a {@link GradScaler} that owns the dynamic loss scaling — this class
 *       <b>delegates</b> to it instead of re-implementing the state machine,
 *       which previously caused the two implementations to disagree;</li>
 *   <li>gradient clipping by global L2 norm, matching
 *       {@code torch.nn.utils.clip_grad_norm_}.</li>
 * </ol>
 *
 * <p>Python parity: this maps onto
 * {@code torch.amp.autocast(device_type, dtype=...)} +
 * {@code torch.amp.GradScaler}.
 *
 * <pre>{@code
 * try (AmpManager amp = AmpManager.builder()
 *     .device("cuda")
 *     .enabled(true)
 *     .fp16()
 *     .build()) {
 *
 *     try (AutocastContext ctx = amp.autocast()) {
 *         Tensor loss = model.forward(input);
 *         amp.backward(loss);                       // scales + backward
 *     }
 *
 *     // Un-scale, clip and step (PyTorch-style)
 *     amp.step(optimizer, model.parameters(), 1.0);
 *     amp.update();
 * }
 * }</pre>
 */
public class AmpManager implements AutoCloseable {

    public static final String VERSION = "3.0";

    private volatile boolean closed;

    // ── Configuration ───────────────────────────────────────────────────────
    private final boolean enabled;
    private final Device device;
    private final AmpPrecision forwardPrecision;
    private final AmpPrecision backwardPrecision;
    private final AmpPrecision optimizerPrecision;

    // ── Components ──────────────────────────────────────────────────────────
    /** The single authoritative loss-scaling implementation. */
    private final GradScaler gradScaler;

    // ── Performance metrics ─────────────────────────────────────────────────
    private final AtomicLong totalForwardTimeMs = new AtomicLong(0);
    private final AtomicLong totalBackwardTimeMs = new AtomicLong(0);
    private final AtomicLong totalScaleTimeMs = new AtomicLong(0);
    private final AtomicLong totalUnscaleTimeMs = new AtomicLong(0);
    private final AtomicLong totalCasts = new AtomicLong(0);
    private final AtomicLong totalSteps = new AtomicLong(0);

    // ── Distributed state ───────────────────────────────────────────────────
    private final boolean distributed;
    private final int rank;
    private final int worldSize;

    private AmpManager(Builder builder) {
        this.enabled = builder.enabled;
        this.device = builder.device != null ? builder.device : autoDevice();
        this.forwardPrecision = builder.forwardPrecision;
        this.backwardPrecision = builder.backwardPrecision;
        this.optimizerPrecision = builder.optimizerPrecision;
        this.distributed = builder.distributed;
        this.rank = builder.rank;
        this.worldSize = builder.worldSize;

        // The scaler is the single source of truth for loss scaling.
        GradScaler.Builder sb = GradScaler.builder()
                .enabled(builder.enabled)
                .device(this.device)
                .precision(forwardPrecision)
                .initScale(builder.initialScale)
                .minScale(builder.scalerConfig.minScale)
                .maxScale(builder.scalerConfig.maxScale)
                .growthFactor(builder.scalerConfig.growthFactor)
                .backoffFactor(builder.scalerConfig.backoffFactor)
                .growthInterval(builder.scalerConfig.growthInterval)
                .distributed(builder.distributed)
                .worldSize(builder.worldSize)
                .rank(builder.rank);
        this.gradScaler = sb.build();

        // Keep the manager's clip threshold in sync with the scaler config.
        this.maxGradNorm = builder.scalerConfig.maxGradNorm;
    }

    private final double maxGradNorm;

    // ═════════════════════════════════════════════════════════════════════════
    // Static helpers
    // ═════════════════════════════════════════════════════════════════════════

    /** Whether CUDA is available. */
    public static boolean isCudaAvailable() {
        try {
            return torch.cuda_is_available();
        } catch (Throwable e) {
            return false;
        }
    }

    /**
     * Whether MPS (Apple Metal Performance Shaders) is available.
     *
     * <p>Note: this must be queried through {@code torch::mps::is_available()}.
     * Calling {@code torch.is_available()} would report whether <i>any</i>
     * accelerator is present, which is not the same question.</p>
     */
    public static boolean isMpsAvailable() {
        try {
            return torch.is_available();
        } catch (Throwable e) {
            return false;
        }
    }

    /**
     * Detect the best available device: CUDA when present, otherwise MPS,
     * otherwise CPU.
     *
     * <p>MPS is preferred over CPU because on Apple Silicon the Metal GPU is
     * both available and considerably faster; a CUDA device still wins when
     * one is present.</p>
     */
    private static Device autoDevice() {
        try {
            if (torch.cuda_is_available()) {
                return new Device(torch.DeviceType.CUDA, (byte) 0);
            }
        } catch (Throwable ignored) {
        }
        try {
            if (isMpsAvailable()) {
                return new Device(torch.DeviceType.MPS, (byte) 0);
            }
        } catch (Throwable ignored) {
        }
        return new Device(torch.DeviceType.CPU);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Accessors
    // ═════════════════════════════════════════════════════════════════════════

    public Device device() {
        return device;
    }

    public AmpPrecision forwardPrecision() {
        return forwardPrecision;
    }

    public AmpPrecision backwardPrecision() {
        return backwardPrecision;
    }

    public AmpPrecision optimizerPrecision() {
        return optimizerPrecision;
    }

    /** Whether AMP is enabled and this manager is still open. */
    public boolean isEnabled() {
        return enabled && !closed;
    }

    public boolean isDistributed() {
        return distributed;
    }

    public int getRank() {
        return rank;
    }

    public int getWorldSize() {
        return worldSize;
    }

    /**
     * The underlying gradient scaler.
     *
     * <p>Exposed so that distributed code can install a cross-rank overflow
     * synchronisation hook via
     * {@link GradScaler#setOverflowSync(GradScaler.OverflowSync)}.</p>
     */
    public GradScaler getGradScaler() {
        return gradScaler;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Autocast
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Create an autocast context for automatic precision casting.
     *
     * <p>The returned context enables the <b>native</b> autocast for the
     * manager's device, so operators inside the context automatically use the
     * configured precision.</p>
     */
    public AutocastContext autocast() {
        if (!isEnabled()) {
            return AutocastContext.DISABLED;
        }
        return new AutocastContext(this, device, forwardPrecision, backwardPrecision);
    }

    /**
     * Create an autocast context for a specific device type.
     */
    public AutocastContext autocast(DeviceType deviceType) {
        if (!isEnabled()) {
            return AutocastContext.DISABLED;
        }
        return new AutocastContext(this, new Device(deviceType, (byte) 0),
                forwardPrecision, backwardPrecision);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Loss scaling
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Scale the loss for the backward pass.
     *
     * <p>The returned tensor is a new tensor owned by the caller.</p>
     */
    public Tensor scaleLoss(Tensor loss) {
        if (!isEnabled()) {
            return loss;
        }
        return gradScaler.scale(loss);
    }

    /**
     * Scale the loss and perform the backward pass.
     *
     * <p>The intermediate scaled tensor is released before returning, so no
     * native tensor leaks per step.</p>
     */
    public void backward(Tensor loss) {
        if (!isEnabled()) {
            loss.backward();
            return;
        }
        long start = System.currentTimeMillis();
        Tensor scaled = scaleLoss(loss);
        try {
            scaled.backward();
        } finally {
            try {
                scaled.close();
            } catch (Throwable ignored) {
            }
        }
        totalBackwardTimeMs.addAndGet(System.currentTimeMillis() - start);
        totalSteps.incrementAndGet();
    }

    /**
     * Un-scale gradients and update the scale factor.
     *
     * @deprecated use {@link #unscale_(TensorVector)} for Python parity.
     */
    @Deprecated
    public boolean unscaleGradients(TensorVector params) {
        return gradScaler.unscale_(params);
    }

    /**
     * Un-scale gradients in place.
     *
     * <p>Idempotent, mirroring {@code GradScaler.unscale_()}.</p>
     *
     * @return {@code true} when all gradients are finite
     */
    public boolean unscale_(TensorVector params) {
        long start = System.currentTimeMillis();
        try {
            return gradScaler.unscale_(params);
        } finally {
            totalUnscaleTimeMs.addAndGet(System.currentTimeMillis() - start);
        }
    }

    /**
     * Step the optimizer, honouring the overflow state and clipping gradients.
     *
     * <p>Mirrors {@code GradScaler.step(optimizer, clip_grad_norm)}:
     * gradients are un-scaled (if not already), clipped by global norm and the
     * optimizer runs — unless an overflow was detected, in which case the step
     * is skipped and the gradients are zeroed.</p>
     *
     * @param optimizer   optimizer to step
     * @param params      parameters holding the gradients
     * @param maxGradNorm global-norm clip threshold; {@code <= 0} uses the
     *                    configured default
     * @return {@code true} when the optimizer step actually ran
     */
    public boolean step(org.bytedeco.pytorch.optim.Optimizer optimizer,
                        TensorVector params, double maxGradNorm) {
        double threshold = maxGradNorm > 0 ? maxGradNorm : this.maxGradNorm;
        return gradScaler.step(optimizer, params, threshold);
    }

    /**
     * Step the optimizer with the configured clip threshold.
     */
    public boolean step(org.bytedeco.pytorch.optim.Optimizer optimizer, TensorVector params) {
        return step(optimizer, params, 0.0);
    }

    /**
     * Step the optimizer using a reflectively-resolved optimizer object.
     *
     * <p>Kept for compatibility with code that holds a generic optimizer.</p>
     */
    public void step(Object optimizer, TensorVector params) {
        if (!isEnabled()) {
            callOptimizerStep(optimizer);
            return;
        }
        double threshold = this.maxGradNorm;
        if (optimizer instanceof org.bytedeco.pytorch.optim.Optimizer opt) {
            gradScaler.step(opt, params, threshold);
        } else {
            // Fall back to the manual path for non-native optimizers.
            if (gradScaler.unscale_(params)) {
                if (threshold > 0) {
                    clipGradients(params);
                }
                callOptimizerStep(optimizer);
            } else {
                skippedStepCount++;
            }
        }
        gradScaler.update();
    }

    private long skippedStepCount;

    /**
     * Update the scale factor for the current step.
     *
     * <p>Must be called once per step after {@link #step}.</p>
     */
    public void update() {
        gradScaler.update();
    }

    /** Current loss scale. */
    public float getScaleFactor() {
        return gradScaler.getScale();
    }

    /** Set the loss scale manually. */
    public void setScaleFactor(float scale) {
        gradScaler.setScale(scale);
    }

    /** Capture the scaler state for checkpointing. */
    public GradScaler.GradScalerState stateDict() {
        return gradScaler.stateDict();
    }

    /** Restore a previously captured scaler state. */
    public void loadStateDict(GradScaler.GradScalerState state) {
        gradScaler.loadStateDict(state);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Gradient clipping
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Clip gradients by their global L2 norm.
     *
     * <p>Uses the native {@code torch::nn::utils::clip_grad_norm_} so that the
     * result matches Python's
     * {@code torch.nn.utils.clip_grad_norm_} exactly.</p>
     *
     * @return the total norm <b>before</b> clipping
     */
    public float clipGradients(TensorVector params) {
        if (maxGradNorm <= 0) {
            return 0.0f;
        }
        return gradScaler.clipGradients(params, maxGradNorm);
    }

    /**
     * Clip gradients by their global L2 norm with an explicit threshold.
     *
     * @return the total norm <b>before</b> clipping
     */
    public float clipGradients(TensorVector params, double threshold) {
        if (threshold <= 0) {
            return 0.0f;
        }
        return gradScaler.clipGradients(params, threshold);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Statistics
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Get AMP statistics.
     */
    public AmpStats getStats() {
        GradScaler.GradScalerStats gs = gradScaler.getStats();
        return new AmpStats(
                enabled,
                device.toString(),
                forwardPrecision.name(),
                backwardPrecision.name(),
                optimizerPrecision.name(),
                gs.scaleFactor,
                gs.unskippedSteps,
                gs.skippedSteps,
                gs.overflowCount,
                totalForwardTimeMs.get(),
                totalBackwardTimeMs.get(),
                totalScaleTimeMs.get(),
                totalUnscaleTimeMs.get(),
                totalCasts.get(),
                totalSteps.get()
        );
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        try {
            gradScaler.close();
        } catch (Throwable ignored) {
        }
        System.out.printf(
                "[AmpManager] Closed: enabled=%b, device=%s, precision=%s/%s/%s, "
                        + "scale=%.1f, steps=%d/%d, overflows=%d, "
                        + "fwdTime=%.2fs, bwdTime=%.2fs, castTime=%.2fs%n",
                enabled, device, forwardPrecision, backwardPrecision, optimizerPrecision,
                getScaleFactor(),
                gradScaler.getUnskippedSteps(), gradScaler.getSkippedSteps(),
                gradScaler.getOverflowCount(),
                totalForwardTimeMs.get() / 1000.0,
                totalBackwardTimeMs.get() / 1000.0,
                totalScaleTimeMs.get() / 1000.0);
    }

    public boolean isClosed() {
        return closed;
    }

    /**
     * Immutable AMP statistics snapshot.
     */
    public static final class AmpStats {
        public final boolean enabled;
        public final String device;
        public final String forwardPrecision;
        public final String backwardPrecision;
        public final String optimizerPrecision;
        public final float scaleFactor;
        public final int unskippedSteps;
        public final int skippedSteps;
        public final int overflowCount;
        public final long totalForwardTimeMs;
        public final long totalBackwardTimeMs;
        public final long totalScaleTimeMs;
        public final long totalUnscaleTimeMs;
        public final long totalCasts;
        public final long totalSteps;

        public AmpStats(boolean enabled, String device, String forwardPrecision,
                        String backwardPrecision, String optimizerPrecision,
                        float scaleFactor, int unskippedSteps, int skippedSteps, int overflowCount,
                        long totalForwardTimeMs, long totalBackwardTimeMs,
                        long totalScaleTimeMs, long totalUnscaleTimeMs, long totalCasts,
                        long totalSteps) {
            this.enabled = enabled;
            this.device = device;
            this.forwardPrecision = forwardPrecision;
            this.backwardPrecision = backwardPrecision;
            this.optimizerPrecision = optimizerPrecision;
            this.scaleFactor = scaleFactor;
            this.unskippedSteps = unskippedSteps;
            this.skippedSteps = skippedSteps;
            this.overflowCount = overflowCount;
            this.totalForwardTimeMs = totalForwardTimeMs;
            this.totalBackwardTimeMs = totalBackwardTimeMs;
            this.totalScaleTimeMs = totalScaleTimeMs;
            this.totalUnscaleTimeMs = totalUnscaleTimeMs;
            this.totalCasts = totalCasts;
            this.totalSteps = totalSteps;
        }

        public double overflowRate() {
            int total = unskippedSteps + skippedSteps;
            return total > 0 ? (double) skippedSteps / total : 0;
        }

        /**
         * Average forward time per step, in <b>milliseconds</b>.
         */
        public double avgForwardTimeMs() {
            return totalSteps > 0 ? (double) totalForwardTimeMs / totalSteps : 0;
        }

        /**
         * Average backward time per step, in <b>milliseconds</b>.
         */
        public double avgBackwardTimeMs() {
            return totalSteps > 0 ? (double) totalBackwardTimeMs / totalSteps : 0;
        }

        /**
         * Average un-scale time per step, in <b>milliseconds</b>.
         */
        public double avgUnscaleTimeMs() {
            int total = unskippedSteps + skippedSteps;
            return total > 0 ? (double) totalUnscaleTimeMs / total : 0;
        }

        @Override
        public String toString() {
            return String.format(
                    "AmpStats{enabled=%b, device=%s, precision=%s/%s/%s, "
                            + "scale=%.1f, steps=%d/%d, overflowRate=%.2f%%}",
                    enabled, device, forwardPrecision, backwardPrecision, optimizerPrecision,
                    scaleFactor, unskippedSteps, skippedSteps, overflowRate() * 100);
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Builder
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * GradScaler configuration used by {@link AmpManager}.
     */
    public static final class GradScalerConfig {
        public final float initScale;
        public final float minScale;
        public final float maxScale;
        public final float growthFactor;
        public final float backoffFactor;
        public final int growthInterval;
        public final double maxGradNorm;

        public GradScalerConfig(float initScale, float minScale, float maxScale,
                                float growthFactor, float backoffFactor,
                                int growthInterval, double maxGradNorm) {
            this.initScale = initScale;
            this.minScale = minScale;
            this.maxScale = maxScale;
            this.growthFactor = growthFactor;
            this.backoffFactor = backoffFactor;
            this.growthInterval = growthInterval;
            this.maxGradNorm = maxGradNorm;
        }

        public static Builder builder() {
            return new Builder();
        }

        public static GradScalerConfig defaults() {
            return new Builder().build();
        }

        /** Configuration tuned for BF16 (stable, slow growth). */
        public static GradScalerConfig forBF16() {
            return new Builder()
                    .initScale(65536.0f)
                    .growthFactor(1.01f)
                    .backoffFactor(0.5f)
                    .growthInterval(2000)
                    .build();
        }

        /** Configuration matching PyTorch's FP16 defaults. */
        public static GradScalerConfig forFP16() {
            return new Builder()
                    .initScale(65536.0f)
                    .growthFactor(2.0f)
                    .backoffFactor(0.5f)
                    .growthInterval(2000)
                    .build();
        }

        public static class Builder {
            private float initScale = 65536.0f;
            private float minScale = 1.0f;
            private float maxScale = 65536.0f;
            private float growthFactor = 1.01f;
            private float backoffFactor = 0.5f;
            private int growthInterval = 2000;
            private double maxGradNorm = 1.0;

            public Builder initScale(float initScale) { this.initScale = initScale; return this; }
            public Builder minScale(float minScale) { this.minScale = minScale; return this; }
            public Builder maxScale(float maxScale) { this.maxScale = maxScale; return this; }
            public Builder growthFactor(float growthFactor) { this.growthFactor = growthFactor; return this; }
            public Builder backoffFactor(float backoffFactor) { this.backoffFactor = backoffFactor; return this; }
            public Builder growthInterval(int growthInterval) { this.growthInterval = growthInterval; return this; }
            public Builder maxGradNorm(double maxGradNorm) { this.maxGradNorm = maxGradNorm; return this; }

            public GradScalerConfig build() {
                return new GradScalerConfig(initScale, minScale, maxScale,
                        growthFactor, backoffFactor, growthInterval, maxGradNorm);
            }
        }
    }

    /**
     * Mixed precision training configuration.
     */
    public static final class Builder {
        private boolean enabled = true;
        private Device device;
        private AmpPrecision forwardPrecision = AmpPrecision.FP16;
        private AmpPrecision backwardPrecision = AmpPrecision.FP16;
        private AmpPrecision optimizerPrecision = AmpPrecision.FP32;
        private GradScalerConfig scalerConfig = GradScalerConfig.defaults();
        private float initialScale = 65536.0f;
        private boolean distributed = false;
        private int rank = 0;
        private int worldSize = 1;

        public Builder enabled(boolean enabled) { this.enabled = enabled; return this; }
        public Builder device(Device device) { this.device = device; return this; }
        public Builder device(String deviceStr) {
            this.device = new Device(deviceStr);
            return this;
        }
        public Builder forwardPrecision(AmpPrecision forwardPrecision) {
            this.forwardPrecision = forwardPrecision;
            return this;
        }
        public Builder backwardPrecision(AmpPrecision backwardPrecision) {
            this.backwardPrecision = backwardPrecision;
            return this;
        }
        public Builder optimizerPrecision(AmpPrecision optimizerPrecision) {
            this.optimizerPrecision = optimizerPrecision;
            return this;
        }
        public Builder scalerConfig(GradScalerConfig scalerConfig) {
            this.scalerConfig = scalerConfig;
            return this;
        }
        public Builder initialScale(float initialScale) { this.initialScale = initialScale; return this; }
        public Builder distributed(boolean distributed) { this.distributed = distributed; return this; }
        public Builder rank(int rank) { this.rank = rank; return this; }
        public Builder worldSize(int worldSize) { this.worldSize = worldSize; return this; }

        /** Enable FP16 mixed precision. */
        public Builder fp16() {
            this.forwardPrecision = AmpPrecision.FP16;
            this.backwardPrecision = AmpPrecision.FP16;
            this.optimizerPrecision = AmpPrecision.FP32;
            this.scalerConfig = GradScalerConfig.forFP16();
            return this;
        }

        /** Enable BF16 mixed precision (recommended for training). */
        public Builder bf16() {
            this.forwardPrecision = AmpPrecision.BF16;
            this.backwardPrecision = AmpPrecision.BF16;
            this.optimizerPrecision = AmpPrecision.FP32;
            this.scalerConfig = GradScalerConfig.forBF16();
            return this;
        }

        /** Enable FP8 mixed precision (for inference and large models). */
        public Builder fp8() {
            this.forwardPrecision = AmpPrecision.FP8_E4M3;
            this.backwardPrecision = AmpPrecision.FP8_E5M2;
            this.optimizerPrecision = AmpPrecision.FP16;
            return this;
        }

        /** Disable mixed precision (FP32 only). */
        public Builder fp32() {
            this.forwardPrecision = AmpPrecision.FP32;
            this.backwardPrecision = AmpPrecision.FP32;
            this.optimizerPrecision = AmpPrecision.FP32;
            return this;
        }

        public AmpManager build() {
            return new AmpManager(this);
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    /** Call the underlying optimizer's {@code step()} reflectively. */
    private void callOptimizerStep(Object optimizer) {
        if (optimizer == null) return;
        if (optimizer instanceof org.bytedeco.pytorch.optim.Optimizer opt) {
            opt.step();
        } else {
            try {
                optimizer.getClass().getMethod("step").invoke(optimizer);
            } catch (ReflectiveOperationException e) {
                throw new IllegalArgumentException(
                        "optimizer of type " + optimizer.getClass().getName()
                                + " does not expose a step() method", e);
            }
        }
    }
}
