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
package org.bytedeco.pytorch.distributed;
import org.bytedeco.pytorch.data.*;
import org.bytedeco.pytorch.optim.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.amp.AmpPrecision;
import org.bytedeco.pytorch.amp.GradScaler;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Mixed Precision Training Manager with FP16 Loss Scaling.
 *
 * <p><b>This class is now a thin compatibility layer over
 * {@link GradScaler}.</b> Previously it implemented its own loss-scaling
 * state machine, which diverged from PyTorch in several ways:
 *
 * <ul>
 *   <li>the scale decision was taken only every {@code growthInterval} steps,
 *       so an overflow could go unnoticed for thousands of steps while the
 *       model was updated with poisoned gradients;</li>
 *   <li>an overflow triggered <b>two</b> backoffs (one in
 *       {@code handleInfNan()} and one in {@code updateScale()});</li>
 *   <li>the finiteness check used {@code abs().max()} + {@code abs().min()},
 *       where {@code min()} is always 0 after {@code abs()} — so NaN was
 *       never detected;</li>
 *   <li>gradients were un-scaled <b>before</b> the finiteness check, which can
 *       turn {@code inf} into {@code NaN}.</li>
 * </ul>
 *
 * <p>All of that now lives in {@link GradScaler}, which follows the Python
 * {@code torch.amp.GradScaler} state machine exactly. This class keeps the
 * historical API so existing code compiles unchanged.
 *
 * <p>Example:
 * <pre>{@code
 * MixedPrecisionManager mp = MixedPrecisionManager.builder()
 *     .initialScale(65536.0f)
 *     .growthFactor(2.0f)
 *     .backoffFactor(0.5f)
 *     .growthInterval(2000)
 *     .processGroup(pg)
 *     .build();
 *
 * for (DataBatch batch : dataloader) {
 *     mp.scaleLoss(() -> model.forward(batch));
 *     loss.backward();
 *     mp.unscaleAndStep(optimizer, 1.0f);
 * }
 * }</pre>
 */
public final class MixedPrecisionManager implements AutoCloseable {

    // ── The single authoritative scaler ─────────────────────────────────────
    private final GradScaler gradScaler;

    // ── Distributed context ─────────────────────────────────────────────────
    private final ProcessGroupWrapper pg;
    private final int worldSize;
    private final int rank;

    // ── State ───────────────────────────────────────────────────────────────
    private final AtomicInteger totalSteps = new AtomicInteger(0);
    private final AtomicInteger infNanCount = new AtomicInteger(0);
    private final AtomicInteger scaleIncreaseCount = new AtomicInteger(0);
    private final AtomicInteger scaleDecreaseCount = new AtomicInteger(0);
    private final AtomicLong skippedSteps = new AtomicLong(0);
    private final double[] scaleHistory = new double[1000];
    private final AtomicInteger scaleHistoryIndex = new AtomicInteger(0);
    private final float initialScale;

    /** Optional FP16 model copies (kept for API compatibility). */
    private final Map<String, Module> fp16ModelCopies = new ConcurrentHashMap<>();

    private volatile boolean needsUpdate = true;

    private MixedPrecisionManager(Builder builder) {
        this.pg = builder.pg;
        this.worldSize = builder.pg != null ? builder.pg.getWorldSize() : 1;
        this.rank = builder.pg != null ? builder.pg.getRank() : 0;
        this.initialScale = builder.initialScale;

        GradScaler.Builder sb = GradScaler.builder()
                .enabled(builder.enabled)
                .precision(builder.precision)
                .initScale(builder.initialScale)
                .minScale(builder.minScale)
                .maxScale(builder.maxScale)
                .growthFactor(builder.growthFactor)
                .backoffFactor(builder.backoffFactor)
                .growthInterval(builder.growthInterval)
                .distributed(builder.pg != null)
                .worldSize(this.worldSize)
                .rank(this.rank);
        this.gradScaler = sb.build();

        // Cross-rank overflow agreement: when any rank overflows, every rank
        // must skip the optimizer step (DDP correctness requirement).
        if (builder.pg != null && builder.overflowSync) {
            this.gradScaler.setOverflowSync(this::agreeOnOverflow);
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Core loss scaling — delegates to GradScaler
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Scale a loss computation for mixed precision training.
     *
     * @param lossComputation callable that computes the loss
     * @return the scaled loss tensor
     */
    public Tensor scaleLoss(java.util.function.Supplier<Tensor> lossComputation) {
        Tensor loss = lossComputation.get();
        return gradScaler.scale(loss);
    }

    /**
     * Un-scale gradients and perform the optimizer step.
     *
     * <p>Order (matching PyTorch): un-scale → clip → step → update. The
     * optimizer step is skipped when an overflow was detected on this or any
     * other rank.</p>
     *
     * @param optimizer   optimizer to step
     * @param maxGradNorm maximum gradient norm for clipping (0 to skip)
     * @return {@code true} if the step was successful (no inf/nan)
     */
    public boolean unscaleAndStep(Optimizer optimizer, float maxGradNorm) {
        totalSteps.incrementAndGet();

        TensorVector params = optimizer.parameters();

        // Un-scale + overflow detection (idempotent, PyTorch parity).
        boolean finite = gradScaler.unscale_(params);

        // Cross-rank agreement.
        boolean anyOverflow = agreeOnOverflow(!finite);

        if (anyOverflow) {
            infNanCount.incrementAndGet();
            skippedSteps.incrementAndGet();
            optimizer.zero_grad();
            gradScaler.update();
            recordScale();
            return false;
        }

        // Clip gradients (after un-scaling, so the threshold is meaningful).
        if (maxGradNorm > 0) {
            gradScaler.clipGradients(params, maxGradNorm);
        }

        optimizer.step();
        optimizer.zero_grad();

        gradScaler.update();
        recordScale();
        return true;
    }

    /**
     * Agree with all ranks on whether an overflow occurred.
     *
     * <p>Uses {@code all_reduce(MAX)} over a 0-dim integer tensor: the result
     * is 1 when <b>any</b> rank observed an inf/nan.</p>
     *
     * <p><b>Delegated to {@link ProcessGroupWrapper#agreeOnOverflow(boolean)}</b>
     * so that the flag tensor is allocated on the process group's device
     * (NCCL rejects CPU tensors) and a failed negotiation raises instead of
     * silently letting the ranks diverge.</p>
     */
    private boolean agreeOnOverflow(boolean localOverflow) {
        if (pg == null || pg.getWorldSize() <= 1) {
            return localOverflow;
        }
        return pg.agreeOnOverflow(localOverflow);
    }

    /**
     * Update the loss scale based on the current step's gradient health.
     *
     * <p>Now a direct delegation to {@link GradScaler#update()}, which applies
     * the PyTorch semantics: one decision per step, counters reset every step.
     * The previous implementation only acted every {@code growthInterval} steps,
     * which allowed up to 1999 poisoned updates between an overflow and its
     * detection.</p>
     */
    public void updateScale() {
        float before = gradScaler.getScale();
        gradScaler.update();
        float after = gradScaler.getScale();
        if (after > before) {
            scaleIncreaseCount.incrementAndGet();
        } else if (after < before) {
            scaleDecreaseCount.incrementAndGet();
        }
        recordScale();
    }

    private void recordScale() {
        int idx = scaleHistoryIndex.getAndIncrement() % scaleHistory.length;
        scaleHistory[idx] = gradScaler.getScale();
    }

    // ═════════════════════════════════════════════════════════════════════════
    // FP16 model management
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Register an FP16 model copy for faster inference.
     *
     * @param name identifier for this model copy
     * @param model model to copy
     */
    public void createFp16Copy(String name, Module model) {
        if (name != null && model != null) {
            fp16ModelCopies.put(name, model);
        }
    }

    /** Get a registered FP16 model copy. */
    public Module getFp16Model(String name) {
        return fp16ModelCopies.get(name);
    }

    /**
     * Cast a model's parameters to FP16.
     *
     * <p>Previously a no-op that only printed a message. It now actually casts
     * the model's parameters.</p>
     */
    public void castToFp16(Module model) {
        castModel(model, torch.ScalarType.Half);
    }

    /**
     * Cast a model's parameters to FP32.
     */
    public void castToFp32(Module model) {
        castModel(model, torch.ScalarType.Float);
    }

    private static void castModel(Module model, torch.ScalarType dtype) {
        if (model == null) {
            return;
        }
        try {
            model.to(dtype, false);
        } catch (Throwable t) {
            System.err.println("[MixedPrecision] model cast to " + dtype + " failed: " + t.getMessage());
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Scale accessors
    // ═════════════════════════════════════════════════════════════════════════

    /** Get the current loss scale. */
    public float getScale() {
        return gradScaler.getScale();
    }

    /** Set the loss scale manually. */
    public void setScale(float scale) {
        gradScaler.setScale(scale);
    }

    /** Whether the scaler needs an update (kept for API compatibility). */
    public boolean needsUpdate() {
        return needsUpdate;
    }

    /** Reset the loss scale to its initial value. */
    public void resetScale() {
        gradScaler.setScale(initialScale);
    }

    /** The underlying scaler. */
    public GradScaler getGradScaler() {
        return gradScaler;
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
    // Statistics
    // ═════════════════════════════════════════════════════════════════════════

    public MixedPrecisionStats getStats() {
        return new MixedPrecisionStats(
                gradScaler.getScale(),
                initialScale,
                totalSteps.get(),
                infNanCount.get(),
                scaleIncreaseCount.get(),
                scaleDecreaseCount.get(),
                (int) skippedSteps.get(),
                getScaleHistory()
        );
    }

    private double[] getScaleHistory() {
        int size = Math.min(scaleHistoryIndex.get(), scaleHistory.length);
        double[] history = new double[size];
        System.arraycopy(scaleHistory, 0, history, 0, size);
        return history;
    }

    public void printStats() {
        MixedPrecisionStats stats = getStats();
        System.out.printf("""
                ═══ Mixed Precision Stats ═══
                  Current scale:  %.1f
                  Initial scale:  %.1f
                  Total steps:    %d
                  Inf/Nan count:  %d
                  Scale increases: %d
                  Scale decreases: %d
                  Skipped steps:  %d
                ═════════════════════════════════
                """,
                stats.currentScale(),
                stats.initialScale(),
                stats.totalSteps(),
                stats.infNanCount(),
                stats.scaleIncreases(),
                stats.scaleDecreases(),
                stats.skippedSteps()
        );
    }

    @Override
    public void close() {
        try {
            gradScaler.close();
        } catch (Throwable ignored) {
        }
        fp16ModelCopies.clear();
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Builder
    // ═════════════════════════════════════════════════════════════════════════

    public static final class Builder {
        private float initialScale = 65536.0f;
        private float growthFactor = 2.0f;
        private float backoffFactor = 0.5f;
        private int growthInterval = 2000;
        private float minScale = 1.0f;
        private float maxScale = 1 << 24; // ~16M
        private boolean enabled = true;
        private boolean overflowSync = true;
        private AmpPrecision precision = AmpPrecision.FP16;
        private ProcessGroupWrapper pg;

        public Builder initialScale(float s) { this.initialScale = s; return this; }
        public Builder growthFactor(float g) { this.growthFactor = g; return this; }
        public Builder backoffFactor(float b) { this.backoffFactor = b; return this; }
        public Builder growthInterval(int i) { this.growthInterval = i; return this; }
        public Builder minScale(float m) { this.minScale = m; return this; }
        public Builder maxScale(float m) { this.maxScale = m; return this; }
        public Builder enabled(boolean e) { this.enabled = e; return this; }
        public Builder precision(AmpPrecision p) { this.precision = p; return this; }
        public Builder processGroup(ProcessGroupWrapper pg) { this.pg = pg; return this; }

        /**
         * Enable cross-rank overflow agreement.
         *
         * <p>Disable only for single-rank debugging.</p>
         */
        public Builder overflowSync(boolean b) { this.overflowSync = b; return this; }

        public MixedPrecisionManager build() {
            return new MixedPrecisionManager(this);
        }
    }

    /**
     * Mixed precision statistics record.
     */
    public record MixedPrecisionStats(
            float currentScale,
            float initialScale,
            int totalSteps,
            int infNanCount,
            int scaleIncreases,
            int scaleDecreases,
            int skippedSteps,
            double[] scaleHistory
    ) {
        public double scaleFactor() {
            return (Math.log(currentScale / initialScale) / Math.log(2));
        }
    }
}
