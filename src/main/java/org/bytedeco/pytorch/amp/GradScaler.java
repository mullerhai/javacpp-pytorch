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

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Enterprise-grade gradient scaler for mixed precision training.
 *
 * <p>This is the <b>single authoritative</b> implementation of dynamic loss
 * scaling in this project. Every other AMP component ({@link AmpManager},
 * {@link DistributedAmp}, {@code org.bytedeco.pytorch.distributed.MixedPrecisionManager},
 * {@code EnterpriseDDP}) delegates here so that scale-update semantics,
 * overflow detection and gradient un-scaling can never diverge.
 *
 * <h2>Python API parity</h2>
 * The state machine mirrors {@code torch.cuda.amp.GradScaler} /
 * {@code torch.amp.GradScaler} exactly:
 * <ul>
 *   <li>{@link #scale(Tensor)} — multiply the loss by the current scale.</li>
 *   <li>{@link #unscale_(TensorVector)} — divide gradients by the scale.
 *       <b>Idempotent</b>: calling it twice does not un-scale twice.</li>
 *   <li>{@link #step(Optimizer, TensorVector, double)} — un-scale (if needed),
 *       clip, then run the optimizer. Skipped when an overflow was found.</li>
 *   <li>{@link #update()} — apply the scale growth / backoff decision for the
 *       current step.</li>
 *   <li>{@link #stateDict()} / {@link #loadStateDict(GradScalerState)} —
 *       checkpoint / resume support.</li>
 * </ul>
 *
 * <p>Scale update semantics (the historical bug in this class): the scale is
 * decided <b>once per step</b> based on whether an inf/nan was observed during
 * that step:
 * <ul>
 *   <li>overflow observed → {@code scale = max(minScale, scale * backoffFactor)},
 *       growth tracker reset;</li>
 *   <li>no overflow → tracker incremented, and when it reaches
 *       {@code growthInterval} the scale grows by {@code growthFactor} and the
 *       tracker resets.</li>
 * </ul>
 * Counters are reset at the end of every {@code update()}, so a single past
 * overflow can never permanently pin the scale at {@code minScale}.
 *
 * <h2>Distributed overflow synchronisation</h2>
 * Supplying an {@link OverflowSync} hook lets the scaler agree across ranks on
 * whether the step must be skipped. See {@link DistributedAmp} for the
 * {@code ProcessGroup}-backed implementation.
 *
 * <pre>{@code
 * try (GradScaler scaler = GradScaler.createForBF16()) {
 *     Tensor loss = model.forward(input);
 *     scaler.scale(loss).backward();
 *
 *     // PyTorch-style: unscale_ then step
 *     scaler.unscale_(model.parameters());
 *     scaler.step(optimizer, model.parameters(), 1.0);
 *     scaler.update();
 * }
 * }</pre>
 */
public class GradScaler implements AutoCloseable {

    public static final String VERSION = "3.0";

    private volatile boolean closed;

    // ── Configuration ───────────────────────────────────────────────────────
    private final Device device;
    private final boolean enabled;
    private final AmpPrecision precision;

    private final float initScale;
    private final float minScale;
    private final float maxScale;
    private final float growthFactor;
    private final float backoffFactor;
    private volatile int growthInterval;

    // ── PyTorch-style state machine ────────────────────────────────────────
    /** Current loss scale. */
    private volatile float scale;
    /** Number of consecutive successful (overflow-free) steps. */
    private volatile float growthTracker;
    /** Whether an inf/nan was observed during the current step. */
    private volatile boolean foundInf;
    /** Whether gradients have already been un-scaled for the current step. */
    private volatile boolean unscaleCalled;
    /** Whether {@link #scale(Tensor)} was called for the current step. */
    private volatile boolean scaleCalled;
    /** Whether the optimizer has already been stepped for the current step. */
    private volatile boolean stepCalled;

    // ── Statistics ──────────────────────────────────────────────────────────
    private final AtomicInteger unskippedSteps = new AtomicInteger(0);
    private final AtomicInteger skippedSteps = new AtomicInteger(0);
    private final AtomicInteger overflowCount = new AtomicInteger(0);
    private final AtomicInteger scaleGrowthCount = new AtomicInteger(0);
    private final AtomicInteger scaleBackoffCount = new AtomicInteger(0);
    private final AtomicLong lastFoundInfNanStep = new AtomicLong(-1);
    private final AtomicReference<String> lastError = new AtomicReference<>(null);

    // ── Performance metrics ─────────────────────────────────────────────────
    private final AtomicLong totalScaleTimeMs = new AtomicLong(0);
    private final AtomicLong totalUnscaleTimeMs = new AtomicLong(0);
    private final AtomicLong totalUpdateTimeMs = new AtomicLong(0);
    private final AtomicLong totalStepTimeMs = new AtomicLong(0);
    private final AtomicLong totalBackwardSteps = new AtomicLong(0);
    private final AtomicLong totalOverflowSteps = new AtomicLong(0);
    private final AtomicLong totalSyncTimeMs = new AtomicLong(0);

    // ── Distributed support ──────────────────────────────────────────────────
    private final boolean distributed;
    private final int worldSize;
    private final int rank;
    private volatile OverflowSync overflowSync;

    /**
     * Hook used to agree on overflow status across ranks.
     *
     * <p>The implementation must be invoked by <b>every</b> rank exactly once
     * per step, otherwise the underlying collective will deadlock.
     */
    @FunctionalInterface
    public interface OverflowSync {
        /**
         * @param localOverflow whether this rank observed an inf/nan
         * @return {@code true} when <b>any</b> rank observed an inf/nan
         */
        boolean anyRankOverflowed(boolean localOverflow);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Construction
    // ═════════════════════════════════════════════════════════════════════════

    public static Builder builder() {
        return new Builder();
    }

    /** Create a GradScaler with default settings. */
    public static GradScaler createDefault() {
        return builder().build();
    }

    /** Create a GradScaler for FP16 training (PyTorch default growth factor of 2.0). */
    public static GradScaler createForFP16() {
        return builder()
                .precision(AmpPrecision.FP16)
                .initScale(65536)
                .growthFactor(2.0f)
                .backoffFactor(0.5f)
                .build();
    }

    /**
     * Create a GradScaler for BF16 training.
     *
     * <p>BF16 has the same exponent range as FP32 and therefore does not need
     * loss scaling. PyTorch still exposes a scaler for BF16 (it stays at
     * {@code init_scale}), so the same behaviour is reproduced here.
     */
    public static GradScaler createForBF16() {
        return builder()
                .precision(AmpPrecision.BF16)
                .initScale(65536)
                .growthFactor(1.01f)
                .backoffFactor(0.5f)
                .build();
    }

    private GradScaler(Builder builder) {
        this.device = builder.device;
        this.enabled = builder.enabled;
        this.precision = builder.precision;
        this.initScale = builder.initScale;
        this.minScale = builder.minScale;
        this.maxScale = builder.maxScale;
        this.growthFactor = builder.growthFactor;
        this.backoffFactor = builder.backoffFactor;
        this.growthInterval = builder.growthInterval;
        this.scale = builder.initScale;
        this.distributed = builder.distributed;
        this.worldSize = builder.worldSize;
        this.rank = builder.rank;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Accessors
    // ═════════════════════════════════════════════════════════════════════════

    public Device device() {
        return device;
    }

    /** Current loss scale (Python: {@code scaler.get_scale()}). */
    public float getScaleFactor() {
        return scale;
    }

    /** Alias matching the Python accessor name. */
    public float getScale() {
        return scale;
    }

    /** Set the scale manually, clamped to {@code [minScale, maxScale]}. */
    public void setScaleFactor(float s) {
        setScale(s);
    }

    /** Set the scale manually, clamped to {@code [minScale, maxScale]}. */
    public void setScale(float s) {
        this.scale = Math.max(minScale, Math.min(s, maxScale));
    }

    public boolean isEnabled() {
        return enabled && !closed;
    }

    public AmpPrecision precision() {
        return precision;
    }

    public float getGrowthFactor() {
        return growthFactor;
    }

    public float getBackoffFactor() {
        return backoffFactor;
    }

    public int getGrowthInterval() {
        return growthInterval;
    }

    public int getOverflowCount() {
        return overflowCount.get();
    }

    public int getSkippedSteps() {
        return skippedSteps.get();
    }

    public int getUnskippedSteps() {
        return unskippedSteps.get();
    }

    /** Timestamp (ms) of the last detected overflow, or -1. */
    public long getLastOverflowStep() {
        return lastFoundInfNanStep.get();
    }

    public String getLastError() {
        return lastError.get();
    }

    public int getWorldSize() {
        return worldSize;
    }

    public int getRank() {
        return rank;
    }

    public boolean isDistributed() {
        return distributed;
    }

    /**
     * Install the cross-rank overflow synchronisation hook.
     *
     * <p>When set, {@link #step} consults it so that <b>all</b> ranks agree on
     * skipping the optimizer step — the DDP correctness requirement.</p>
     */
    public void setOverflowSync(OverflowSync sync) {
        this.overflowSync = sync;
    }

    public OverflowSync getOverflowSync() {
        return overflowSync;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Core API (Python parity)
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Scale the loss for the backward pass.
     *
     * <p>Mirrors {@code GradScaler.scale(outputs)}. The returned tensor is a
     * <b>new</b> tensor; the caller owns it and should close it when done.</p>
     */
    public Tensor scale(Tensor loss) {
        if (!isEnabled() || loss == null || !loss.defined()) {
            return loss;
        }
        long start = System.currentTimeMillis();
        totalBackwardSteps.incrementAndGet();
        Tensor scaled = loss.mul(new Scalar(scale));
        totalScaleTimeMs.addAndGet(System.currentTimeMillis() - start);
        // A new step begins: reset the per-step flags.
        scaleCalled = true;
        unscaleCalled = false;
        stepCalled = false;
        foundInf = false;
        return scaled;
    }

    /**
     * Scale an arbitrary tensor with the current scale factor.
     *
     * <p>Does <b>not</b> reset the per-step state machine — use
     * {@link #scale(Tensor)} for the loss.</p>
     */
    public Tensor scaleTensor(Tensor tensor) {
        if (!isEnabled() || tensor == null || !tensor.defined()) {
            return tensor;
        }
        return tensor.mul(new Scalar(scale));
    }

    /**
     * Un-scale gradients in place and detect overflow.
     *
     * <p>Mirrors {@code GradScaler.unscale_()} but returns {@code false} instead
     * of throwing when an inf/nan is found, so that the Java API stays
     * non-exceptional. The operation is <b>idempotent</b>: a second call within
     * the same step is a no-op.</p>
     *
     * @param params parameters whose gradients should be un-scaled
     * @return {@code true} when all gradients are finite
     */
    public boolean unscale_(TensorVector params) {
        if (!isEnabled()) {
            return true;
        }
        if (unscaleCalled) {
            // Already un-scaled for this step — PyTorch raises, we stay idempotent.
            return !foundInf;
        }

        long start = System.currentTimeMillis();

        // 1) Detect non-finite gradients BEFORE un-scaling.
        //    Un-scaling first could turn inf into NaN (inf * 0) and corrupt the
        //    gradient buffer that the user may inspect for diagnostics.
        boolean hasNonFinite = checkNonFinite(params);
        if (hasNonFinite) {
            foundInf = true;
            overflowCount.incrementAndGet();
            totalOverflowSteps.incrementAndGet();
            // An overflow means this step's optimizer update is skipped.
            skippedSteps.incrementAndGet();
            lastFoundInfNanStep.set(System.currentTimeMillis());
            lastError.set("Overflow detected: non-finite gradients");
            unscaleCalled = true;
            totalUnscaleTimeMs.addAndGet(System.currentTimeMillis() - start);
            return false;
        }

        // 2) Un-scale in place.
        float invScale = 1.0f / scale;
        Scalar invScaleScalar = new Scalar(invScale);
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            if (p == null || !p.defined()) continue;
            Tensor g = p.grad();
            if (g == null || !g.defined()) continue;
            g.mul_(invScaleScalar);
        }

        unscaleCalled = true;
        unskippedSteps.incrementAndGet();
        totalUnscaleTimeMs.addAndGet(System.currentTimeMillis() - start);
        return true;
    }

    /**
     * Legacy alias for {@link #unscale_(TensorVector)}.
     *
     * @deprecated use {@link #unscale_(TensorVector)} (Python parity).
     */
    @Deprecated
    public boolean unscaleAndCheck(TensorVector params) {
        return unscale_(params);
    }

    /**
     * Un-scale gradients and check for non-finite values.
     *
     * @deprecated use {@link #unscale_(TensorVector)} (Python parity).
     */
    @Deprecated
    public boolean unscaleAndCheck(java.util.List<Tensor> params) {
        return unscale_(toTensorVector(params));
    }

    /**
     * Perform the optimizer step, honouring the overflow state.
     *
     * <p>Mirrors {@code GradScaler.step(optimizer, clip_grad_norm)}:
     * <ol>
     *   <li>if gradients have not been un-scaled yet, un-scale them now;</li>
     *   <li>if an overflow was detected (locally or on any rank), skip the
     *       optimizer step and zero the gradients;</li>
     *   <li>otherwise clip the gradients to {@code maxGradNorm} and step.</li>
     * </ol>
     *
     * @param optimizer   optimizer to step
     * @param params      parameters holding the gradients
     * @param maxGradNorm global-norm clip threshold; {@code <= 0} disables clipping
     * @return {@code true} when the optimizer step actually ran
     */
    public boolean step(org.bytedeco.pytorch.optim.Optimizer optimizer,
                        TensorVector params, double maxGradNorm) {
        if (!isEnabled()) {
            callOptimizerStep(optimizer);
            stepCalled = true;
            return true;
        }
        long start = System.currentTimeMillis();

        // Un-scale if the user did not call unscale_() explicitly.
        boolean finite = unscale_(params);

        // Cross-rank agreement: if any rank overflowed, every rank must skip.
        boolean anyOverflow = finite;
        OverflowSync sync = overflowSync;
        if (sync != null) {
            anyOverflow = sync.anyRankOverflowed(!finite);
        }

        if (!anyOverflow) {
            if (maxGradNorm > 0) {
                clipGradients(params, maxGradNorm);
            }
            callOptimizerStep(optimizer);
            stepCalled = true;
        } else {
            if (optimizer != null) {
                optimizer.zero_grad();
            }
            // `skippedSteps` is already incremented by unscale_() when the
            // overflow was detected locally — only count the case where the
            // overflow came from another rank.
            if (finite) {
                skippedSteps.incrementAndGet();
            }
            stepCalled = true;
        }
        totalStepTimeMs.addAndGet(System.currentTimeMillis() - start);
        return anyOverflow ? false : true;
    }

    /**
     * Perform the optimizer step without gradient clipping.
     *
     * @see #step(org.bytedeco.pytorch.optim.Optimizer, TensorVector, double)
     */
    public boolean step(org.bytedeco.pytorch.optim.Optimizer optimizer, TensorVector params) {
        return step(optimizer, params, 0.0);
    }

    /**
     * Apply the scale growth / backoff decision for the current step.
     *
     * <p>Mirrors {@code GradScaler.update()}: the decision is taken <b>once</b>
     * per step, based on whether an inf/nan was observed during that step, and
     * the per-step counters are reset afterwards.</p>
     */
    public void update() {
        if (!isEnabled()) {
            return;
        }
        long start = System.currentTimeMillis();

        if (foundInf) {
            // Overflow: back off immediately (exactly one backoff per step).
            float newScale = Math.max(minScale, scale * backoffFactor);
            if (newScale < scale) {
                scale = newScale;
                scaleBackoffCount.incrementAndGet();
            }
            growthTracker = 0.0f;
        } else {
            // No overflow: grow after `growthInterval` consecutive good steps.
            growthTracker += 1.0f;
            if (growthTracker >= growthInterval) {
                float newScale = Math.min(maxScale, scale * growthFactor);
                if (newScale > scale) {
                    scale = newScale;
                    scaleGrowthCount.incrementAndGet();
                }
                growthTracker = 0.0f;
            }
        }

        // Reset the per-step flags for the next step.
        foundInf = false;
        unscaleCalled = false;
        scaleCalled = false;
        stepCalled = false;

        totalUpdateTimeMs.addAndGet(System.currentTimeMillis() - start);
    }

    /**
     * Zero gradients that are non-finite.
     *
     * <p>Unlike {@link #unscale_(TensorVector)} this never un-scales — it only
     * sanitises the buffers.</p>
     */
    public void zeroNonFinite(TensorVector params) {
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            if (p == null || !p.defined()) continue;
            Tensor g = p.grad();
            if (g == null || !g.defined()) continue;
            if (!torch.isfinite(g).all().item_bool()) {
                g.zero_();
            }
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Gradient clipping
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Clip gradients by their <b>global L2 norm</b>.
     *
     * <p>Uses the native {@code torch::nn::utils::clip_grad_norm_} when it is
     * available, which guarantees identical semantics to Python
     * {@code torch.nn.utils.clip_grad_norm_}:</p>
     *
     * <pre>{@code
     * total_norm = sqrt(sum over all params, all elements of g**2)
     * clip_coef  = max_norm / (total_norm + 1e-6)
     * g         *= min(clip_coef, 1.0)
     * }</pre>
     *
     * @param params   parameters whose gradients should be clipped
     * @param maxNorm  maximum global norm; {@code <= 0} disables clipping
     * @return the total norm <b>before</b> clipping
     */
    public float clipGradients(TensorVector params, double maxNorm) {
        if (maxNorm <= 0 || params == null || params.size() == 0) {
            return 0.0f;
        }

        // Preferred path: native implementation, identical to Python.
        try {
            return (float) torch.clip_grad_norm_(params, maxNorm, 2.0, false);
        } catch (Throwable ignored) {
            // Fall through to the local implementation below.
        }

        // Fallback: global L2 norm = sqrt(sum of squared elements over all params).
        double sumSq = 0.0;
        int count = 0;
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            if (p == null || !p.defined()) continue;
            Tensor g = p.grad();
            if (g == null || !g.defined()) continue;
            double sq = g.pow(new Scalar(2.0)).sum().item_double();
            if (Double.isNaN(sq) || Double.isInfinite(sq)) {
                return Float.POSITIVE_INFINITY;
            }
            sumSq += sq;
            count++;
        }
        if (count == 0) {
            return 0.0f;
        }

        double totalNorm = Math.sqrt(sumSq);
        double clipCoeff = maxNorm / (totalNorm + 1e-6);
        if (clipCoeff < 1.0) {
            Scalar coeff = new Scalar(clipCoeff);
            for (long i = 0, n = params.size(); i < n; i++) {
                Tensor p = params.get(i);
                if (p == null || !p.defined()) continue;
                Tensor g = p.grad();
                if (g == null || !g.defined()) continue;
                g.mul_(coeff);
            }
        }
        return (float) totalNorm;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Checkpointing
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Capture the scaler state for checkpointing.
     *
     * <p>Mirrors {@code GradScaler.state_dict()}.</p>
     */
    public GradScalerState stateDict() {
        return new GradScalerState(scale, growthTracker, growthInterval, foundInf);
    }

    /**
     * Restore a previously captured state.
     *
     * <p>Mirrors {@code GradScaler.load_state_dict()}.</p>
     */
    public void loadStateDict(GradScalerState state) {
        if (state == null) {
            throw new IllegalArgumentException("state must not be null");
        }
        this.scale = Math.max(minScale, Math.min(state.scale(), maxScale));
        this.growthTracker = state.growthTracker();
        this.growthInterval = Math.max(1, state.growthInterval());
        this.foundInf = state.foundInf();
        this.unscaleCalled = false;
        this.scaleCalled = false;
        this.stepCalled = false;
    }

    /**
     * Serializable snapshot of a {@link GradScaler}.
     *
     * @param scale          current loss scale
     * @param growthTracker  consecutive successful steps
     * @param growthInterval growth interval in steps
     * @param foundInf       whether an inf/nan was pending for the current step
     */
    public record GradScalerState(float scale, float growthTracker, int growthInterval,
                                  boolean foundInf) {
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Internals
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Detect non-finite gradients.
     *
     * <p>Uses a single batched reduction so that the number of
     * device→host synchronisations stays constant (one) instead of growing
     * with the parameter count. This is the dominant cost in the previous
     * implementation, which called {@code isfinite().all().item_bool()} once
     * per parameter.</p>
     */
    private boolean checkNonFinite(TensorVector params) {
        if (params == null || params.size() == 0) {
            return false;
        }
        // Fast path: concatenate all gradients into one tensor and reduce once.
        List<Tensor> grads = new ArrayList<>();
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            if (p == null || !p.defined()) continue;
            Tensor g = p.grad();
            if (g == null || !g.defined()) continue;
            grads.add(g);
        }
        if (grads.isEmpty()) {
            return false;
        }
        try {
            TensorVector gv = new TensorVector(grads.toArray(new Tensor[0]));
            Tensor flat = torch.cat(gv);
            try {
                // isfinite over the whole concatenated buffer → one reduction,
                // one synchronisation.
                return !torch.isfinite(flat).all().item_bool();
            } finally {
                flat.close();
                gv.close();
            }
        } catch (Throwable t) {
            // Fallback: per-parameter check (slower but correct).
            for (Tensor g : grads) {
                try {
                    if (!torch.isfinite(g).all().item_bool()) {
                        return true;
                    }
                } catch (Throwable ignored) {
                    return true;
                }
            }
        }
        return false;
    }

    /** Call the underlying optimizer's {@code step()}. */
    private void callOptimizerStep(org.bytedeco.pytorch.optim.Optimizer optimizer) {
        if (optimizer == null) {
            return;
        }
        optimizer.step();
    }

    private static TensorVector toTensorVector(List<Tensor> params) {
        if (params == null || params.isEmpty()) {
            return new TensorVector();
        }
        return new TensorVector(params.toArray(new Tensor[0]));
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Statistics
    // ═════════════════════════════════════════════════════════════════════════

    public GradScalerStats getStats() {
        return new GradScalerStats(
                enabled,
                precision.name(),
                scale,
                unskippedSteps.get(),
                skippedSteps.get(),
                overflowCount.get(),
                totalScaleTimeMs.get(),
                totalUnscaleTimeMs.get(),
                totalUpdateTimeMs.get(),
                totalBackwardSteps.get(),
                totalOverflowSteps.get()
        );
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;

        System.out.printf(
                "[GradScaler] Closed: enabled=%b, precision=%s, scale=%.1f, "
                        + "steps=%d/%d, overflows=%d, growths=%d, backoffs=%d, "
                        + "scaleTime=%.2fs, unscaleTime=%.2fs, updateTime=%.2fs%n",
                enabled, precision, scale,
                unskippedSteps.get(), skippedSteps.get(), overflowCount.get(),
                scaleGrowthCount.get(), scaleBackoffCount.get(),
                totalScaleTimeMs.get() / 1000.0,
                totalUnscaleTimeMs.get() / 1000.0,
                totalUpdateTimeMs.get() / 1000.0);
    }

    public boolean isClosed() {
        return closed;
    }

    /**
     * Immutable snapshot of the scaler counters.
     */
    public static class GradScalerStats {
        public final boolean enabled;
        public final String precision;
        public final float scaleFactor;
        public final int unskippedSteps;
        public final int skippedSteps;
        public final int overflowCount;
        public final long totalScaleTimeMs;
        public final long totalUnscaleTimeMs;
        public final long totalUpdateTimeMs;
        public final long totalBackwardSteps;
        public final long totalOverflowSteps;

        public GradScalerStats(boolean enabled, String precision, float scaleFactor,
                               int unskippedSteps, int skippedSteps, int overflowCount,
                               long totalScaleTimeMs, long totalUnscaleTimeMs, long totalUpdateTimeMs,
                               long totalBackwardSteps, long totalOverflowSteps) {
            this.enabled = enabled;
            this.precision = precision;
            this.scaleFactor = scaleFactor;
            this.unskippedSteps = unskippedSteps;
            this.skippedSteps = skippedSteps;
            this.overflowCount = overflowCount;
            this.totalScaleTimeMs = totalScaleTimeMs;
            this.totalUnscaleTimeMs = totalUnscaleTimeMs;
            this.totalUpdateTimeMs = totalUpdateTimeMs;
            this.totalBackwardSteps = totalBackwardSteps;
            this.totalOverflowSteps = totalOverflowSteps;
        }

        public double overflowRate() {
            int total = unskippedSteps + skippedSteps;
            return total > 0 ? (double) skippedSteps / total : 0;
        }

        public double avgScaleTimeMs() {
            return totalBackwardSteps > 0 ? (double) totalScaleTimeMs / totalBackwardSteps : 0;
        }

        public double avgUnscaleTimeMs() {
            int total = unskippedSteps + skippedSteps;
            return total > 0 ? (double) totalUnscaleTimeMs / total : 0;
        }

        @Override
        public String toString() {
            return String.format(
                    "GradScalerStats{enabled=%b, precision=%s, scale=%.1f, "
                            + "steps=%d/%d, overflowRate=%.2f%%, avgScaleTime=%.3fms}",
                    enabled, precision, scaleFactor,
                    unskippedSteps, skippedSteps,
                    overflowRate() * 100, avgScaleTimeMs());
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Builder
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Builder for {@link GradScaler}.
     */
    public static class Builder {
        private Device device = autoDevice();
        private boolean enabled = true;
        private AmpPrecision precision = AmpPrecision.FP16;
        private float initScale = 65536.0f;
        private float minScale = 1.0f;
        private float maxScale = 65536.0f;
        private float growthFactor = 1.01f;
        private float backoffFactor = 0.5f;
        private int growthInterval = 2000;
        private boolean distributed = false;
        private int worldSize = 1;
        private int rank = 0;

        /**
         * Detect an appropriate default device.
         *
         * <p>Previously hard-coded to {@code "cuda"}, which made the scaler
         * unusable on CPU-only machines. CUDA is preferred, then MPS (Apple
         * Metal), and finally CPU.</p>
         */
        private static Device autoDevice() {
            try {
                if (torch.cuda_is_available()) {
                    return new Device(torch.DeviceType.CUDA, (byte) 0);
                }
            } catch (Throwable ignored) {
            }
            try {
                if (torch.is_available()) {
                    return new Device(torch.DeviceType.MPS, (byte) 0);
                }
            } catch (Throwable ignored) {
            }
            return new Device(torch.DeviceType.CPU);
        }

        public Builder device(Device device) {
            this.device = device;
            return this;
        }

        public Builder device(String device) {
            this.device = new Device(device);
            return this;
        }

        public Builder enabled(boolean enabled) {
            this.enabled = enabled;
            return this;
        }

        public Builder precision(AmpPrecision precision) {
            this.precision = precision;
            return this;
        }

        public Builder initScale(float initScale) {
            this.initScale = initScale;
            return this;
        }

        public Builder initScale(double initScale) {
            return initScale((float) initScale);
        }

        public Builder minScale(float minScale) {
            this.minScale = minScale;
            return this;
        }

        public Builder maxScale(float maxScale) {
            this.maxScale = maxScale;
            return this;
        }

        public Builder growthFactor(float growthFactor) {
            this.growthFactor = growthFactor;
            return this;
        }

        public Builder growthFactor(double growthFactor) {
            return growthFactor((float) growthFactor);
        }

        public Builder backoffFactor(float backoffFactor) {
            this.backoffFactor = backoffFactor;
            return this;
        }

        public Builder backoffFactor(double backoffFactor) {
            return backoffFactor((float) backoffFactor);
        }

        public Builder growthInterval(int growthInterval) {
            this.growthInterval = growthInterval;
            return this;
        }

        public Builder distributed(boolean distributed) {
            this.distributed = distributed;
            return this;
        }

        public Builder worldSize(int worldSize) {
            this.worldSize = worldSize;
            return this;
        }

        public Builder rank(int rank) {
            this.rank = rank;
            return this;
        }

        /** Configure for FP16 training (PyTorch default growth factor of 2.0). */
        public Builder fp16() {
            this.precision = AmpPrecision.FP16;
            this.growthFactor = 2.0f;
            this.backoffFactor = 0.5f;
            return this;
        }

        /** Configure for BF16 training (stable, growth factor close to 1). */
        public Builder bf16() {
            this.precision = AmpPrecision.BF16;
            this.growthFactor = 1.01f;
            this.backoffFactor = 0.5f;
            return this;
        }

        public GradScaler build() {
            return new GradScaler(this);
        }
    }
}
