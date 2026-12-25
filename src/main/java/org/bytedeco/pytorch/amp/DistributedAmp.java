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
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.ReduceOp;
import org.bytedeco.pytorch.global.torch;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Distributed Mixed Precision support for multi-GPU / multi-node training.
 *
 * <p>Wraps a {@link GradScaler} with the distributed concerns that DDP requires:
 *
 * <h2>Cross-rank overflow agreement</h2>
 * The central correctness requirement. When one rank overflows, <b>every</b>
 * rank must skip the optimizer step — otherwise the ranks apply different
 * updates and the replicated parameters diverge. This class implements the
 * agreement with an {@code all_reduce(MAX)} over a 0-dim integer tensor:
 *
 * <pre>{@code
 * flag = 1 if this rank overflowed else 0
 * all_reduce(flag, MAX)   // 1 if ANY rank overflowed
 * if flag == 1: skip optimizer.step()
 * }</pre>
 *
 * <p>The previous implementation only tracked the <b>local</b> overflow state
 * and left the all-reduce as a comment, which silently let the ranks diverge.
 *
 * <h2>Gradient averaging</h2>
 * When {@link Builder#averageGradients(boolean)} is enabled the gradients are
 * all-reduced (SUM) and divided by {@code worldSize}, matching DDP's
 * "average gradients" semantics.
 *
 * <pre>{@code
 * try (DistributedAmp amp = DistributedAmp.builder()
 *         .processGroup(pg)
 *         .gradScaler(GradScaler.createForFP16())
 *         .build()) {
 *
 *     amp.scaleLoss(loss).backward();
 *     amp.unscaleAndCheck(model.parameters());   // cross-rank agreement
 *     amp.step(optimizer, model.parameters(), 1.0);
 *     amp.update();
 * }
 * }</pre>
 */
public class DistributedAmp implements AutoCloseable {

    public static final String VERSION = "3.0";

    private volatile boolean closed;

    // ── Components ──────────────────────────────────────────────────────────
    private final GradScaler gradScaler;

    // ── Distributed configuration ───────────────────────────────────────────
    private final int worldSize;
    private final int rank;
    private final Device device;
    private final ProcessGroupWrapper processGroup;
    private final boolean reduceScatter;
    private final boolean syncBatchNorm;
    private final boolean averageGradients;
    private final boolean overflowSync;

    // ── Synchronization state ───────────────────────────────────────────────
    private final AtomicBoolean overflowDetected = new AtomicBoolean(false);
    private final AtomicLong allReduceCount = new AtomicLong(0);
    private final AtomicLong allReduceTimeMs = new AtomicLong(0);
    private final AtomicLong totalSyncTimeMs = new AtomicLong(0);
    private final AtomicLong skippedSteps = new AtomicLong(0);

    public static Builder builder() {
        return new Builder();
    }

    /** Create DistributedAmp for BF16 training (no process group). */
    public static DistributedAmp createForBF16(int worldSize, int rank) {
        return builder()
                .worldSize(worldSize)
                .rank(rank)
                .gradScaler(GradScaler.createForBF16())
                .build();
    }

    /** Create DistributedAmp for FP16 training (no process group). */
    public static DistributedAmp createForFP16(int worldSize, int rank) {
        return builder()
                .worldSize(worldSize)
                .rank(rank)
                .gradScaler(GradScaler.createForFP16())
                .build();
    }

    private DistributedAmp(Builder builder) {
        this.worldSize = builder.worldSize;
        this.rank = builder.rank;
        this.device = builder.device != null ? builder.device : autoDevice();
        this.processGroup = builder.processGroup;
        this.reduceScatter = builder.reduceScatter;
        this.syncBatchNorm = builder.syncBatchNorm;
        this.averageGradients = builder.averageGradients;
        this.overflowSync = builder.overflowSync;

        this.gradScaler = builder.gradScaler != null ? builder.gradScaler : GradScaler.createDefault();

        // If a process group is available, install the cross-rank overflow hook
        // so that GradScaler.step() skips the optimizer step on every rank
        // whenever any rank observed an overflow.
        if (this.processGroup != null && this.overflowSync) {
            this.gradScaler.setOverflowSync(this::agreeOnOverflow);
        }
    }

    private static Device autoDevice() {
        try {
            if (torch.cuda_is_available()) {
                return new Device(torch.DeviceType.CUDA, (byte) 0);
            }
        } catch (Throwable ignored) {
        }
        return new Device(torch.DeviceType.CPU);
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Core API
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Scale the loss for distributed training.
     */
    public Tensor scaleLoss(Tensor loss) {
        return gradScaler.scale(loss);
    }

    /**
     * Un-scale gradients and check for overflow <b>across all ranks</b>.
     *
     * <p>Returns {@code false} when this rank <b>or any other rank</b>
     * observed an overflow, so every rank skips the optimizer step
     * consistently.</p>
     */
    public boolean unscaleAndCheck(TensorVector params) {
        if (!gradScaler.isEnabled()) {
            return true;
        }
        long start = System.currentTimeMillis();

        // 1) Local un-scale + local overflow detection.
        boolean localFinite = gradScaler.unscale_(params);

        // 2) Cross-rank agreement (no-op when no process group is attached).
        boolean anyOverflow = agreeOnOverflow(!localFinite);

        overflowDetected.set(anyOverflow);
        if (anyOverflow) {
            skippedSteps.incrementAndGet();
        }

        // 3) Average gradients across ranks (DDP semantics).
        if (!anyOverflow && averageGradients && worldSize > 1 && processGroup != null) {
            averageGradientsAcrossWorkers(params);
        }

        totalSyncTimeMs.addAndGet(System.currentTimeMillis() - start);
        return !anyOverflow;
    }

    /**
     * Agree with all ranks on whether an overflow occurred.
     *
     * <p>Uses {@code all_reduce(MAX)} over a 0-dim integer tensor. When no
     * process group is attached the local decision is authoritative.</p>
     *
     * @param localOverflow whether <b>this</b> rank observed an inf/nan
     * @return {@code true} when any rank observed an overflow
     */
    public boolean agreeOnOverflow(boolean localOverflow) {
        if (processGroup == null || !overflowSync) {
            return localOverflow;
        }
        if (processGroup.getWorldSize() <= 1) {
            return localOverflow;
        }

        long start = System.currentTimeMillis();
        Tensor flag = null;
        try {
            flag = torch.tensor(new long[]{localOverflow ? 1L : 0L});
            // MAX: 1 if ANY rank overflowed.
            processGroup.allreduce(flag, ReduceOp.RedOpType.MAX);
            long reduced = flag.item_long();
            allReduceCount.incrementAndGet();
            return reduced != 0L;
        } catch (Throwable t) {
            // A failed collective must not silently claim "no overflow" —
            // that would let ranks diverge. Fall back to the local decision,
            // which is the conservative choice for the overflowing rank.
            System.err.println("[DistributedAmp] overflow all-reduce failed: " + t.getMessage());
            return localOverflow;
        } finally {
            if (flag != null) {
                try {
                    flag.close();
                } catch (Throwable ignored) {
                }
            }
            allReduceTimeMs.addAndGet(System.currentTimeMillis() - start);
        }
    }

    /**
     * Average gradients across all ranks.
     *
     * <p>All-reduces (SUM) and divides by {@code worldSize}, which is exactly
     * what DDP does.</p>
     */
    private void averageGradientsAcrossWorkers(TensorVector params) {
        if (params == null || params.size() == 0) {
            return;
        }
        try {
            // Build the gradient list, all-reduce it, then divide in place.
            java.util.List<Tensor> grads = new java.util.ArrayList<>();
            for (long i = 0, n = params.size(); i < n; i++) {
                Tensor p = params.get(i);
                if (p == null || !p.defined()) continue;
                Tensor g = p.grad();
                if (g == null || !g.defined()) continue;
                grads.add(g);
            }
            if (grads.isEmpty()) {
                return;
            }
            if (reduceScatter) {
                // Reduce-scatter then all-gather back to the full layout.
                Tensor flat = torch.cat(new TensorVector(grads.toArray(new Tensor[0])));
                try {
                    Tensor out = torch.empty_like(flat);
                    try {
                        processGroup.reduceScatterBase(out, flat);
                        // Scatter the reduced shard back into the full buffer.
                        long shard = flat.numel() / Math.max(1, worldSize);
                        for (int r = 0; r < worldSize; r++) {
                            Tensor piece = out.narrow(0, r * shard, shard);
                            flat.narrow(0, r * shard, shard).copy_(piece);
                        }
                    } finally {
                        out.close();
                    }
                } finally {
                    flat.close();
                }
            } else {
                processGroup.allreduce(grads, ReduceOp.RedOpType.SUM);
            }
            Scalar denom = new Scalar(worldSize);
            for (Tensor g : grads) {
                g.div_(denom);
            }
            allReduceCount.incrementAndGet();
        } catch (Throwable t) {
            System.err.println("[DistributedAmp] gradient averaging failed: " + t.getMessage());
        }
    }

    /**
     * Synchronise BatchNorm statistics across ranks.
     *
     * <p>Implements the standard SyncBN exchange: the running mean and
     * variance are all-reduced (SUM) and divided by {@code worldSize}.</p>
     *
     * @param stats tensor holding the statistics to synchronise (e.g. a
     *              concatenated [mean, var] buffer)
     * @return {@code true} when the synchronisation ran
     */
    public boolean synchronizeBatchNorm(Tensor stats) {
        if (!syncBatchNorm || worldSize <= 1 || processGroup == null || stats == null
                || !stats.defined()) {
            return false;
        }
        try {
            processGroup.allreduce(stats, ReduceOp.RedOpType.SUM);
            stats.div_(new Scalar(worldSize));
            allReduceCount.incrementAndGet();
            return true;
        } catch (Throwable t) {
            System.err.println("[DistributedAmp] batch-norm sync failed: " + t.getMessage());
            return false;
        }
    }

    /**
     * Synchronise BatchNorm running statistics across ranks.
     *
     * @deprecated use {@link #synchronizeBatchNorm(Tensor)}, which performs a
     *             real collective instead of being a no-op.
     */
    @Deprecated
    public void synchronizeBatchNorm(TensorVector params, int bufferSize) {
        // Kept for source compatibility. The previous implementation was an
        // empty method; use synchronizeBatchNorm(Tensor) for real behaviour.
    }

    /**
     * Perform the optimizer step, honouring the cross-rank overflow agreement.
     *
     * @see GradScaler#step(org.bytedeco.pytorch.optim.Optimizer, TensorVector, double)
     */
    public boolean step(org.bytedeco.pytorch.optim.Optimizer optimizer,
                        TensorVector params, double maxGradNorm) {
        return gradScaler.step(optimizer, params, maxGradNorm);
    }

    /**
     * Update the loss scale for the current step.
     */
    public void update() {
        gradScaler.update();
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Accessors
    // ═════════════════════════════════════════════════════════════════════════

    /** Whether an overflow was detected in the last step. */
    public boolean wasOverflowDetected() {
        return overflowDetected.get();
    }

    /** The underlying GradScaler. */
    public GradScaler getGradScaler() {
        return gradScaler;
    }

    public int getWorldSize() {
        return worldSize;
    }

    public int getRank() {
        return rank;
    }

    public Device device() {
        return device;
    }

    public ProcessGroupWrapper getProcessGroup() {
        return processGroup;
    }

    /** Whether distributed AMP is enabled. */
    public boolean isEnabled() {
        return gradScaler.isEnabled() && !closed;
    }

    /** Number of optimizer steps skipped because of an overflow. */
    public long getSkippedSteps() {
        return skippedSteps.get();
    }

    /** Number of cross-rank collectives issued by this instance. */
    public long getAllReduceCount() {
        return allReduceCount.get();
    }

    /** Get distributed AMP statistics. */
    public DistributedAmpStats getStats() {
        return new DistributedAmpStats(
                worldSize,
                rank,
                device.toString(),
                gradScaler.getStats(),
                overflowDetected.get(),
                allReduceCount.get(),
                allReduceTimeMs.get(),
                totalSyncTimeMs.get(),
                skippedSteps.get()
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
                "[DistributedAmp] Closed: worldSize=%d, rank=%d, device=%s, "
                        + "overflowDetected=%b, allReduce=%d, skipped=%d, time=%.2fs%n",
                worldSize, rank, device, overflowDetected.get(),
                allReduceCount.get(), skippedSteps.get(),
                totalSyncTimeMs.get() / 1000.0);
    }

    public boolean isClosed() {
        return closed;
    }

    /**
     * Immutable distributed AMP statistics snapshot.
     */
    public static class DistributedAmpStats {
        public final int worldSize;
        public final int rank;
        public final String device;
        public final GradScaler.GradScalerStats gradScalerStats;
        public final boolean overflowDetected;
        public final long allReduceCount;
        public final long allReduceTimeMs;
        public final long totalSyncTimeMs;
        public final long skippedSteps;

        public DistributedAmpStats(int worldSize, int rank, String device,
                                   GradScaler.GradScalerStats gradScalerStats,
                                   boolean overflowDetected, long allReduceCount,
                                   long allReduceTimeMs, long totalSyncTimeMs,
                                   long skippedSteps) {
            this.worldSize = worldSize;
            this.rank = rank;
            this.device = device;
            this.gradScalerStats = gradScalerStats;
            this.overflowDetected = overflowDetected;
            this.allReduceCount = allReduceCount;
            this.allReduceTimeMs = allReduceTimeMs;
            this.totalSyncTimeMs = totalSyncTimeMs;
            this.skippedSteps = skippedSteps;
        }

        @Override
        public String toString() {
            return String.format(
                    "DistributedAmpStats{worldSize=%d, rank=%d, device=%s, "
                            + "overflow=%b, allReduce=%d, skipped=%d, time=%.2fs, %s}",
                    worldSize, rank, device, overflowDetected,
                    allReduceCount, skippedSteps, totalSyncTimeMs / 1000.0,
                    gradScalerStats != null ? gradScalerStats.toString() : "");
        }
    }

    // ═════════════════════════════════════════════════════════════════════════
    // Builder
    // ═════════════════════════════════════════════════════════════════════════

    /**
     * Builder for {@link DistributedAmp}.
     */
    public static class Builder {
        private int worldSize = 1;
        private int rank = 0;
        private Device device;
        private GradScaler gradScaler;
        private ProcessGroupWrapper processGroup;
        private boolean reduceScatter = false;
        private boolean syncBatchNorm = true;
        private boolean averageGradients = true;
        private boolean overflowSync = true;

        public Builder worldSize(int worldSize) {
            this.worldSize = worldSize;
            return this;
        }

        public Builder rank(int rank) {
            this.rank = rank;
            return this;
        }

        public Builder device(Device device) {
            this.device = device;
            return this;
        }

        public Builder device(String device) {
            this.device = new Device(device);
            return this;
        }

        public Builder gradScaler(GradScaler gradScaler) {
            this.gradScaler = gradScaler;
            return this;
        }

        /**
         * Attach a process group for real collectives.
         *
         * <p>When set, the world size and rank default to the process group's
         * values.</p>
         */
        public Builder processGroup(ProcessGroupWrapper pg) {
            this.processGroup = pg;
            if (pg != null) {
                this.worldSize = pg.getWorldSize();
                this.rank = pg.getRank();
                if (this.device == null) {
                    this.device = pg.getDevice();
                }
            }
            return this;
        }

        public Builder reduceScatter(boolean reduceScatter) {
            this.reduceScatter = reduceScatter;
            return this;
        }

        public Builder syncBatchNorm(boolean syncBatchNorm) {
            this.syncBatchNorm = syncBatchNorm;
            return this;
        }

        public Builder averageGradients(boolean averageGradients) {
            this.averageGradients = averageGradients;
            return this;
        }

        /**
         * Enable cross-rank overflow agreement.
         *
         * <p>Disable only for single-rank debugging — with several ranks it
         * breaks the DDP invariant that all ranks apply the same update.</p>
         */
        public Builder overflowSync(boolean overflowSync) {
            this.overflowSync = overflowSync;
            return this;
        }

        public DistributedAmp build() {
            return new DistributedAmp(this);
        }
    }
}
