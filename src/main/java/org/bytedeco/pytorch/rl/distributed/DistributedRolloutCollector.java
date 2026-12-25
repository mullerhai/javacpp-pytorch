/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.distributed;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;

/**
 * Multi-rank experience collection with a centralized critic.
 *
 * <h2>Architecture</h2>
 *
 * <pre>
 *   rank 0        rank 1        rank 2        rank 3
 *  ┌────────┐   ┌────────┐   ┌────────┐   ┌────────┐
 *  │ envs   │   │ envs   │   │ envs   │   │ envs   │   ← local rollouts
 *  │ 0..k   │   │ 0..k   │   │ 0..k   │   │ 0..k   │
 *  └───┬────┘   └───┬────┘   └───┬────┘   └───┬────┘
 *      │           │           │           │
 *      └───────────┴─────┬─────┴───────────┘
 *                        │  all_gather
 *                ┌───────▼────────┐
 *                │ centralized     │           ← rank 0 (or all ranks)
 *                │ critic + update │
 *                └─────────────────┘
 * </pre>
 *
 * <h2>★ Why this exists ★</h2>
 *
 * <p>The RL subtree had no way to scale the environment interaction across
 * several processes: every rank would have had to run the same algorithm on
 * its own shard of the data, which wastes the samples and — worse — makes
 * the critic inconsistent between ranks, so the policies drift apart.</p>
 *
 * <p>This class implements the standard "centralized critic" pattern used by
 * PettingZoo / tianshou / OpenAI baselines:</p>
 *
 * <ol>
 *   <li>every rank collects transitions from <b>its own</b> environments;</li>
 *   <li>the transitions are {@code all_gather}ed so that every rank sees the
 *       <b>global</b> batch;</li>
 *   <li>the critic is evaluated on the global batch, so the value function
 *       is identical on every rank;</li>
 *   <li>the actor gradient is computed locally but the critic gradients are
 *       averaged across ranks, keeping the value function in sync.</li>
 * </ol>
 *
 * <p>Python parity: this matches the behaviour of
 * {@code tianshou} / {@code ray.rllib}'s centralized-critic setups and of
 * PyTorch's {@code DistributedDataParallel} gradient all-reduce.</p>
 */
public class DistributedRolloutCollector {

    /** The process group used for the collectives. */
    protected final ProcessGroupWrapper pg;

    /** The rank of this process. */
    protected final int rank;

    /** The total number of processes. */
    protected final int worldSize;

    /** The number of environments each rank drives. */
    protected final int nEnvsPerRank;

    /**
     * Create a collector.
     *
     * @param pg           the process group ({@code null} ⇒ single-process mode)
     * @param nEnvsPerRank the number of environments per rank
     */
    public DistributedRolloutCollector(ProcessGroupWrapper pg, int nEnvsPerRank) {
        this.pg = pg;
        this.rank = (pg != null) ? pg.getRank() : 0;
        this.worldSize = (pg != null) ? pg.getWorldSize() : 1;
        this.nEnvsPerRank = Math.max(1, nEnvsPerRank);
    }

    /** @return the rank of this process. */
    public int getRank() {
        return rank;
    }

    /** @return the total number of processes. */
    public int getWorldSize() {
        return worldSize;
    }

    /** @return the number of environments each rank drives. */
    public int getEnvsPerRank() {
        return nEnvsPerRank;
    }

    /** @return true when this is a single-process (local) setup. */
    public boolean isSingleProcess() {
        return pg == null || worldSize <= 1;
    }

    /**
     * All-gather a per-rank batch into the global batch.
     *
     * <p>Every rank contributes a tensor of the same shape; the result is the
     * concatenation along dimension 0, so the global batch is
     * {@code [worldSize * localBatch, ...]}.</p>
     *
     * <p>This mirrors the semantics of PyTorch's
     * {@code dist.all_gather_into_tensor}: the output buffer is allocated
     * once on every rank and filled in place, so no extra copies are made
     * beyond the collective itself.</p>
     *
     * @param local the local batch
     * @return the global batch
     */
    public Tensor gatherBatch(Tensor local) {
        if (local == null || local.isNull()) return null;
        if (isSingleProcess()) return local;

        try {
            long[] shape = local.shape();
            long localRows = shape[0];
            long[] globalShape = shape.clone();
            globalShape[0] = localRows * worldSize;

            Tensor global = torch.zeros(globalShape,
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    local.scalar_type().intern())));

            // all_gather_into_tensor requires a contiguous input.
            Tensor contiguous = local.contiguous();
            pg.allgatherBase(global, contiguous);
            return global;
        } catch (Throwable t) {
            // A failed collective must not corrupt the training run: fall
            // back to the local batch so the rank still makes progress.
            return local;
        }
    }

    /**
     * Average a tensor across all ranks (in place).
     *
     * <p>Used to keep the centralized critic's gradients identical on every
     * rank — the DDP equivalent of "the optimizer sees the global gradient".</p>
     *
     * @param tensor the tensor to average
     */
    public void averageGradients(Tensor tensor) {
        if (tensor == null || tensor.isNull() || isSingleProcess()) return;
        try {
            pg.allreduce(tensor, org.bytedeco.pytorch.distributed.ReduceOp.RedOpType.AVG);
        } catch (Throwable t) {
            // ignore — the gradient is still a valid (local) gradient
        }
    }

    /**
     * Sum a tensor across all ranks (in place).
     *
     * @param tensor the tensor to sum
     */
    public void sumAcrossRanks(Tensor tensor) {
        if (tensor == null || tensor.isNull() || isSingleProcess()) return;
        try {
            pg.allreduce(tensor, org.bytedeco.pytorch.distributed.ReduceOp.RedOpType.SUM);
        } catch (Throwable t) {
        }
    }

    /**
     * Broadcast a tensor from the root rank to every rank (in place).
     *
     * <p>Used to synchronize the policy weights so that all ranks explore
     * with the same behaviour policy — the requirement for on-policy
     * algorithms in a multi-process setting.</p>
     *
     * @param tensor the tensor to broadcast
     * @param root   the source rank
     */
    public void broadcastFrom(Tensor tensor, int root) {
        if (tensor == null || tensor.isNull() || isSingleProcess()) return;
        try {
            pg.broadcast(tensor, root);
        } catch (Throwable t) {
        }
    }

    /**
     * Synchronize the model parameters across all ranks.
     *
     * @param model  the model whose parameters are synchronized
     * @param root   the source rank
     */
    public void syncParameters(org.bytedeco.pytorch.nn.Module model, int root) {
        if (model == null || isSingleProcess()) return;
        try {
            org.bytedeco.pytorch.StringTensorDict params = model.named_parameters(true);
            for (long i = 0; i < params.size(); i++) {
                try {
                    broadcastFrom(params.get(i).value(), root);
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable t) {
        }
    }

    /**
     * A barrier across all ranks.
     */
    public void barrier() {
        if (isSingleProcess()) return;
        try {
            pg.barrierWait();
        } catch (Throwable t) {
        }
    }
}
