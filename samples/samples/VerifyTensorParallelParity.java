/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.global.torch;

/**
 * Verifies that the Megatron tensor-parallel layers produce exactly the same
 * numbers as the equivalent single-process layers.
 *
 * <p>Runs {@code worldSize} JVMs over a Gloo {@code FileStore}; each rank owns
 * one shard of the weight and the collective results are compared against a
 * single-process reference computed in the same process.
 */
public final class VerifyTensorParallelParity {

    private VerifyTensorParallelParity() {}

    private static final int IN = 16;
    private static final int OUT = 32;
    private static final int BATCH = 4;
    private static final int SEQ = 32;
    private static final int HIDDEN = 32;
    private static final int HEADS = 4;
    private static final long SEED = 4242L;

    private static final java.util.List<String> CHECKS = new java.util.ArrayList<>();

    private static void check(String name, boolean ok, String detail) {
        CHECKS.add((ok ? "  \u2713 " : "  \u2717 ") + name + "  " + detail);
        System.out.println((ok ? "  \u2713 " : "  \u2717 ") + name + "  " + detail);
        System.out.flush();
    }

    public static void main(String[] args) throws Exception {
        int rank = Integer.parseInt(args[0]);
        int worldSize = Integer.parseInt(args[1]);
        String storePath = args[2];

        System.out.println("=== rank " + rank + "/" + worldSize + " ===");

        try (org.bytedeco.pytorch.distributed.DistributedStore store =
                     org.bytedeco.pytorch.distributed.DistributedStore.create(
                             new org.bytedeco.pytorch.distributed.DistributedStore.Options()
                                     .type(org.bytedeco.pytorch.distributed.enums.StoreType.FILE)
                                     .fileStorePath(storePath)
                                     .timeout(60_000),
                             rank, worldSize);
             ProcessGroupWrapper pg = ProcessGroupWrapper.create(
                     new ProcessGroupWrapper.Options()
                             .backend(org.bytedeco.pytorch.distributed.enums.BackendType.GLOO)
                             .timeout(60_000),
                     rank, worldSize, store)) {

            check("real collective backend is active", !pg.isBackendUnavailable(),
                    "backend=" + pg.getBackendName());

            runColumnParallel(pg, rank, worldSize);
            runRowParallel(pg, rank, worldSize);
            runAttention(pg, rank, worldSize);
            runVocabEmbedding(pg, rank, worldSize);
        }

        long fail = CHECKS.stream().filter(c -> c.startsWith("  \u2717 ")).count();
        System.out.println("RANK " + rank + " DONE fail=" + fail);
        System.exit(fail == 0 ? 0 : 1);
    }

    // ── Column parallel ────────────────────────────────────────────────────

    private static void runColumnParallel(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- ColumnParallelLinear parity --");
        try {
            // Reference: plain Linear with the same weights.
            torch.manual_seed(SEED);
            org.bytedeco.pytorch.nn.modules.LinearImpl ref =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(IN, OUT);
            Tensor refW = ref.weight().detach().clone();
            Tensor refB = ref.bias().detach().clone();

            // Build the TP layer and copy this rank's shard of the reference weight.
            org.bytedeco.pytorch.distributed.MegatronTensorParallel.ColumnParallelLinear tp =
                    new org.bytedeco.pytorch.distributed.MegatronTensorParallel.ColumnParallelLinear(
                            IN, OUT, pg, rank, worldSize, true, true);
            long localOut = OUT / worldSize;
            long start = (long) rank * localOut;
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                Tensor w = tp.localLinear().weight();
                Tensor wSlice = refW.narrow(0, start, localOut);
                w.copy_(wSlice);
                Tensor b = tp.localLinear().bias();
                if (b != null && !b.isNull()) {
                    Tensor bSlice = refB.narrow(0, start, localOut);
                    b.copy_(bSlice);
                }
            }

            Tensor x = buildInput(BATCH, IN);
            Tensor got = tp.forward(x);
            Tensor want = ref.forward(x);

            double err = maxAbsDiff(got, want);
            check("ColumnParallelLinear output == single-process", err < 1e-5, "maxAbsDiff=" + err);
        } catch (Throwable t) {
            check("ColumnParallelLinear output == single-process", false, "exception: " + t);
        }
    }

    // ── Row parallel ───────────────────────────────────────────────────────

    private static void runRowParallel(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- RowParallelLinear parity --");
        try {
            torch.manual_seed(SEED);
            org.bytedeco.pytorch.nn.modules.LinearImpl ref =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(IN, OUT);
            Tensor refW = ref.weight().detach().clone();
            Tensor refB = ref.bias().detach().clone();

            org.bytedeco.pytorch.distributed.MegatronTensorParallel.RowParallelLinear tp =
                    new org.bytedeco.pytorch.distributed.MegatronTensorParallel.RowParallelLinear(
                            IN, OUT, pg, rank, worldSize, false, true);
            long localIn = IN / worldSize;
            long start = (long) rank * localIn;
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                // Row parallel: weight is [out, localIn]; take columns [start, start+localIn)
                Tensor w = tp.localLinear().weight();
                Tensor wSlice = refW.narrow(1, start, localIn);
                w.copy_(wSlice);
                // Bias is replicated and added after the all-reduce → every rank
                // holds the SAME bias (not zeroed on non-zero ranks).
                Tensor b = tp.bias();
                if (b != null && !b.isNull()) {
                    b.copy_(refB);
                }
            }

            Tensor x = buildInput(BATCH, IN);
            Tensor got = tp.forward(x);
            Tensor want = ref.forward(x);

            double err = maxAbsDiff(got, want);
            check("RowParallelLinear output == single-process", err < 1e-5, "maxAbsDiff=" + err);
        } catch (Throwable t) {
            check("RowParallelLinear output == single-process", false, "exception: " + t);
        }
    }

    // ── Attention ──────────────────────────────────────────────────────────

    private static void runAttention(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- TensorParallelAttention parity --");
        try {
            torch.manual_seed(SEED);
            org.bytedeco.pytorch.distributed.MegatronTensorParallel.TensorParallelAttention attn =
                    new org.bytedeco.pytorch.distributed.MegatronTensorParallel.TensorParallelAttention(
                            HIDDEN, HEADS, pg, rank, worldSize);

            // Reference: dense attention with the same (replicated) weights.
            // Megatron's QKV / output projections are bias-free, so the
            // reference must use bias-free Linears as well.
            torch.manual_seed(SEED);
            org.bytedeco.pytorch.nn.modules.LinearImpl refQkv =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(HIDDEN, 3 * HIDDEN)
                                    .bias(false));
            org.bytedeco.pytorch.nn.modules.LinearImpl refWo =
                    new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(HIDDEN, HIDDEN)
                                    .bias(false));

            long localHeads = HEADS / worldSize;
            long headDim = HIDDEN / HEADS;
            long localQkv = localHeads * headDim * 3;

            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                // QKV weights are laid out as [Q(heads), K(heads), V(heads)].
                // The local shard covers localHeads heads of Q, then K, then V.
                Tensor refQkvW = refQkv.weight().detach();
                Tensor tpQkvW = attn.qkv().localLinear().weight();
                copyQkvShard(refQkvW, tpQkvW, headDim, localHeads, rank, HEADS);

                // Output projection: row parallel over in-features (local heads * headDim)
                Tensor refWoW = refWo.weight().detach();
                Tensor tpWoW = attn.outputProjection().localLinear().weight();
                long woStart = (long) rank * localHeads * headDim;
                tpWoW.copy_(refWoW.narrow(1, woStart, localHeads * headDim));
            }

            Tensor x = buildInput3D(BATCH, SEQ, HIDDEN);
            Tensor got = attn.forward(x);

            // Reference forward (dense attention)
            Tensor want = referenceAttention(x, refQkv, refWo, HEADS, headDim);

            double err = maxAbsDiff(got, want);
            check("TensorParallelAttention output == single-process", err < 1e-4, "maxAbsDiff=" + err);
        } catch (Throwable t) {
            check("TensorParallelAttention output == single-process", false, "exception: " + t);
        }
    }

    /**
     * Copy this rank's slice of the fused QKV weight.
     *
     * <p>Global layout: {@code [Q(heads*headDim), K(heads*headDim), V(heads*headDim)]}.
     * Local layout (this rank): {@code [Q_local, K_local, V_local]} where each
     * local block holds {@code localHeads} heads of the corresponding global block.</p>
     */
    private static void copyQkvShard(Tensor refW, Tensor tpW, long headDim, long localHeads,
                                     int rank, int numHeads) {
        long globalBlock = numHeads * headDim;
        long localBlock = localHeads * headDim;
        for (int g = 0; g < 3; g++) {
            long globalOff = g * globalBlock + (long) rank * localBlock;
            long localOff = g * localBlock;
            tpW.narrow(0, localOff, localBlock)
                    .copy_(refW.narrow(0, globalOff, localBlock));
        }
    }

    private static Tensor referenceAttention(Tensor x,
                                             org.bytedeco.pytorch.nn.modules.LinearImpl qkv,
                                             org.bytedeco.pytorch.nn.modules.LinearImpl wo,
                                             int numHeads, long headDim) {
        long b = x.sizes().get(0);
        long s = x.sizes().get(1);
        Tensor qkvOut = qkv.forward(x);
        Tensor q = qkvOut.narrow(-1, 0, numHeads * headDim);
        Tensor k = qkvOut.narrow(-1, numHeads * headDim, numHeads * headDim);
        Tensor v = qkvOut.narrow(-1, 2 * numHeads * headDim, numHeads * headDim);
        q = q.reshape(b, s, numHeads, headDim).transpose(1, 2);
        k = k.reshape(b, s, numHeads, headDim).transpose(1, 2);
        v = v.reshape(b, s, numHeads, headDim).transpose(1, 2);
        Tensor scores = torch.matmul(q, k.transpose(-2, -1)).mul_(new Scalar(1.0 / Math.sqrt(headDim)));
        Tensor ctx = torch.matmul(scores.softmax(-1), v);
        ctx = ctx.transpose(1, 2).reshape(b, s, numHeads * headDim);
        return wo.forward(ctx);
    }

    // ── Vocab parallel embedding ───────────────────────────────────────────

    private static void runVocabEmbedding(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- VocabParallelEmbedding parity --");
        try {
            int vocab = 16;
            int dim = 8;
            torch.manual_seed(SEED);
            org.bytedeco.pytorch.nn.modules.EmbeddingImpl ref =
                    new org.bytedeco.pytorch.nn.modules.EmbeddingImpl(vocab, dim);
            Tensor refW = ref.weight().detach().clone();

            org.bytedeco.pytorch.distributed.MegatronTensorParallel.VocabParallelEmbedding tp =
                    new org.bytedeco.pytorch.distributed.MegatronTensorParallel.VocabParallelEmbedding(
                            vocab, dim, pg, rank, worldSize);
            long localVocab = tp.localVocab();
            long start = tp.startVocab();
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                tp.localEmbedding().weight().copy_(refW.narrow(0, start, localVocab));
            }

            Tensor ids = torch.tensor(new long[]{0, 3, 5, 7, 11, 15});
            Tensor got = tp.forward(ids);
            Tensor want = ref.forward(ids);

            double err = maxAbsDiff(got, want);
            check("VocabParallelEmbedding output == single-process", err < 1e-5, "maxAbsDiff=" + err);
        } catch (Throwable t) {
            check("VocabParallelEmbedding output == single-process", false, "exception: " + t);
        }
    }

    // ── helpers ────────────────────────────────────────────────────────────

    private static Tensor buildInput3D(int rows, int seq, int cols) {
        Tensor x = torch.zeros(new long[]{rows, seq, cols});
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < seq; j++) {
                for (int k = 0; k < cols; k++) {
                    x.narrow(0, i, 1).narrow(1, j, 1).narrow(2, k, 1)
                            .fill_(new Scalar((double) ((i * 13 + j * 7 + k * 3) % 11)));
                }
            }
        }
        return x;
    }

    private static Tensor buildInput(int rows, int cols) {
        Tensor x = torch.zeros(new long[]{rows, cols});
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                x.narrow(0, i, 1).narrow(1, j, 1).fill_(new Scalar((double) ((i * 13 + j * 7) % 11)));
            }
        }
        return x;
    }

    private static double maxAbsDiff(Tensor a, Tensor b) {
        if (a == null || b == null) return Double.NaN;
        if (a.numel() != b.numel()) return Double.POSITIVE_INFINITY;
        long n = a.numel();
        double worst = 0.0;
        Tensor af = a.detach().reshape(-1);
        Tensor bf = b.detach().reshape(-1);
        for (long i = 0; i < n; i++) {
            double d = Math.abs(af.get(i).item_double() - bf.get(i).item_double());
            if (d > worst) worst = d;
        }
        return worst;
    }
}
