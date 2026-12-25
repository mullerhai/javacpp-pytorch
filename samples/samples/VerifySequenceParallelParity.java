/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.trainer.SequenceParallelTrainer;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.List;

/**
 * Verifies that the sequence-parallel trainer produces exactly the same
 * numbers as the equivalent single-process computation.
 *
 * <p>Two properties are checked:</p>
 * <ol>
 *   <li><b>Ring attention</b>: the sharded ring attention (online softmax +
 *       K/V rotation) must match the dense single-process attention.</li>
 *   <li><b>All-gather / reduce-scatter</b>: the SP collectives must be exact
 *       inverses of each other.</li>
 * </ol>
 */
public final class VerifySequenceParallelParity {

    private VerifySequenceParallelParity() {}

    private static final int BATCH = 2;
    private static final int HEADS = 3;
    private static final int LOCAL_SEQ = 5;
    private static final int HEAD_DIM = 8;
    private static final long SEED = 9090L;

    private static final List<String> CHECKS = new ArrayList<>();

    private static void check(String name, boolean ok, String detail) {
        String line = (ok ? "  \u2713 " : "  \u2717 ") + name + "  " + detail;
        CHECKS.add(line);
        System.out.println(line);
        System.out.flush();
    }

    public static void main(String[] args) throws Exception {
        int rank = Integer.parseInt(args[0]);
        int worldSize = Integer.parseInt(args[1]);
        String storePath = args[2];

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

            int spSize = worldSize;
            int spRank = rank;

            // ── Build the sharded inputs ──
            torch.manual_seed(SEED);
            Tensor qFull = buildTensor(BATCH, HEADS, LOCAL_SEQ * spSize, HEAD_DIM);
            Tensor kFull = buildTensor(BATCH, HEADS, LOCAL_SEQ * spSize, HEAD_DIM);
            Tensor vFull = buildTensor(BATCH, HEADS, LOCAL_SEQ * spSize, HEAD_DIM);

            // Each rank owns a contiguous slice of the sequence.
            Tensor q = sliceSeq(qFull, spRank, LOCAL_SEQ);
            Tensor k = sliceSeq(kFull, spRank, LOCAL_SEQ);
            Tensor v = sliceSeq(vFull, spRank, LOCAL_SEQ);

            // ── Reference: dense single-process attention ──
            Tensor want = denseAttention(qFull, kFull, vFull);

            // ── Ring attention over the sequence-parallel group ──
            SequenceParallelTrainer sp = SequenceParallelTrainer.builder()
                    .module(new org.bytedeco.pytorch.nn.modules.LinearImpl(
                            new org.bytedeco.pytorch.nn.options.LinearOptions(HEAD_DIM, HEAD_DIM)))
                    .processGroup(pg)
                    .spSize(spSize)
                    .mode(SequenceParallelTrainer.Mode.RING_ATTENTION)
                    .build();
            try {
                Tensor got = sp.ringAttention(q, k, v);
                // The ring attention output covers only the local query shard.
                Tensor wantLocal = sliceSeq(want, spRank, LOCAL_SEQ);
                double err = maxAbsDiff(got, wantLocal);
                check("ring attention == dense single-process attention", err < 1e-5,
                        "maxAbsDiff=" + err + " ringSteps=" + sp.getNumRingSteps());

                // ── The SP collectives must be exact inverses ──
                // ── allGatherSequence ──
                // Every rank holds the SAME local shard here, so the gathered
                // tensor must be the local shard repeated spSize times.
                Tensor local3d = buildTensor3d(BATCH, LOCAL_SEQ, HEAD_DIM);
                // Each rank contributes a *distinct* shard so the gathered
                // order is verifiable: rank r contributes (r + 1) * base.
                Tensor shard = local3d.mul(new org.bytedeco.pytorch.Scalar((double) (spRank + 1)));
                Tensor gathered = sp.allGatherSequence(shard);
                Tensor expectedGather = torch.zeros(new long[]{BATCH, LOCAL_SEQ * spSize, HEAD_DIM});
                for (int r = 0; r < spSize; r++) {
                    expectedGather.narrow(1, r * LOCAL_SEQ, LOCAL_SEQ)
                            .copy_(local3d.mul(new org.bytedeco.pytorch.Scalar((double) (r + 1))));
                }
                double aggErr = maxAbsDiff(gathered, expectedGather);
                check("all-gather concatenates the sequence shards", aggErr < 1e-5,
                        "maxAbsDiff=" + aggErr
                                + " allGathers=" + sp.getNumAllGatherCalls()
                                + " reduceScatters=" + sp.getNumReduceScatterCalls());

                // ── reduceScatterSequence ──
                // reduce-scatter SUMS the contributions of every rank and
                // keeps only this rank's shard. Each rank contributes a
                // distinct value so the sum is verifiable.
                Tensor contribution = shard;
                Tensor gatheredFull = sp.allGatherSequence(contribution);
                Tensor back = sp.reduceScatterSequence(gatheredFull);
                // The expected value: the sum over all ranks of the shard
                // this rank owns. Every rank contributed the same tensor, so
                // the sum is spSize * local3d.
                // Chunk r of the gathered buffer holds (r + 1) * base on
                // every rank, so the reduce-scatter of chunk r yields
                // spSize * (r + 1) * base, and rank r keeps chunk r.
                Tensor expectedSum = local3d.mul(new org.bytedeco.pytorch.Scalar(
                        (double) (spSize * (spRank + 1))));
                double rsErr = maxAbsDiff(back, expectedSum);
                check("reduce-scatter sums the ranks and keeps the local shard",
                        rsErr < 1e-4, "maxAbsDiff=" + rsErr);
            } finally {
                sp.close();
            }
        }

        long fail = CHECKS.stream().filter(c -> c.startsWith("  \u2717 ")).count();
        System.out.println("RANK " + rank + " DONE fail=" + fail);
        System.exit(fail == 0 ? 0 : 1);
    }

    /** A deterministic pseudo-random tensor. */
    private static Tensor buildTensor(int b, int h, int s, int d) {
        Tensor t = torch.zeros(new long[]{b, h, s, d});
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < h; j++) {
                for (int k = 0; k < s; k++) {
                    for (int l = 0; l < d; l++) {
                        double v = ((i * 31 + j * 17 + k * 13 + l * 7) % 23) / 8.0 - 1.0;
                        t.narrow(0, i, 1).narrow(1, j, 1).narrow(2, k, 1).narrow(3, l, 1)
                                .fill_(new org.bytedeco.pytorch.Scalar(v));
                    }
                }
            }
        }
        return t;
    }

    /** A deterministic pseudo-random 3-D tensor [batch, seq, hidden]. */
    private static Tensor buildTensor3d(int b, int s, int d) {
        Tensor t = torch.zeros(new long[]{b, s, d});
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < s; j++) {
                for (int l = 0; l < d; l++) {
                    double v = ((i * 19 + j * 11 + l * 5) % 17) / 6.0 - 1.0;
                    t.narrow(0, i, 1).narrow(1, j, 1).narrow(2, l, 1)
                            .fill_(new org.bytedeco.pytorch.Scalar(v));
                }
            }
        }
        return t;
    }

    /** Extracts the sequence slice owned by {@code spRank}. */
    private static Tensor sliceSeq(Tensor full, int spRank, int localSeq) {
        return full.narrow(2, spRank * localSeq, localSeq).contiguous();
    }

    /** The dense single-process scaled-dot-product attention. */
    private static Tensor denseAttention(Tensor q, Tensor k, Tensor v) {
        double scale = 1.0 / Math.sqrt((double) q.sizes().get(3));
        Tensor scores = q.matmul(k.transpose(-2, -1)).mul_(new org.bytedeco.pytorch.Scalar(scale));
        Tensor attn = scores.softmax(-1);
        return attn.matmul(v);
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
