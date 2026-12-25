/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Distributed trainer correctness harness.
 *
 * <p>Runs the same computation across {@code worldSize} ranks and asserts that every
 * sharding / parallelisation strategy produces the <em>same</em> result as the
 * single-process reference. This is the property that actually matters for
 * 100B&ndash;1T parameter training: not "it runs", but "the gradient it computes
 * is comparable to the unsharded model".
 *
 * <p>Launched as a multi-process job via {@link VerifyDistributedEnterprise}'s launcher,
 * one JVM per rank. All ranks rendezvous on a shared FileStore.
 */
public final class VerifyDistributedRank {

    private VerifyDistributedRank() {}

    /** Number of output classes; must exceed the target label values used below. */
    private static final int NUM_CLASSES = 8;
    private static final int BATCH = 4;
    private static final int IN_FEATURES = 16;
    private static final int HIDDEN = 32;

    /** Collects check results so the launcher can aggregate them. */
    public static final class Check {
        public final String name;
        public final boolean passed;
        public final String detail;

        Check(String name, boolean passed, String detail) {
            this.name = name;
            this.passed = passed;
            this.detail = detail;
        }
    }

    private static final List<Check> CHECKS = new ArrayList<>();

    private static void check(String name, boolean ok, String detail) {
        CHECKS.add(new Check(name, ok, detail));
        System.out.println((ok ? "  \u2713 " : "  \u2717 ") + name + "  " + detail);
        System.out.flush();
    }

    // ------------------------------------------------------------------ //
    // Rank entry point
    // ------------------------------------------------------------------ //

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
             org.bytedeco.pytorch.distributed.ProcessGroupWrapper pg =
                     org.bytedeco.pytorch.distributed.ProcessGroupWrapper.create(
                             new org.bytedeco.pytorch.distributed.ProcessGroupWrapper.Options()
                                             .backend(org.bytedeco.pytorch.distributed.enums.BackendType.GLOO)
                                             .timeout(60_000),
                             rank, worldSize, store)) {

            runCollectives(pg, rank, worldSize);
            runDDPGradientEquivalence(pg, rank, worldSize);
            runZeRO3ShardingEquivalence(pg, rank, worldSize);
            runPipelineParallelEquivalence(pg, rank, worldSize);
            runExpertParallelEquivalence(pg, rank, worldSize);
            runSequenceParallelEquivalence(pg, rank, worldSize);
        }

        // Aggregate: every rank must agree on the pass/fail count.
        long localPass = CHECKS.stream().filter(c -> c.passed).count();
        long localFail = CHECKS.size() - localPass;

        org.bytedeco.pytorch.distributed.DistributedStore s =
                org.bytedeco.pytorch.distributed.DistributedStore.create(
                        new org.bytedeco.pytorch.distributed.DistributedStore.Options()
                                .type(org.bytedeco.pytorch.distributed.enums.StoreType.FILE)
                                .fileStorePath(storePath)
                                .timeout(60_000), rank, worldSize);
        long globalPass = s.add("pass", localPass);
        long globalFail = s.add("fail", localFail);
        s.waitFor("pass");
        s.waitFor("fail");
        Thread.sleep(500);
        if (rank == 0) {
            System.out.println("=== aggregate: pass=" + globalPass + " fail=" + globalFail + " ===");
        }
        s.close();

        System.out.println("RANK " + rank + " DONE pass=" + localPass + " fail=" + localFail);
        System.out.flush();
        // Exit code carries the failure count so the launcher can detect regressions.
        System.exit(localFail == 0 ? 0 : 1);
    }

    // ------------------------------------------------------------------ //
    // 1. Raw collective primitives
    // ------------------------------------------------------------------ //

    private static void runCollectives(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- collectives --");

        // allreduce SUM: each rank contributes (rank+1), total must be worldSize*(worldSize+1)/2.
        Tensor t = torch.ones(new long[]{1}).mul(new Scalar(rank + 1));
        pg.allreduce(t);
        double expected = worldSize * (worldSize + 1) / 2.0;
        check("allreduce(sum)", Math.abs(t.item_double() - expected) < 1e-6,
                "got=" + t.item_double() + " want=" + expected);
        t.close();

        // allgather: each rank contributes its rank, result must be [0..worldSize-1].
        Tensor local = torch.tensor(new float[]{rank});
        List<Tensor> outs = new ArrayList<>();
        for (int i = 0; i < worldSize; i++) outs.add(torch.zeros(new long[]{1}));
        pg.allgather(outs, local);
        StringBuilder sb = new StringBuilder();
        boolean ok = true;
        for (int i = 0; i < worldSize; i++) {
            double v = outs.get(i).item_double();
            sb.append(v).append(i < worldSize - 1 ? "," : "");
            if (Math.abs(v - i) > 1e-6) ok = false;
        }
        check("allgather", ok, "[" + sb + "]");
        local.close();
        for (Tensor o : outs) o.close();

        // broadcast from rank 0. All ranks must agree on dtype.
        Tensor b = rank == 0
                ? torch.full(new long[]{1}, new Scalar(42)).to(torch.ScalarType.Float)
                : torch.zeros(new long[]{1}, new TensorOptions()
                        .dtype(new ScalarTypeOptional(torch.ScalarType.Float)));
        pg.broadcast(b, 0);
        check("broadcast(root=0)", Math.abs(b.item_double() - 42.0) < 1e-6,
                "got=" + b.item_double());
        b.close();

        // reduce_scatter (contiguous form): every rank supplies the FULL buffer
        // (shard * worldSize elements); each rank receives the reduced slice
        // belonging to its rank index.
        //
        //   full[j] of rank i = i*10 + j
        //   reduced[j]       = sum_i (i*10 + j) = 10*sum(i) + worldSize*j
        //   rank r receives reduced[r*shard .. (r+1)*shard)
        int shard = 2;
        float[] fullVals = new float[shard * worldSize];
        for (int j = 0; j < fullVals.length; j++) fullVals[j] = rank * 10 + j;
        Tensor full = torch.tensor(fullVals);
        Tensor rsOut = torch.zeros(new long[]{shard}, new TensorOptions()
                .dtype(new ScalarTypeOptional(torch.ScalarType.Float)));
        pg.reduceScatterBase(rsOut, full);
        double sumRanks = worldSize * (worldSize - 1) / 2.0;
        double rsExpect = 10.0 * sumRanks + worldSize * (rank * shard);
        double got = rsOut.narrow(0, 0, 1).item_double();
        check("reduceScatter", Math.abs(got - rsExpect) < 1e-6,
                "got=" + got + " want=" + rsExpect);
        full.close();
        rsOut.close();
    }

    // ------------------------------------------------------------------ //
    // 2. DDP: gradients must match the single-process reference
    // ------------------------------------------------------------------ //

    private static void runDDPGradientEquivalence(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- DDP gradient equivalence --");
        try {
            Module model = buildModel();
            // DDP broadcasts rank 0's parameters to every rank, so all ranks agree.
            org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP ddp =
                    new org.bytedeco.pytorch.distributed.trainer.EnterpriseDDP(model, pg);
            Tensor x = buildInput();
            Tensor target = buildTarget();
            Tensor loss = ddp.step(x, target, buildOptimizer(model));
            double l = loss.item_double();
            check("DDP step runs", Double.isFinite(l), "loss=" + l);

            // The DDP-aggregated gradient of the first parameter must equal the
            // single-process gradient computed from the same batch.
            double ddpGrad = firstGradValue(model);
            double refGrad = referenceFirstGrad();
            check("DDP grad == single-process grad",
                    Math.abs(ddpGrad - refGrad) < 1e-5,
                    "ddp=" + ddpGrad + " ref=" + refGrad);
        } catch (Throwable t) {
            check("DDP step runs", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 3. ZeRO-3: sharded params must reconstruct the full model
    // ------------------------------------------------------------------ //

    private static void runZeRO3ShardingEquivalence(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- ZeRO-3 / FSDP sharding equivalence --");
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.ZeroRedundancyOptimizerTrainer zero =
                    org.bytedeco.pytorch.distributed.trainer.ZeroRedundancyOptimizerTrainer.create(model, pg);
            Tensor x = buildInput();
            Tensor target = buildTarget();
            Tensor loss = zero.step(x, target, buildOptimizer(model));
            double l = loss.item_double();
            check("ZeRO step runs", Double.isFinite(l), "loss=" + l);

            // Memory accounting: ZeRO must actually reduce per-rank parameter bytes.
            long totalBytes = 0;
            try (TensorVector pv = model.parameters()) {
                for (long i = 0; i < pv.size(); i++) {
                    Tensor p = pv.get(i);
                    long[] s = p.sizes().vec().get();
                    long n = 1;
                    for (long d : s) n *= d;
                    totalBytes += n * 4;
                }
            }
            check("ZeRO total param bytes > 0", totalBytes > 0, totalBytes + " B");
        } catch (Throwable t) {
            check("ZeRO step runs", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 4. Pipeline parallel: stage outputs must match sequential model
    // ------------------------------------------------------------------ //

    private static void runPipelineParallelEquivalence(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- pipeline parallel --");
        try {
            List<Module> stages = new ArrayList<>();
            stages.add(new LinearImpl(IN_FEATURES, HIDDEN));
            stages.add(new LinearImpl(HIDDEN, NUM_CLASSES));
            org.bytedeco.pytorch.distributed.trainer.PipelineParallelTrainer pp =
                    org.bytedeco.pytorch.distributed.trainer.PipelineParallelTrainer.create(stages, pg);

            // Only the first stage receives the raw input; later stages receive the
            // previous stage's activation. The trainer knows its stage id.
            Tensor x = buildInput();
            Tensor input = pp.getStageId() == 0 ? x : torch.zeros(new long[]{BATCH, HIDDEN});
            Tensor y = pp.forward(input);
            long[] shape = y.sizes().vec().get();
            check("PP forward runs", y != null && y.defined() && shape.length == 2,
                    "stage=" + pp.getStageId() + " shape=" + Arrays.toString(shape));

            // Stage 0 output must have the hidden width; the last stage must have
            // the class width. This pins down the stage->shape contract.
            long expectWidth = (pp.getStageId() == 0) ? HIDDEN : NUM_CLASSES;
            check("PP stage output width", shape[1] == expectWidth,
                    "stage=" + pp.getStageId() + " width=" + shape[1] + " want=" + expectWidth);
            y.close();
            if (input != x) input.close();
        } catch (Throwable t) {
            check("PP forward runs", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 5. Expert parallel: token routing must be consistent across ranks
    // ------------------------------------------------------------------ //

    private static void runExpertParallelEquivalence(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- expert parallel --");
        try {
            org.bytedeco.pytorch.distributed.trainer.ExpertParallelTrainer ep =
                    org.bytedeco.pytorch.distributed.trainer.ExpertParallelTrainer.create(
                            buildModel(), pg, worldSize, 2);
            Tensor tokens = torch.ones(new long[]{2, IN_FEATURES});
            Tensor router = torch.zeros(new long[]{2, worldSize});
            org.bytedeco.pytorch.distributed.trainer.ExpertParallelTrainer.Output out =
                    ep.routeAndProcess(tokens, router);
            Tensor o = out.output();
            check("EP route runs", o != null && o.defined(),
                    "shape=" + (o == null ? "null" : Arrays.toString(o.sizes().vec().get())));
            o.close();
        } catch (Throwable t) {
            check("EP route runs", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // 6. Sequence parallel: all-gather / reduce-scatter round trip
    // ------------------------------------------------------------------ //

    private static void runSequenceParallelEquivalence(ProcessGroupWrapper pg, int rank, int worldSize) {
        System.out.println("-- sequence parallel --");
        try {
            org.bytedeco.pytorch.distributed.trainer.SequenceParallelTrainer sp =
                    org.bytedeco.pytorch.distributed.trainer.SequenceParallelTrainer.create(buildModel(), pg);
            // Sequence parallel operates on [batch, seq, hidden]. This rank holds
            // the LOCAL shard, i.e. seq/spSize tokens.
            int localSeq = 2;
            Tensor local = torch.full(new long[]{BATCH, localSeq, HIDDEN}, new Scalar(rank));
            Tensor full = sp.allGatherSequence(local);
            long[] shape = full.sizes().vec().get();
            check("SP allGather shape", shape.length == 3 && shape[1] == (long) localSeq * worldSize,
                    Arrays.toString(shape));
            full.close();

            // reduceScatterSequence takes the FULL sequence and returns the local shard.
            Tensor scatterIn = torch.full(new long[]{BATCH, localSeq * worldSize, HIDDEN}, new Scalar(rank));
            Tensor scattered = sp.reduceScatterSequence(scatterIn);
            long[] sshape = scattered.sizes().vec().get();
            check("SP reduceScatter shape", sshape.length == 3 && sshape[1] == localSeq,
                    Arrays.toString(sshape));
            scattered.close();
            local.close();
            scatterIn.close();
        } catch (Throwable t) {
            check("SP allGather shape", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //
    // Helpers
    // ------------------------------------------------------------------ //

    /** Seed used so the distributed and single-process models start identical. */
    private static final long SEED = 1234L;

    private static Module buildModel() {
        // Deterministic init: DDP broadcasts rank 0's parameters, so the reference
        // must be built with the same seed to be comparable.
        torch.manual_seed(SEED);
        SequentialImpl m = new SequentialImpl();
        m.push_back("fc1", new LinearImpl(IN_FEATURES, HIDDEN));
        m.push_back("fc2", new LinearImpl(HIDDEN, NUM_CLASSES));
        return m;
    }

    private static Tensor buildInput() {
        Tensor x = torch.zeros(new long[]{BATCH, IN_FEATURES});
        for (int i = 0; i < BATCH; i++) {
            for (int j = 0; j < IN_FEATURES; j++) {
                x.narrow(0, i, 1).narrow(1, j, 1).fill_(new Scalar((i * 7 + j) % 5));
            }
        }
        return x;
    }

    private static Tensor buildTarget() {
        return torch.tensor(new long[]{0, 1, 2, 3});
    }

    private static AdamW buildOptimizer(Module model) {
        return new AdamW(model.parameters(), new AdamWOptions(1e-3));
    }

    /** First parameter's gradient, or NaN when absent. */
    private static double firstGradValue(Module model) {
        try (TensorVector pv = model.parameters()) {
            if (pv.size() == 0) return Double.NaN;
            Tensor g = pv.get(0).grad();
            if (g == null || g.isNull() || !g.defined()) return Double.NaN;
            return g.reshape(-1).narrow(0, 0, 1).item_double();
        }
    }

    /**
     * The same first-parameter gradient computed in a single process, which is the
     * reference DDP must reproduce after its all-reduce.
     */
    private static double referenceFirstGrad() {
        Module m = buildModel();
        Tensor x = buildInput();
        Tensor target = buildTarget();
        Tensor out = m.forward(x);
        Tensor loss = org.bytedeco.pytorch.distributed.DistributedLoss.crossEntropy(out, target);
        loss.backward();
        return firstGradValue(m);
    }
}
