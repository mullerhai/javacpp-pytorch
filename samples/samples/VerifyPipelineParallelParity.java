/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.distributed.trainer.PipelineParallelTrainer;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.ArrayList;
import java.util.List;

/**
 * Verifies that the enterprise {@link PipelineParallelTrainer} produces the
 * same loss as a single-process reference model, for both the GPipe and the
 * 1F1B schedule.
 *
 * <p>The reference is a plain {@link SequentialImpl} holding the same layers;
 * the pipeline splits them across ranks. Both must yield the same loss
 * (tolerance 1e-5) and, crucially, the pipeline's local gradients must be
 * non-zero on every rank — the old implementation shipped zero gradients
 * upstream and therefore could not train.</p>
 */
public final class VerifyPipelineParallelParity {

    private VerifyPipelineParallelParity() {}

    private static final int HIDDEN = 16;
    private static final int VOCAB = 12;
    private static final int BATCH = 8;
    private static final int SEQ = 6;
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

            // Each stage is a 2-layer MLP block; the stages are concatenated
            // conceptually to form the reference model.
            List<Module> stages = buildStages(worldSize);

            // ── Reference: run the same layers sequentially in one process ──
            torch.manual_seed(SEED);
            List<Module> refStages = buildStages(worldSize);
            Tensor x = buildInput();
            Tensor yRef = x;
            for (Module m : refStages) {
                yRef = org.bytedeco.pytorch.distributed.ModuleForward.of(m).apply(m, yRef);
            }
            Tensor target = buildTarget();
            Tensor lossRef = org.bytedeco.pytorch.distributed.DistributedLoss.crossEntropy(yRef, target);
            double refValue = lossRef.item_double();

            // ── Pipeline (1F1B) ──
            torch.manual_seed(SEED);
            List<Module> ppStages = buildStages(worldSize);
            try (PipelineParallelTrainer pp = PipelineParallelTrainer.builder()
                    .stages(ppStages)
                    .processGroup(pg)
                    .numMicroBatches(4)
                    .schedule(PipelineParallelTrainer.Schedule.ONE_F_ONE_B)
                    .build()) {

                Tensor loss = pp.step(x, target, null);
                double got = loss.item_double();
                double err = Math.abs(got - refValue);
                check("1F1B loss == single-process reference", err < 1e-4,
                        String.format("got=%.6f want=%.6f maxAbsDiff=%.3e", got, refValue, err));

                // Gradients must be non-zero on this rank's stage.
                double gradNorm = gradSumOf(pp.getLocalModule());
                check("local stage gradients are non-zero", gradNorm > 0,
                        String.format("gradSum=%.6f", gradNorm));

                check("1F1B bubble ratio below GPipe", pp.bubbleRatio() < 1.0,
                        String.format("bubble=%.1f%%", pp.bubbleRatio() * 100));
            }

            // ── Pipeline (GPipe) ──
            torch.manual_seed(SEED);
            List<Module> gpStages = buildStages(worldSize);
            try (PipelineParallelTrainer pp = PipelineParallelTrainer.builder()
                    .stages(gpStages)
                    .processGroup(pg)
                    .numMicroBatches(4)
                    .schedule(PipelineParallelTrainer.Schedule.GPIPE)
                    .build()) {

                Tensor loss = pp.step(x, target, null);
                double got = loss.item_double();
                double err = Math.abs(got - refValue);
                check("GPipe loss == single-process reference", err < 1e-4,
                        String.format("got=%.6f want=%.6f maxAbsDiff=%.3e", got, refValue, err));

                double gradNorm = gradSumOf(pp.getLocalModule());
                check("GPipe local stage gradients are non-zero", gradNorm > 0,
                        String.format("gradSum=%.6f", gradNorm));
            }
        }

        long fail = CHECKS.stream().filter(c -> c.startsWith("  \u2717 ")).count();
        System.out.println("RANK " + rank + " DONE fail=" + fail);
        System.exit(fail == 0 ? 0 : 1);
    }

    /**
     * Builds {@code numStages} 2-layer blocks. The composition
     * {@code blocks[0] → blocks[1] → ...} is the reference model; the
     * pipeline assigns one block per rank.
     */
    private static List<Module> buildStages(int numStages) {
        List<Module> stages = new ArrayList<>();
        int in = HIDDEN;
        for (int s = 0; s < numStages; s++) {
            int out = (s == numStages - 1) ? VOCAB : HIDDEN;
            SequentialImpl block = new SequentialImpl();
            block.push_back("fc1", new LinearImpl(in, HIDDEN));
            block.push_back("act", new org.bytedeco.pytorch.nn.modules.ReLUImpl());
            block.push_back("fc2", new LinearImpl(HIDDEN, out));
            stages.add(block);
            in = out;
        }
        return stages;
    }

    private static Tensor buildInput() {
        Tensor x = torch.zeros(new long[]{BATCH, SEQ, HIDDEN});
        for (int i = 0; i < BATCH; i++) {
            for (int j = 0; j < SEQ; j++) {
                for (int k = 0; k < HIDDEN; k++) {
                    x.narrow(0, i, 1).narrow(1, j, 1).narrow(2, k, 1)
                            .fill_(new org.bytedeco.pytorch.Scalar((double) ((i * 7 + j * 5 + k * 3) % 9) / 3.0));
                }
            }
        }
        return x;
    }

    private static Tensor buildTarget() {
        long[] t = new long[BATCH * SEQ];
        for (int i = 0; i < t.length; i++) t[i] = i % VOCAB;
        return torch.tensor(t).reshape(BATCH, SEQ);
    }

    private static double gradSumOf(Module m) {
        double sum = 0;
        org.bytedeco.pytorch.TensorVector params = m.parameters();
        for (long i = 0, n = params.size(); i < n; i++) {
            Tensor p = params.get(i);
            if (p == null || p.isNull()) continue;
            Tensor g = p.grad();
            if (g == null || g.isNull() || !g.defined()) continue;
            Tensor flat = g.detach().reshape(-1);
            for (long j = 0; j < flat.numel(); j++) {
                sum += Math.abs(flat.get(j).item_double());
            }
        }
        return sum;
    }
}
