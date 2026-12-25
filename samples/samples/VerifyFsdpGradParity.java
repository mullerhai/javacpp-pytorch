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
import org.bytedeco.pytorch.TensorVector;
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
 * Probe for the FSDP / ZeRO gradient-correctness bugs.
 *
 * <p>The property under test: after one training step, the gradient each rank
 * holds for a parameter must equal the gradient the <em>same batch</em> produces
 * in a single process. A sharded trainer that all-reduces the wrong thing
 * still "runs", so the only meaningful check is numerical equality.
 */
public final class VerifyFsdpGradParity {

    private VerifyFsdpGradParity() {}

    private static final int NUM_CLASSES = 8;
    private static final int BATCH = 4;
    private static final int IN_FEATURES = 16;
    private static final int HIDDEN = 32;
    private static final long SEED = 1234L;

    private static final List<String> CHECKS = new ArrayList<>();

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

            // A missing collective backend turns every collective into a no-op,
            // which would make every parity check below vacuously true.
            check("real collective backend is active",
                    !pg.isBackendUnavailable(),
                    "backend=" + pg.getBackendName() + " localOnly=" + pg.isLocalOnly());

            runFsdpV2Parity(pg);
            runNativeFsdpParity(pg);
            runZeRO3Parity(pg);
        }

        long fail = CHECKS.stream().filter(c -> c.startsWith("  \u2717 ")).count();
        System.out.println("RANK " + rank + " DONE fail=" + fail);
        System.exit(fail == 0 ? 0 : 1);
    }

    // ------------------------------------------------------------------ //

    private static void runFsdpV2Parity(ProcessGroupWrapper pg) {
        System.out.println("-- FSDPv2 gradient parity --");
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.FullyShardedDataParallelV2Trainer fsdp =
                    org.bytedeco.pytorch.distributed.trainer.FullyShardedDataParallelV2Trainer.builder()
                            .module(model)
                            .processGroup(pg)
                            .build();
            Tensor x = buildInput();
            Tensor target = buildTarget();
            // No optimizer: the trainer zeroes the gradients after the step,
            // which would hide the value we want to compare.
            Tensor loss = fsdp.step(x, target, null);
            check("FSDPv2 step runs", Double.isFinite(loss.item_double()), "loss=" + loss.item_double());

            double got = firstGradValue(model);
            double want = referenceFirstGrad();
            check("FSDPv2 grad == single-process grad", Math.abs(got - want) < 1e-5,
                    "fsdp=" + got + " ref=" + want);
        } catch (Throwable t) {
            check("FSDPv2 step runs", false, "exception: " + t);
        }
    }

    private static void runNativeFsdpParity(ProcessGroupWrapper pg) {
        System.out.println("-- NativeFSDP gradient parity --");
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.NativeFSDPTrainer fsdp =
                    org.bytedeco.pytorch.distributed.trainer.NativeFSDPTrainer.builder()
                            .module(model)
                            .processGroup(pg)
                            .build();
            Tensor x = buildInput();
            Tensor target = buildTarget();
            Tensor loss = fsdp.step(x, target, null);
            check("NativeFSDP step runs", Double.isFinite(loss.item_double()), "loss=" + loss.item_double());

            double got = firstGradValue(model);
            double want = referenceFirstGrad();
            check("NativeFSDP grad == single-process grad", Math.abs(got - want) < 1e-5,
                    "fsdp=" + got + " ref=" + want);
        } catch (Throwable t) {
            check("NativeFSDP step runs", false, "exception: " + t);
        }
    }

    private static void runZeRO3Parity(ProcessGroupWrapper pg) {
        System.out.println("-- ZeRO-3 gradient parity --");
        try {
            Module model = buildModel();
            org.bytedeco.pytorch.distributed.trainer.ZeroRedundancyOptimizerTrainer zero =
                    org.bytedeco.pytorch.distributed.trainer.ZeroRedundancyOptimizerTrainer.builder()
                            .module(model)
                            .processGroup(pg)
                            .stage(org.bytedeco.pytorch.distributed.trainer
                                    .ZeroRedundancyOptimizerTrainer.Stage.PARAMETERS)
                            .build();
            Tensor x = buildInput();
            Tensor target = buildTarget();
            Tensor loss = zero.step(x, target, null);
            check("ZeRO3 step runs", Double.isFinite(loss.item_double()), "loss=" + loss.item_double());

            double got = firstGradValue(model);
            double want = referenceFirstGrad();
            check("ZeRO3 grad == single-process grad", Math.abs(got - want) < 1e-5,
                    "zero=" + got + " ref=" + want);
        } catch (Throwable t) {
            check("ZeRO3 step runs", false, "exception: " + t);
        }
    }

    // ------------------------------------------------------------------ //

    private static Module buildModel() {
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

    private static double firstGradValue(Module model) {
        try (TensorVector pv = model.parameters()) {
            if (pv.size() == 0) return Double.NaN;
            Tensor g = pv.get(0).grad();
            if (g == null || g.isNull() || !g.defined()) return Double.NaN;
            return g.reshape(-1).narrow(0, 0, 1).item_double();
        }
    }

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
