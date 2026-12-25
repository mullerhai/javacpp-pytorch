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
import org.bytedeco.pytorch.distributed.MegatronMoE;
import org.bytedeco.pytorch.distributed.ProcessGroupWrapper;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

import java.util.ArrayList;
import java.util.List;

/**
 * Verifies that the expert-parallel {@link MegatronMoE} produces exactly the
 * same numbers as the equivalent single-process MoE.
 *
 * <p>Each rank owns a disjoint subset of the experts. The reference computes
 * the MoE densely in one process (all experts present). Both must agree
 * element-wise (tolerance 1e-5).</p>
 */
public final class VerifyMoEParity {

    private VerifyMoEParity() {}

    private static final int HIDDEN = 16;
    private static final int FFN = 24;
    private static final int EXPERTS = 4;
    private static final int TOPK = 2;
    private static final int TOKENS = 32;
    private static final long SEED = 5150L;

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

            Tensor x = buildInput();

            // ── Reference: a single-process MoE with ALL experts ──
            torch.manual_seed(SEED);
            ReferenceMoE ref = new ReferenceMoE(HIDDEN, FFN, EXPERTS, TOPK);
            Tensor want = ref.forward(x);

            // ── Expert-parallel MoE ──
            torch.manual_seed(SEED);
            MegatronMoE moe = MegatronMoE.builder()
                    .hiddenDim(HIDDEN)
                    .ffnDim(FFN)
                    .numExperts(EXPERTS)
                    .topK(TOPK)
                    .capacityFactor(0f)          // unlimited capacity: no drops
                    .dropTokens(false)
                    .gateBias(true)
                    .processGroup(pg)
                    .build();

            // Copy this rank's slice of the reference experts into the MoE.
            copyExpertSlice(ref, moe, rank, worldSize);

            Tensor got = moe.forward(x);
            double err = maxAbsDiff(got, want);
            check("expert-parallel MoE output == single-process MoE", err < 1e-5,
                    "maxAbsDiff=" + err);
            check("dispatch performed real cross-rank traffic", moe.getNumDispatchRounds() >= 1,
                    "dispatchRounds=" + moe.getNumDispatchRounds()
                            + " combineRounds=" + moe.getNumCombineRounds()
                            + " dispatchTokens=" + moe.getNumDispatchTokens());
            check("no tokens dropped with unlimited capacity", moe.getNumDroppedTokens() == 0,
                    "dropped=" + moe.getNumDroppedTokens());

            // ── The trainer-level API must agree with the layer ──
            // The old ExpertParallelTrainer.routeAndProcess split the tokens
            // into equal chunks by batch index and ignored the routing
            // entirely: it was an "all-to-all" in name only. It must now
            // produce the same numbers as the dense single-process MoE.
            org.bytedeco.pytorch.distributed.trainer.ExpertParallelTrainer trainer =
                    org.bytedeco.pytorch.distributed.trainer.ExpertParallelTrainer.builder()
                            .module(new org.bytedeco.pytorch.nn.modules.LinearImpl(
                                    new org.bytedeco.pytorch.nn.options.LinearOptions(HIDDEN, HIDDEN)))
                            .processGroup(pg)
                            .numExperts(EXPERTS).topK(TOPK)
                            .hiddenDim(HIDDEN).intermediateDim(FFN)
                            .dropTokens(false).capacityFactor(0f)
                            .useBias(true)
                            .activation("relu")
                            .build();
            try {
                // The router logits of the dense reference, so that both
                // paths make the identical routing decision.
                Tensor routerLogits = ref.routerLogits(x);
                // The trainer owns its own MoE layer; copy this rank's slice
                // of the reference experts into it.
                copyExpertSlice(ref, trainer.getMoeLayer(), rank, worldSize);
                var out = trainer.routeAndProcess(x, routerLogits);
                double trainerErr = maxAbsDiff(out.output(), want);
                check("ExpertParallelTrainer.routeAndProcess == single-process MoE",
                        trainerErr < 1e-5, "maxAbsDiff=" + trainerErr);
            } finally {
                trainer.close();
            }
        }

        long fail = CHECKS.stream().filter(c -> c.startsWith("  \u2717 ")).count();
        System.out.println("RANK " + rank + " DONE fail=" + fail);
        System.exit(fail == 0 ? 0 : 1);
    }

    /**
     * Copies the reference experts owned by {@code rank} into the MoE's local
     * expert Linears.
     */
    private static void copyExpertSlice(ReferenceMoE ref, MegatronMoE moe, int rank, int worldSize) {
        int localExperts = EXPERTS / worldSize;
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            for (int e = 0; e < localExperts; e++) {
                int globalExpert = rank * localExperts + e;
                Tensor src = ref.expertWeight(globalExpert);
                Tensor dst = moe.expertWeight(e);
                dst.copy_(src);
                moe.expertDownWeight(e).copy_(ref.expertDownWeight(globalExpert));
            }
            // The gate is replicated: every rank uses the same router.
            moe.getGate().weight().copy_(ref.gateWeight());
            Tensor gb = moe.getGate().bias();
            if (gb != null && !gb.isNull() && gb.defined()) {
                Tensor rb = ref.gateBias();
                if (rb != null && !rb.isNull() && rb.defined()) gb.copy_(rb);
            }
        }
    }

    /** A dense single-process MoE used as the numerical reference. */
    static final class ReferenceMoE {
        private final LinearImpl gate;
        private final LinearImpl[] expertUp;
        private final LinearImpl[] expertDown;

        ReferenceMoE(long hidden, long ffn, int numExperts, int topK) {
            gate = new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, numExperts).bias(true));
            expertUp = new LinearImpl[numExperts];
            expertDown = new LinearImpl[numExperts];
            for (int e = 0; e < numExperts; e++) {
                expertUp[e] = new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(hidden, ffn).bias(false));
                expertDown[e] = new LinearImpl(new org.bytedeco.pytorch.nn.options.LinearOptions(ffn, hidden).bias(false));
            }
        }

        Tensor forward(Tensor x) {
            Tensor flat = x.reshape(-1, HIDDEN);
            long numTokens = flat.size(0);
            Tensor logits = gate.forward(flat);
            var topk = logits.topk(TOPK, -1, true, true);
            Tensor probs = topk.get0().softmax(-1);
            Tensor idx = topk.get1();
            Tensor out = torch.zeros(new long[]{numTokens, HIDDEN});
            for (int k = 0; k < TOPK; k++) {
                Tensor e = idx.narrow(1, k, 1).reshape(-1);
                Tensor p = probs.narrow(1, k, 1).reshape(-1);
                for (int ex = 0; ex < EXPERTS; ex++) {
                    Tensor sel = e.eq(new org.bytedeco.pytorch.Scalar(ex)).nonzero().reshape(-1);
                    if (sel.numel() == 0) continue;
                    Tensor tokens = flat.index_select(0, sel);
                    Tensor y = expertDown[ex].forward(
                            org.bytedeco.pytorch.nn.Functional.relu(expertUp[ex].forward(tokens)));
                    out.index_add_(0, sel, y.mul(p.index_select(0, sel).reshape(-1, 1)));
                }
            }
            return out;
        }

        /** The router logits of the reference for the given input. */
        Tensor routerLogits(Tensor x) {
            return gate.forward(x.reshape(-1, HIDDEN));
        }

        Tensor expertWeight(int e) { return expertUp[e].weight().detach(); }
        Tensor expertDownWeight(int e) { return expertDown[e].weight().detach(); }
        Tensor gateWeight() { return gate.weight().detach(); }
        Tensor gateBias() { return gate.bias().detach(); }
    }

    private static Tensor buildInput() {
        Tensor x = torch.zeros(new long[]{TOKENS, HIDDEN});
        for (int i = 0; i < TOKENS; i++) {
            for (int j = 0; j < HIDDEN; j++) {
                x.narrow(0, i, 1).narrow(1, j, 1)
                        .fill_(new org.bytedeco.pytorch.Scalar((double) ((i * 7 + j * 3) % 11) / 4.0));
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
