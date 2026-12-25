/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.distributed.MemoryPlanner;

import java.util.ArrayList;
import java.util.List;

/**
 * Verifies the analytical model of {@link MemoryPlanner} against hand-computed
 * expectations for the 70B / 405B / 1T parameter regimes.
 */
public final class VerifyMemoryPlanner {

    private VerifyMemoryPlanner() {}

    private static final List<String> CHECKS = new ArrayList<>();

    private static void check(String name, boolean ok, String detail) {
        String line = (ok ? "  \u2713 " : "  \u2717 ") + name + "  " + detail;
        CHECKS.add(line);
        System.out.println(line);
        System.out.flush();
    }

    private static boolean near(double a, double b, double tol) {
        return Math.abs(a - b) <= tol * Math.max(1e-9, Math.max(Math.abs(a), Math.abs(b)));
    }

    public static void main(String[] args) {
        // ── 1) 70B on 512 GPUs: TP=8, PP=4, DP=16, ZeRO-3 ──
        MemoryPlanner.Plan p70 = MemoryPlanner.builder()
                .numParameters(70_000_000_000L)
                .numLayers(80).hiddenDim(8192).ffnDim(28672).numHeads(64)
                .tensorParallelSize(8).pipelineParallelSize(4).dataParallelSize(16)
                .zeroStage(3).microBatchSize(1).globalBatchSize(512).sequenceLength(8192)
                .gpuMemoryGb(80).interconnect("nvlink")
                .build().compute();

        check("70B plan uses 512 GPUs", p70.getTotalGpus() == 512,
                "gpus=" + p70.getTotalGpus());
        check("70B plan is feasible on 80 GiB GPUs", p70.isFeasible(),
                String.format("peak=%.2f GiB", p70.getPeakMemoryGb()));
        // The parameters alone: 70e9 * 2 bytes / (8 * 4) = 4.375 GiB
        double expectedParams = 70e9 * 2.0 / MemoryPlanner.GIB / (8 * 4);
        double actualParams = p70.getMemoryBreakdownGb().get("Parameters (bf16)");
        check("70B parameter shard is 4.375 GiB", near(actualParams, expectedParams, 1e-3),
                String.format("expected=%.4f actual=%.4f", expectedParams, actualParams));
        // ZeRO-3 optimizer state: 70e9 * 4 bytes * 3 / 16 (DP) / (8*4) = 1.64 GiB
        double expectedOpt = 70e9 * 4.0 * 3 / MemoryPlanner.GIB / 16 / (8 * 4);
        double actualOpt = p70.getMemoryBreakdownGb().get("Optimizer state (ZeRO-3)");
        check("70B ZeRO-3 optimizer shard is 1.64 GiB", near(actualOpt, expectedOpt, 1e-3),
                String.format("expected=%.4f actual=%.4f", expectedOpt, actualOpt));
        check("70B communication is non-trivial",
                p70.getTotalCommunicationGb() > 1.0,
                String.format("comm=%.2f GiB/step", p70.getTotalCommunicationGb()));

        // ── 2) 405B on 1024 GPUs: TP=8, PP=16, DP=8, ZeRO-3 + AC ──
        MemoryPlanner.Plan p405 = MemoryPlanner.builder()
                .numParameters(405_000_000_000L)
                .numLayers(126).hiddenDim(16384).ffnDim(53248).numHeads(128)
                .tensorParallelSize(8).pipelineParallelSize(16).dataParallelSize(8)
                .zeroStage(3).microBatchSize(1).globalBatchSize(512).sequenceLength(8192)
                .activationCheckpointing(true).recomputeEvery(4)
                .gpuMemoryGb(80).interconnect("nvlink")
                .build().compute();
        check("405B plan uses 1024 GPUs", p405.getTotalGpus() == 1024,
                "gpus=" + p405.getTotalGpus());
        check("405B plan is feasible on 80 GiB GPUs", p405.isFeasible(),
                String.format("peak=%.2f GiB warnings=%d",
                        p405.getPeakMemoryGb(), p405.getWarnings().size()));

        // ── 3) 1T on 2048 GPUs: TP=8, PP=32, DP=8, ZeRO-3 + AC + SP ──
        MemoryPlanner.Plan p1t = MemoryPlanner.builder()
                .numParameters(1_000_000_000_000L)
                .numLayers(160).hiddenDim(20480).ffnDim(69632).numHeads(128)
                .tensorParallelSize(8).pipelineParallelSize(32).dataParallelSize(8)
                .sequenceParallelSize(2).zeroStage(3)
                .microBatchSize(1).globalBatchSize(512).sequenceLength(16384)
                .activationCheckpointing(true).recomputeEvery(4)
                .gpuMemoryGb(80).interconnect("nvlink")
                .build().compute();
        check("1T plan uses 2048 GPUs", p1t.getTotalGpus() == 2048,
                "gpus=" + p1t.getTotalGpus());
        check("1T plan is feasible on 80 GiB GPUs", p1t.isFeasible(),
                String.format("peak=%.2f GiB warnings=%d",
                        p1t.getPeakMemoryGb(), p1t.getWarnings().size()));

        // ── 4) An infeasible plan must be detected and explained ──
        MemoryPlanner.Plan bad = MemoryPlanner.builder()
                .numParameters(70_000_000_000L)
                .numLayers(80).hiddenDim(8192).ffnDim(28672).numHeads(64)
                .tensorParallelSize(1).pipelineParallelSize(1).dataParallelSize(1)
                .zeroStage(0)
                .microBatchSize(4).sequenceLength(8192)
                .gpuMemoryGb(80)
                .build().compute();
        check("a single-GPU 70B plan is detected as infeasible", !bad.isFeasible(),
                String.format("peak=%.2f GiB", bad.getPeakMemoryGb()));
        check("an infeasible plan yields actionable recommendations",
                !bad.getRecommendations().isEmpty(),
                "recommendations=" + bad.getRecommendations().size());

        // ── 5) A MoE model with expert parallelism ──
        MemoryPlanner.Plan moe = MemoryPlanner.builder()
                .numParameters(671_000_000_000L)
                .numLayers(126).hiddenDim(7168).ffnDim(18432).numHeads(64)
                .numExperts(256).topK(8)
                .tensorParallelSize(8).pipelineParallelSize(8).dataParallelSize(8)
                .expertParallelSize(8).zeroStage(3)
                .microBatchSize(1).globalBatchSize(512).sequenceLength(8192)
                .gpuMemoryGb(80).interconnect("nvlink")
                .build().compute();
        check("MoE plan includes the all-to-all traffic",
                moe.getCommunicationBreakdownGb()
                        .containsKey("MoE dispatch + combine (all-to-all)"),
                String.format("moeComm=%.3f GiB",
                        moe.getCommunicationBreakdownGb().getOrDefault(
                                "MoE dispatch + combine (all-to-all)", 0.0)));

        System.out.println();
        System.out.println("────────────────────────────────────────────────────────────────────");
        System.out.println("  1T PARAMETER PLAN");
        System.out.println("────────────────────────────────────────────────────────────────────");
        p1t.printReport();

        long fail = CHECKS.stream().filter(c -> c.startsWith("  \u2717 ")).count();
        System.out.println("MemoryPlanner checks: " + (CHECKS.size() - fail) + "/" + CHECKS.size()
                + " passed");
        System.exit(fail == 0 ? 0 : 1);
    }
}
