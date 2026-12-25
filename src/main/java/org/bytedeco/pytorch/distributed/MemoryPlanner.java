/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.distributed;
import org.bytedeco.pytorch.optim.*;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * <b>企业级显存 / 通信预算规划器，面向 100B–1T 参数规模的大模型训练。</b>
 *
 * <h2>用途</h2>
 * <p>在真正启动训练之前，规划器回答三个问题：</p>
 * <ol>
 *   <li>给定的并行策略（TP / PP / DP / EP / SP / ZeRO 阶段）能否装进
 *       现有的 GPU 显存？</li>
 *   <li>每步训练的通信量是多少？以 NVLink / IB 带宽估算需要多长时间？
 *       通信是否会成为瓶颈？</li>
 *   <li>如果要扩到 1T 参数，应该怎么切分并行度？</li>
 * </ol>
 *
 * <h2>显存模型</h2>
 * <p>每个 GPU 需要承载：</p>
 * <ul>
 *   <li><b>参数</b>：{@code P * 2 bytes}（bf16），按 TP/PP/EP 切分。</li>
 *   <li><b>梯度</b>：{@code P * 2 bytes}（bf16）。</li>
 *   <li><b>优化器状态</b>：ZeRO-1 只有 fp32 momentum（4 bytes），
 *       ZeRO-2 加上 fp32 master weights（4 bytes），ZeRO-3 再加上
 *       fp32 分片的 Adam 二阶矩（4 bytes）。</li>
 *   <li><b>激活</b>：与 {@code batch * seq * layers * hidden} 成正比，
 *       由 TP / SP / PP / 重计算共同缩减。</li>
 *   <li><b>通信缓冲</b>：all-gather / reduce-scatter 的临时缓冲。</li>
 * </ul>
 *
 * <h2>通信模型</h2>
 * <p>每步的通信量由四个部分组成：</p>
 * <ul>
 *   <li><b>DP</b>：梯度 all-reduce，{@code 2 * P_local * bytes}（ring all-reduce）。</li>
 *   <li><b>TP</b>：每层两次集合通信（列并行后的 all-reduce、行并行后的 all-reduce）。</li>
 *   <li><b>PP</b>：每个 micro-batch 一次激活前向 + 一次梯度反向。</li>
 *   <li><b>MoE / EP</b>：dispatch + combine 两轮 all-to-all。</li>
 * </ul>
 *
 * <pre>{@code
 * MemoryPlanner.Plan plan = MemoryPlanner.builder()
 *         .numParameters(671_000_000_000L)   // Llama-3 70B
 *         .numLayers(80)
 *         .hiddenDim(8192)
 *         .ffnDim(28672)
 *         .numHeads(64)
 *         .tensorParallelSize(8)
 *         .pipelineParallelSize(4)
 *         .dataParallelSize(16)
 *         .zeroStage(3)
 *         .microBatchSize(1)
 *         .sequenceLength(8192)
 *         .gpuMemoryGb(80)
 *         .interconnect("nvlink")
 *         .build()
 *         .compute();
 * plan.printReport();
 * }</pre>
 */
public final class MemoryPlanner {

    /** Bytes in a GiB. */
    public static final double GIB = 1024.0 * 1024.0 * 1024.0;
    /** Bytes in a TiB. */
    public static final double TIB = 1024.0 * GIB;

    // ── Model geometry ────────────────────────────────────────────────────
    private final long numParameters;
    private final int numLayers;
    private final int hiddenDim;
    private final int ffnDim;
    private final int numHeads;
    private final int numExperts;
    private final int topK;
    private final int vocabSize;

    // ── Parallel strategy ─────────────────────────────────────────────────
    private final int tensorParallelSize;
    private final int pipelineParallelSize;
    private final int dataParallelSize;
    private final int expertParallelSize;
    private final int sequenceParallelSize;
    private final int zeroStage;

    // ── Workload ──────────────────────────────────────────────────────────
    private final int microBatchSize;
    private final int globalBatchSize;
    private final int sequenceLength;
    private final boolean activationCheckpointing;
    private final int recomputeEvery;

    // ── Hardware ──────────────────────────────────────────────────────────
    private final double gpuMemoryGb;
    private final double interconnectBandwidthGbPerSec;
    private final String interconnectName;

    private MemoryPlanner(Builder b) {
        this.numParameters = b.numParameters;
        this.numLayers = b.numLayers;
        this.hiddenDim = b.hiddenDim;
        this.ffnDim = b.ffnDim;
        this.numHeads = b.numHeads;
        this.numExperts = b.numExperts;
        this.topK = b.topK;
        this.vocabSize = b.vocabSize;
        this.tensorParallelSize = Math.max(1, b.tensorParallelSize);
        this.pipelineParallelSize = Math.max(1, b.pipelineParallelSize);
        this.dataParallelSize = Math.max(1, b.dataParallelSize);
        this.expertParallelSize = Math.max(1, b.expertParallelSize);
        this.sequenceParallelSize = Math.max(1, b.sequenceParallelSize);
        this.zeroStage = b.zeroStage;
        this.microBatchSize = Math.max(1, b.microBatchSize);
        this.globalBatchSize = b.globalBatchSize > 0
                ? b.globalBatchSize
                : this.microBatchSize * this.dataParallelSize;
        this.sequenceLength = Math.max(1, b.sequenceLength);
        this.activationCheckpointing = b.activationCheckpointing;
        this.recomputeEvery = Math.max(1, b.recomputeEvery);
        this.gpuMemoryGb = b.gpuMemoryGb;
        this.interconnectName = b.interconnect;
        this.interconnectBandwidthGbPerSec = b.bandwidthGbPerSec > 0
                ? b.bandwidthGbPerSec
                : defaultBandwidth(b.interconnect);
    }

    public static Builder builder() { return new Builder(); }

    private static double defaultBandwidth(String kind) {
        String k = kind == null ? "" : kind.toLowerCase(Locale.ROOT);
        if (k.contains("nvlink4") || k.contains("nvlink")) return 300.0;
        if (k.contains("ib400") || k.contains("ib")) return 50.0;
        if (k.contains("100g")) return 12.5;
        if (k.contains("200g")) return 25.0;
        if (k.contains("400g")) return 50.0;
        if (k.contains("ethernet") || k.contains("tcp")) return 12.5;
        return 25.0;
    }

    // ── The plan ──────────────────────────────────────────────────────────

    /** The computed budget. */
    public static final class Plan {
        private final Map<String, Double> memoryBreakdownGb = new LinkedHashMap<>();
        private final Map<String, Double> communicationBreakdownGb = new LinkedHashMap<>();
        private double totalMemoryGb;
        private double totalCommunicationGb;
        private double peakMemoryGb;
        private double estimatedStepSeconds;
        private int totalGpus;
        private boolean feasible;
        private final List<String> warnings = new ArrayList<>();
        private final List<String> recommendations = new ArrayList<>();

        public Map<String, Double> getMemoryBreakdownGb() { return memoryBreakdownGb; }
        public Map<String, Double> getCommunicationBreakdownGb() { return communicationBreakdownGb; }
        public double getTotalMemoryGb() { return totalMemoryGb; }
        public double getTotalCommunicationGb() { return totalCommunicationGb; }
        public double getPeakMemoryGb() { return peakMemoryGb; }
        public double getEstimatedStepSeconds() { return estimatedStepSeconds; }
        public int getTotalGpus() { return totalGpus; }
        public boolean isFeasible() { return feasible; }
        public List<String> getWarnings() { return warnings; }
        public List<String> getRecommendations() { return recommendations; }

        /** A human-readable report. */
        public String report() {
            StringBuilder sb = new StringBuilder();
            sb.append("════════════════════════════════════════════════════════════════════\n");
            sb.append("  DISTRIBUTED TRAINING MEMORY / COMMUNICATION BUDGET REPORT\n");
            sb.append("════════════════════════════════════════════════════════════════════\n\n");
            sb.append(String.format("  Total GPUs              : %d%n", totalGpus));
            sb.append(String.format("  Peak memory per GPU     : %.2f GiB%n", peakMemoryGb));
            sb.append(String.format("  Total memory per GPU    : %.2f GiB%n", totalMemoryGb));
            sb.append(String.format("  Communication per step  : %.3f GiB%n", totalCommunicationGb));
            sb.append(String.format("  Estimated step time     : %.3f s (computation-bound floor included)%n",
                    estimatedStepSeconds));
            sb.append(String.format("  Feasible                : %s%n%n", feasible ? "YES" : "NO"));

            sb.append("  ── Memory breakdown (GiB per GPU) ──\n");
            for (Map.Entry<String, Double> e : memoryBreakdownGb.entrySet()) {
                sb.append(String.format("    %-34s %10.3f%n", e.getKey(), e.getValue()));
            }
            sb.append("\n  ── Communication breakdown (GiB per step) ──\n");
            for (Map.Entry<String, Double> e : communicationBreakdownGb.entrySet()) {
                sb.append(String.format("    %-34s %10.3f%n", e.getKey(), e.getValue()));
            }
            if (!warnings.isEmpty()) {
                sb.append("\n  ── Warnings ──\n");
                for (String w : warnings) sb.append("    ! ").append(w).append('\n');
            }
            if (!recommendations.isEmpty()) {
                sb.append("\n  ── Recommendations ──\n");
                for (String r : recommendations) sb.append("    → ").append(r).append('\n');
            }
            sb.append("════════════════════════════════════════════════════════════════════\n");
            return sb.toString();
        }

        public void printReport() { System.out.print(report()); }
    }

    // ── The computation ───────────────────────────────────────────────────

    public Plan compute() {
        Plan plan = new Plan();
        final int tp = tensorParallelSize;
        final int pp = pipelineParallelSize;
        final int dp = dataParallelSize;
        final int ep = expertParallelSize;
        final int sp = sequenceParallelSize;
        final int worldSize = tp * pp * dp;
        plan.totalGpus = worldSize;

        final double paramBytes = 2.0;   // bf16
        final double gradBytes = 2.0;
        final double fp32Bytes = 4.0;

        // ── 1) Parameters ──
        // TP shards every matrix along its output/input dim; PP shards by
        // layer; EP shards the expert weights. Everything else is replicated
        // across the DP group (and reduced by ZeRO).
        double expertParams = numExperts > 0
                ? (double) numExperts * numLayers * (2.0 * hiddenDim * ffnDim)
                : 0.0;
        double denseParams = Math.max(0.0, numParameters - expertParams);
        // The expert parameters are sharded by EP *and* TP.
        double expertPerGpu = expertParams / (ep * tp);
        double densePerGpu = denseParams / (tp * pp);
        double paramTotalGb = (expertPerGpu + densePerGpu) * paramBytes / GIB;
        plan.memoryBreakdownGb.put("Parameters (bf16)", paramTotalGb);

        // ── 2) Gradients ──
        double gradTotalGb = (expertPerGpu + densePerGpu) * gradBytes / GIB;
        plan.memoryBreakdownGb.put("Gradients (bf16)", gradTotalGb);

        // ── 3) Optimizer state (ZeRO) ──
        double optimizerGb;
        switch (zeroStage) {
            case 1:
                // fp32 momentum only, sharded across DP.
                optimizerGb = (expertPerGpu + densePerGpu) * fp32Bytes / dp / GIB;
                break;
            case 2:
                // fp32 momentum + fp32 master weights, sharded across DP.
                optimizerGb = (expertPerGpu + densePerGpu) * 2.0 * fp32Bytes / dp / GIB;
                break;
            case 3:
            default:
                // fp32 momentum + master + Adam second moment, all sharded.
                optimizerGb = (expertPerGpu + densePerGpu) * 3.0 * fp32Bytes / dp / GIB;
                break;
        }
        plan.memoryBreakdownGb.put("Optimizer state (ZeRO-" + zeroStage + ")", optimizerGb);

        // ── 4) Activations ──
        // Per-layer activation of the local micro-batch:
        //   attn : batch * seq * hidden  (roughly, the saved softmax inputs)
        //   mlp  : batch * seq * ffn
        // The local sequence length is seq / sp; TP shards the hidden and the
        // ffn dims; PP shards the layers.
        double localSeq = (double) sequenceLength / sp;
        double actPerLayer = (double) microBatchSize
                * (localSeq * hiddenDim * 6.0 + localSeq * ffnDim * 4.0)
                / tp * paramBytes / GIB;
        double layersPerStage = (double) numLayers / pp;
        double activationGb = actPerLayer * layersPerStage;
        if (activationCheckpointing) {
            // Only the checkpoint boundaries are kept: ~1 layer per segment
            // plus the recompute buffers.
            int segments = Math.max(1, (int) Math.ceil(layersPerStage / recomputeEvery));
            activationGb = actPerLayer * (segments + 1);
        }
        plan.memoryBreakdownGb.put("Activations", activationGb);

        // ── 5) Communication buffers ──
        // The buffers hold the *layer-local* shards, not the whole model: a
        // ZeRO-3 all-gather materialises one layer's parameters at a time.
        double paramsPerLayer = (expertPerGpu + densePerGpu) / Math.max(1, layersPerStageLocal(numLayers, pp));
        double bufferGb = paramsPerLayer * 4.0 * 2 / GIB;
        if (zeroStage == 3) {
            // ZeRO-3 all-gathers the layer shard (bf16) and reduces the fp32
            // gradients: 3 live buffers of one layer.
            bufferGb = paramsPerLayer * (2.0 + 4.0 * 2) / GIB;
        }
        plan.memoryBreakdownGb.put("Communication buffers", bufferGb);

        // ── 6) Workspace / fragmentation reserve ──
        double workspaceGb = Math.max(0.5, plan.memoryBreakdownGb.values().stream()
                .mapToDouble(Double::doubleValue).sum() * 0.05);
        plan.memoryBreakdownGb.put("Workspace + fragmentation (5%)", workspaceGb);

        plan.totalMemoryGb = plan.memoryBreakdownGb.values().stream()
                .mapToDouble(Double::doubleValue).sum();
        plan.peakMemoryGb = plan.totalMemoryGb;

        // ── 7) Communication per step ──
        int numMicroBatches = Math.max(1,
                (int) Math.ceil((double) globalBatchSize / (microBatchSize * dp)));
        int layersPerPipelineStage = Math.max(1, numLayers / pp);

        // DP: gradient all-reduce (ring): 2 * P_local * bytes per micro-step
        // accumulated, but only once per optimizer step (bucketed).
        double dpGradBytes = (expertPerGpu + densePerGpu) * gradBytes;
        double dpAllReduceGb = 2.0 * dpGradBytes / GIB;
        plan.communicationBreakdownGb.put("DP gradient all-reduce", dpAllReduceGb);

        // TP: two collectives per layer per micro-batch. The all-reduce runs
        // inside the TP group, so every rank of the group moves the FULL
        // activation (not a 1/TP slice): a ring all-reduce costs 2*(N-1)/N
        // times the buffer per rank.
        double tpActBytes = (double) microBatchSize * localSeq * hiddenDim * paramBytes;
        double tpAllReduceGb = 2.0 * layersPerPipelineStage * numMicroBatches
                * tpActBytes * (tp - 1.0) / tp / GIB;
        plan.communicationBreakdownGb.put("TP activation all-reduce", tpAllReduceGb);

        // PP: activation forward + gradient backward per micro-batch.
        double ppActBytes = (double) microBatchSize * localSeq * hiddenDim * paramBytes;
        double ppCommGb = 2.0 * numMicroBatches * ppActBytes / GIB;
        plan.communicationBreakdownGb.put("PP activation + gradient", ppCommGb);

        // MoE / EP: dispatch + combine all-to-all.
        double moeCommGb = 0.0;
        if (numExperts > 0 && ep > 1) {
            double tokens = (double) microBatchSize * sequenceLength;
            double moeBytes = tokens * topK * hiddenDim * paramBytes;
            moeCommGb = 2.0 * moeBytes / GIB;
            plan.communicationBreakdownGb.put("MoE dispatch + combine (all-to-all)", moeCommGb);
        }

        // ZeRO-3: all-gather + reduce-scatter of the parameters.
        double zeroCommGb = 0.0;
        if (zeroStage == 3) {
            zeroCommGb = 2.0 * (expertPerGpu + densePerGpu) * paramBytes * 2 / GIB;
            plan.communicationBreakdownGb.put("ZeRO-3 param all-gather + reduce-scatter", zeroCommGb);
        }

        // SP: all-gather + reduce-scatter of the activations.
        double spCommGb = 0.0;
        if (sp > 1) {
            spCommGb = 2.0 * layersPerPipelineStage * numMicroBatches
                    * tpActBytes * (sp - 1) / sp / GIB;
            plan.communicationBreakdownGb.put("SP activation all-gather/reduce-scatter", spCommGb);
        }

        plan.totalCommunicationGb = plan.communicationBreakdownGb.values().stream()
                .mapToDouble(Double::doubleValue).sum();

        // ── 8) Estimated step time ──
        // The communication time assumes all the collectives are issued in
        // parallel across the data-parallel group (the usual case).
        double commSeconds = plan.totalCommunicationGb * GIB
                / (interconnectBandwidthGbPerSec * GIB);
        // The compute floor: a rough FLOPs estimate.
        double flopsPerToken = 2.0 * numParameters;
        double totalFlops = flopsPerToken * (double) globalBatchSize * sequenceLength;
        // An H100 does ~1000 TFLOP/s at bf16 with a realistic 40% MFU.
        double computeSeconds = totalFlops / (1000e12 * 0.4);
        plan.estimatedStepSeconds = Math.max(commSeconds, computeSeconds)
                + 0.05 * Math.min(commSeconds, computeSeconds);

        // ── 9) Feasibility and advice ──
        plan.feasible = plan.peakMemoryGb <= gpuMemoryGb;
        if (!plan.feasible) {
            plan.warnings.add(String.format(
                    "Peak memory %.2f GiB exceeds the GPU budget %.2f GiB (over by %.2f GiB)",
                    plan.peakMemoryGb, gpuMemoryGb, plan.peakMemoryGb - gpuMemoryGb));
            // Suggest concrete remedies.
            double over = plan.peakMemoryGb - gpuMemoryGb;
            if (zeroStage < 3) {
                plan.recommendations.add("Move to ZeRO-3 (stage 3) to shard the optimizer state "
                        + "and the parameters across the data-parallel group.");
            }
            if (!activationCheckpointing) {
                plan.recommendations.add("Enable activation checkpointing "
                        + "(recompute every " + recomputeEvery + " layers) to cut the activation memory.");
            }
            if (sp <= 1) {
                plan.recommendations.add("Enable sequence parallelism (SP) to shard the activations "
                        + "along the sequence dimension.");
            }
            if (tp < 8) {
                plan.recommendations.add("Increase the tensor-parallel size (currently " + tp
                        + ") to shard the parameters and activations further.");
            }
            if (pp < 2) {
                plan.recommendations.add("Increase the pipeline-parallel size (currently " + pp
                        + ") to shard the layers across GPUs.");
            }
            plan.recommendations.add(String.format(
                    "Required: about %.0f additional GPUs of the same class at this strategy.",
                    Math.ceil(over / Math.max(1e-9, gpuMemoryGb * 0.85))));
        }
        if (commSeconds > computeSeconds * 1.2) {
            plan.warnings.add(String.format(
                    "Communication (%.3f s) exceeds computation (%.3f s): the strategy is "
                    + "communication-bound.", commSeconds, computeSeconds));
            plan.recommendations.add("Consider increasing the tensor-parallel size to stay inside "
                    + "a single NVLink domain, or reduce the number of pipeline microbatches.");
        }
        if (pp > 1) {
            int bubble = (int) Math.ceil(100.0 * (pp - 1) / numMicroBatches);
            if (bubble > 30) {
                plan.warnings.add(String.format(
                        "Pipeline bubble is ~%d%% (pp=%d, microbatches=%d): increase the global "
                        + "batch size or reduce the pipeline depth.", bubble, pp, numMicroBatches));
            }
        }
        if (numExperts > 0 && ep < numExperts) {
            plan.recommendations.add(String.format(
                    "Only %d of %d experts are expert-parallel: consider EP=%d to balance the "
                    + "all-to-all traffic.", ep, numExperts, numExperts));
        }
        return plan;
    }

    /** The number of layers hosted by one pipeline stage. */
    private static int layersPerStageLocal(int numLayers, int pp) {
        return Math.max(1, (int) Math.ceil((double) numLayers / Math.max(1, pp)));
    }

    // ── Builder ───────────────────────────────────────────────────────────

    public static final class Builder {
        private long numParameters = 7_000_000_000L;
        private int numLayers = 32;
        private int hiddenDim = 4096;
        private int ffnDim = 11008;
        private int numHeads = 32;
        private int numExperts = 0;
        private int topK = 2;
        private int vocabSize = 32000;
        private int tensorParallelSize = 1;
        private int pipelineParallelSize = 1;
        private int dataParallelSize = 1;
        private int expertParallelSize = 1;
        private int sequenceParallelSize = 1;
        private int zeroStage = 0;
        private int microBatchSize = 1;
        private int globalBatchSize = 0;
        private int sequenceLength = 2048;
        private boolean activationCheckpointing = false;
        private int recomputeEvery = 4;
        private double gpuMemoryGb = 80.0;
        private double bandwidthGbPerSec = 0.0;
        private String interconnect = "nvlink";

        public Builder numParameters(long n) { this.numParameters = n; return this; }
        public Builder numLayers(int n) { this.numLayers = n; return this; }
        public Builder hiddenDim(int n) { this.hiddenDim = n; return this; }
        public Builder ffnDim(int n) { this.ffnDim = n; return this; }
        public Builder numHeads(int n) { this.numHeads = n; return this; }
        public Builder numExperts(int n) { this.numExperts = n; return this; }
        public Builder topK(int n) { this.topK = n; return this; }
        public Builder vocabSize(int n) { this.vocabSize = n; return this; }
        public Builder tensorParallelSize(int n) { this.tensorParallelSize = n; return this; }
        public Builder pipelineParallelSize(int n) { this.pipelineParallelSize = n; return this; }
        public Builder dataParallelSize(int n) { this.dataParallelSize = n; return this; }
        public Builder expertParallelSize(int n) { this.expertParallelSize = n; return this; }
        public Builder sequenceParallelSize(int n) { this.sequenceParallelSize = n; return this; }
        public Builder zeroStage(int n) { this.zeroStage = n; return this; }
        public Builder microBatchSize(int n) { this.microBatchSize = n; return this; }
        public Builder globalBatchSize(int n) { this.globalBatchSize = n; return this; }
        public Builder sequenceLength(int n) { this.sequenceLength = n; return this; }
        public Builder activationCheckpointing(boolean b) { this.activationCheckpointing = b; return this; }
        public Builder recomputeEvery(int n) { this.recomputeEvery = n; return this; }
        public Builder gpuMemoryGb(double g) { this.gpuMemoryGb = g; return this; }
        public Builder bandwidthGbPerSec(double b) { this.bandwidthGbPerSec = b; return this; }
        public Builder interconnect(String s) { this.interconnect = s; return this; }

        public MemoryPlanner build() { return new MemoryPlanner(this); }
    }
}
