/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.sglang.SGLangConfig;
import org.bytedeco.pytorch.llm.sglang.SGLangTensorParallel;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.bytedeco.pytorch.global.torch.randn;

/**
 * SGLang 企业级增强验证：张量并行切分 + 投机解码接线。
 *
 * <p>切分正确性的验证原则：<b>不重不漏</b>。
 * 把所有 rank 的切片拼起来，必须恰好等于完整权重 —— 少一片丢权重，
 * 多一片重复计算，两种错误都会导致输出错乱。</p>
 */
public final class VerifySGLangEnterprise {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  SGLang 企业级增强验证（张量并行 + 投机解码）");
        System.out.println("========================================================================");

        verifyTpSharding();
        verifyTpCoverage();
        verifyTpGqa();
        verifyTpInvalid();
        verifyTensorExtraction();
        verifySpeculativeConfig();
        verifySpeculativeRejection();

        System.out.println();
        System.out.println("------------------------------------------------------------------------");
        System.out.printf("  结果: %d 通过 / %d 失败%n", passed, failed);
        System.out.println("------------------------------------------------------------------------");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. TP 切分：各 rank 拿到正确的头/中间层分片
    // ==================================================================
    private static void verifyTpSharding() {
        int tpSize = 4;
        int numHeads = 32, numKvHeads = 8, headDim = 64, hidden = 2048, inter = 8192;

        List<SGLangTensorParallel> plans = new ArrayList<>();
        for (int r = 0; r < tpSize; r++) {
            plans.add(new SGLangTensorParallel(
                    tpSize, r, numHeads, numKvHeads, headDim, hidden, inter));
        }

        boolean ok = true;
        for (SGLangTensorParallel p : plans) {
            if (p.localNumHeads() != numHeads / tpSize) ok = false;
            if (p.localNumKvHeads() != numKvHeads / tpSize) ok = false;
            if (p.localIntermediateSize() != inter / tpSize) ok = false;
            if (p.localQProjOut() != (numHeads / tpSize) * headDim) ok = false;
            if (p.localKVProjOut() != (numKvHeads / tpSize) * headDim) ok = false;
        }
        check("TP 各 rank 拿到正确的分片大小", ok,
                String.format("heads=%d/%d, kvHeads=%d/%d, inter=%d/%d",
                        plans.get(0).localNumHeads(), numHeads,
                        plans.get(0).localNumKvHeads(), numKvHeads,
                        plans.get(0).localIntermediateSize(), inter));

        // 各 rank 的 q_proj 切片起点应依次递增且不重叠
        boolean disjoint = true;
        int prevEnd = -1;
        for (int r = 0; r < tpSize; r++) {
            SGLangTensorParallel.Slice s = plans.get(r).qProjSlice();
            if (s.rowStart != 0 || s.rowLen != hidden) disjoint = false;
            if (s.colStart != prevEnd + 1) disjoint = false;
            prevEnd = s.colStart + s.colLen - 1;
        }
        check("TP q_proj 切片不重叠且连续", disjoint,
                "rank0=" + plans.get(0).qProjSlice()
                        + " rank3=" + plans.get(3).qProjSlice());

        // o_proj 是行并行（按输入维切行）
        SGLangTensorParallel.Slice o0 = plans.get(0).oProjSlice();
        SGLangTensorParallel.Slice o3 = plans.get(3).oProjSlice();
        check("TP o_proj 为行并行切分",
                o0.rowStart == 0 && o3.rowStart == (numHeads / tpSize) * headDim * 3
                        && o0.colStart == 0 && o0.colLen == hidden,
                "o0=" + o0 + " o3=" + o3);
    }

    // ==================================================================
    // 2. 切分覆盖：不重不漏
    // ==================================================================
    private static void verifyTpCoverage() {
        int tpSize = 8;
        int numHeads = 32, numKvHeads = 8, headDim = 64, hidden = 1024, inter = 4096;

        // 用「区间并集」检查所有 rank 的 Q 头区间拼接后完整覆盖 [0, numHeads*headDim)
        int total = numHeads * headDim;
        boolean[] covered = new boolean[total];
        boolean overlap = false;

        for (int r = 0; r < tpSize; r++) {
            SGLangTensorParallel p = new SGLangTensorParallel(
                    tpSize, r, numHeads, numKvHeads, headDim, hidden, inter);
            SGLangTensorParallel.Slice s = p.qProjSlice();
            for (int i = 0; i < s.colLen; i++) {
                int idx = s.colStart + i;
                if (covered[idx]) overlap = true;
                covered[idx] = true;
            }
        }
        boolean allCovered = true;
        for (boolean b : covered) if (!b) allCovered = false;

        check("TP q_proj 切分覆盖全部头（不漏）", allCovered,
                "total=" + total);
        check("TP q_proj 切分无重叠（不重）", !overlap, "overlap=" + overlap);

        // 中间层同理
        int totalI = inter;
        boolean[] coveredI = new boolean[totalI];
        boolean overlapI = false;
        for (int r = 0; r < tpSize; r++) {
            SGLangTensorParallel p = new SGLangTensorParallel(
                    tpSize, r, numHeads, numKvHeads, headDim, hidden, inter);
            SGLangTensorParallel.Slice s = p.gateProjSlice();
            for (int i = 0; i < s.colLen; i++) {
                int idx = s.colStart + i;
                if (coveredI[idx]) overlapI = true;
                coveredI[idx] = true;
            }
        }
        boolean allCoveredI = true;
        for (boolean b : coveredI) if (!b) allCoveredI = false;
        check("TP mlp 切分不重不漏", allCoveredI && !overlapI,
                "covered=" + allCoveredI + " overlap=" + overlapI);

        // verifyCoverage 辅助方法也要给出正确结论
        SGLangTensorParallel p0 = new SGLangTensorParallel(
                tpSize, 0, numHeads, numKvHeads, headDim, hidden, inter);
        check("verifyCoverage 自检通过", p0.verifyCoverage(4, 1024),
                "coverage ok");
    }

    // ==================================================================
    // 3. GQA：KV 头数少于 Q 头数时的切分
    // ==================================================================
    private static void verifyTpGqa() {
        int tpSize = 2;
        int numHeads = 32, numKvHeads = 8, headDim = 128, hidden = 4096, inter = 14336;

        SGLangTensorParallel p = new SGLangTensorParallel(
                tpSize, 1, numHeads, numKvHeads, headDim, hidden, inter);

        check("GQA：Q 头与 KV 头切分比例不同",
                p.localNumHeads() == 16 && p.localNumKvHeads() == 4,
                String.format("qHeads=%d, kvHeads=%d", p.localNumHeads(), p.localNumKvHeads()));
        check("GQA：q_proj 与 k_proj 切片长度不同",
                p.qProjSlice().colLen != p.kProjSlice().colLen,
                String.format("q=%d, k=%d", p.qProjSlice().colLen, p.kProjSlice().colLen));
    }

    // ==================================================================
    // 4. 非法配置必须被拒绝（而不是静默算错）
    // ==================================================================
    private static void verifyTpInvalid() {
        boolean caught1 = false, caught2 = false, caught3 = false;
        try {
            new SGLangTensorParallel(3, 0, 32, 8, 64, 1024, 4096);
        } catch (IllegalArgumentException e) { caught1 = true; }
        try {
            new SGLangTensorParallel(4, 0, 32, 6, 64, 1024, 4096);
        } catch (IllegalArgumentException e) { caught2 = true; }
        try {
            new SGLangTensorParallel(4, 9, 32, 8, 64, 1024, 4096);
        } catch (IllegalArgumentException e) { caught3 = true; }

        check("TP 拒绝不能整除的头数", caught1, "numHeads=32, tp=3");
        check("TP 拒绝不能整除的 KV 头数（GQA 约束）", caught2, "numKvHeads=6, tp=4");
        check("TP 拒绝越界的 rank", caught3, "tpRank=9, tpSize=4");
    }

    // ==================================================================
    // 5. 从完整权重中切出本 rank 的分片（数值正确）
    // ==================================================================
    private static void verifyTensorExtraction() {
        int tpSize = 2;
        int numHeads = 8, numKvHeads = 8, headDim = 4, hidden = 16, inter = 32;

        // 构造可区分的权重：value[row][col] = row * 1000 + col
        float[] flat = new float[hidden * numHeads * headDim];
        for (int r = 0; r < hidden; r++) {
            for (int c = 0; c < numHeads * headDim; c++) {
                flat[r * numHeads * headDim + c] = r * 1000f + c;
            }
        }
        Tensor full = org.bytedeco.pytorch.global.torch.tensor(flat)
                .reshape(new long[]{hidden, numHeads * headDim});

        boolean ok = true;
        Set<Integer> seenCols = new HashSet<>();
        for (int r = 0; r < tpSize; r++) {
            SGLangTensorParallel p = new SGLangTensorParallel(
                    tpSize, r, numHeads, numKvHeads, headDim, hidden, inter);
            SGLangTensorParallel.Slice s = p.qProjSlice();
            Tensor part = s.extract(full);
            // 抽查第一行第 0 列：值应等于 colStart
            // 注意 select 是「降维」的：先选列（dim=1）再选行（dim=0）
            float v = part.select(1, 0).select(0, 0).item_float();
            if (v != s.colStart) ok = false;
            for (int c = 0; c < s.colLen; c++) seenCols.add(s.colStart + c);
        }
        check("TP 权重切片数值正确", ok, "firstRow values match");
        check("TP 切片列集合覆盖完整词表维", seenCols.size() == numHeads * headDim,
                "covered=" + seenCols.size() + "/" + (numHeads * headDim));
    }

    // ==================================================================
    // 6. 投机解码配置接线
    // ==================================================================
    private static void verifySpeculativeConfig() {
        SGLangConfig cfg = SGLangConfig.cpuDefault().toBuilder()
                .enableSpeculativeDecoding(true)
                .speculativeNumTokens(5)
                .tpSize(2).tpRank(1)
                .build();
        check("SGLang 投机解码配置生效",
                cfg.enableSpeculativeDecoding && cfg.speculativeNumTokens == 5,
                "enabled=" + cfg.enableSpeculativeDecoding
                        + " k=" + cfg.speculativeNumTokens);
        check("SGLang TP 配置生效", cfg.tpSize == 2 && cfg.tpRank == 1,
                "tp=" + cfg.tpRank + "/" + cfg.tpSize);

        // 非法配置必须被拒绝
        boolean caught = false;
        try {
            SGLangConfig.cpuDefault().toBuilder().speculativeNumTokens(0).build();
        } catch (IllegalArgumentException e) { caught = true; }
        check("SGLang 拒绝非法投机 token 数", caught, "k=0 rejected");

        boolean caughtTp = false;
        try {
            SGLangConfig.cpuDefault().toBuilder().tpSize(2).tpRank(5).build();
        } catch (IllegalArgumentException e) { caughtTp = true; }
        check("SGLang 拒绝非法 TP rank", caughtTp, "tpRank=5 rejected");
    }

    // ==================================================================
    // 7. 投机解码复用 vLLM 的拒绝采样器（无损性已有独立套件验证）
    // ==================================================================
    private static void verifySpeculativeRejection() {
        // 用 vLLM 的 RejectionSampler 验证 SGLang 场景下的分布无损性
        int V = 3;
        float[] tp = {0.5f, 0.3f, 0.2f};
        float[] dp = {0.2f, 0.3f, 0.5f};
        float[] tl = new float[V], dl = new float[V];
        for (int i = 0; i < V; i++) {
            tl[i] = (float) Math.log(tp[i]);
            dl[i] = (float) Math.log(dp[i]);
        }
        Tensor target = org.bytedeco.pytorch.global.torch.tensor(tl).reshape(new long[]{1, V});
        Tensor draft = org.bytedeco.pytorch.global.torch.tensor(dl).reshape(new long[]{1, V});

        int trials = 8000;
        int[] counts = new int[V];
        java.util.Random rng = new java.util.Random(2468);
        for (int i = 0; i < trials; i++) {
            Tensor q = org.bytedeco.pytorch.global.torch.softmax(draft.select(0, 0), 0L);
            int draftTok = (int) org.bytedeco.pytorch.global.torch.multinomial(q, 1L).item_long();
            var seq = new org.bytedeco.pytorch.llm.vllm.Sequence(
                    new int[]{1}, org.bytedeco.pytorch.llm.vllm.SamplingParams.builder()
                            .maxTokens(2).doSample(true).temperature(1.0).build());
            var res = org.bytedeco.pytorch.llm.vllm.speculative.RejectionSampler.sample(
                    List.of(draftTok), target, draft, seq, rng);
            counts[res.tokens.get(0)]++;
        }
        double maxErr = 0;
        for (int v = 0; v < V; v++) {
            maxErr = Math.max(maxErr, Math.abs(counts[v] / (double) trials - tp[v]));
        }
        check("SGLang 场景下投机解码保持分布无损", maxErr < 0.03,
                String.format("maxErr=%.4f counts=%s", maxErr, java.util.Arrays.toString(counts)));
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.printf("  [PASS] %-52s %s%n", name, detail);
        } else {
            failed++;
            System.out.printf("  [FAIL] %-52s %s%n", name, detail);
        }
    }
}
