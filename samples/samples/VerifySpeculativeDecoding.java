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
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.speculative.RejectionSampler;
import org.bytedeco.pytorch.llm.vllm.speculative.SpeculativeDecoder;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * 验证投机解码的<b>无损性</b>与统计性质。
 *
 * <p>投机解码的核心承诺：<b>加速但不改变输出分布</b>。
 * 这个套件用统计检验来验证这个承诺，而不是只看几个样例。</p>
 */
public final class VerifySpeculativeDecoding {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  投机解码（Speculative Decoding）验证");
        System.out.println("========================================================================");

        verifyDistributionPreservation();
        verifyGreedyEquivalence();
        verifyAcceptanceRate();
        verifyAllAcceptedPath();

        System.out.println();
        System.out.println("------------------------------------------------------------------------");
        System.out.printf("  结果: %d 通过 / %d 失败%n", passed, failed);
        System.out.println("------------------------------------------------------------------------");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. 分布无损性：投机解码的输出分布 == target 的输出分布
    // ==================================================================
    private static void verifyDistributionPreservation() {
        int V = 4;
        Random rnd = new Random(12345);

        // target 分布
        float[] tp = {0.4f, 0.3f, 0.2f, 0.1f};
        // draft 分布（刻意和 target 不同 —— 最容易暴露 bug 的情形）
        float[] dp = {0.1f, 0.2f, 0.3f, 0.4f};

        Tensor targetLogits = logitsFrom(tp);
        Tensor draftLogits = logitsFrom(dp);

        // 采样 20000 次，统计输出 token 的频率
        int trials = 20000;
        Map<Integer, Integer> counts = new HashMap<>();
        Random rng = new Random(999);

        for (int i = 0; i < trials; i++) {
            Sequence seq = new Sequence(new int[]{1}, SamplingParams.builder()
                    .maxTokens(2).doSample(true).temperature(1.0).build());
            // draft 采样一个 token
            Tensor qProbs = org.bytedeco.pytorch.global.torch.softmax(
                    draftLogits.select(0, 0), 0L);
            int draftTok = (int) org.bytedeco.pytorch.global.torch
                    .multinomial(qProbs, 1L).item_long();

            Tensor tRow = targetLogits;
            Tensor dRow = draftLogits;

            RejectionSampler.Result res = RejectionSampler.sample(
                    List.of(draftTok), tRow, dRow, seq, rng);
            int out = res.tokens.get(0);
            counts.merge(out, 1, Integer::sum);
        }

        // 理论分布：接受-拒绝采样的输出分布严格等于 target 分布
        double maxErr = 0;
        StringBuilder detail = new StringBuilder();
        for (int v = 0; v < V; v++) {
            double observed = counts.getOrDefault(v, 0) / (double) trials;
            double err = Math.abs(observed - tp[v]);
            maxErr = Math.max(maxErr, err);
            detail.append(String.format("p[%d]=%.3f(obs %.3f) ", v, tp[v], observed));
        }
        // 20000 次采样的统计标准误 ~ sqrt(0.25/20000) ≈ 0.0035
        // 3σ ≈ 0.011，放宽到 0.02 以避免偶发 flaky
        check("投机解码保持 target 分布不变（统计检验）", maxErr < 0.02,
                String.format("maxErr=%.4f  %s", maxErr, detail.toString().trim()));
    }

    // ==================================================================
    // 2. Greedy 模式：投机解码 == 普通 greedy 解码
    // ==================================================================
    private static void verifyGreedyEquivalence() {
        int V = 8;
        Random rnd = new Random(777);
        Tensor targetLogits = torchRand(V, rnd);
        Tensor draftLogits = torchRand(V, rnd);

        // draft 采样：greedy（doSample=false → argmax）
        Tensor dRow = draftLogits;
        int draftTok = (int) org.bytedeco.pytorch.global.torch
                .argmax(dRow.select(0, 0)).item_long();

        // 普通 greedy：target argmax
        Tensor tRow = targetLogits;
        int greedyTok = (int) org.bytedeco.pytorch.global.torch
                .argmax(tRow.select(0, 0)).item_long();

        Sequence seq = new Sequence(new int[]{1}, SamplingParams.builder()
                .maxTokens(2).doSample(false).build());
        Random rng = new Random(1);
        RejectionSampler.Result res = RejectionSampler.sample(
                List.of(draftTok), tRow, dRow, seq, rng);

        // greedy 模式下，target argmax 必须被接受（p(x)/q(x) >= 1 时 r=1；
        // 若 draft argmax != target argmax，则 draft token 被拒，
        // 补采的 residual 分布必然选中 target argmax）
        int out = res.tokens.get(0);
        check("greedy 模式下投机解码 == 普通 greedy", out == greedyTok,
                String.format("speculative=%d, greedy=%d", out, greedyTok));
    }

    // ==================================================================
    // 3. 接受率统计
    // ==================================================================
    private static void verifyAcceptanceRate() {
        // draft 与 target 完全一致 → 接受率应为 1.0
        int V = 6;
        Random rnd = new Random(4242);
        Tensor same = torchRand(V, rnd);

        SpeculativeDecoder dec = new SpeculativeDecoder(new StubDraft(same), 4);
        Sequence seq = new Sequence(new int[]{1}, SamplingParams.builder()
                .maxTokens(20).doSample(true).temperature(1.0).build());

        for (int round = 0; round < 50; round++) {
            Tensor first = same.select(0, 0);
            List<Integer> draftTokens = dec.proposeTokens(seq, first);
            if (draftTokens.isEmpty()) break;
            int k = draftTokens.size();
            // target logits 需要 [k, V]：每个候选位置一行
            Tensor tRow = expandRows(same, k);
            Tensor dRow = expandRows(same, k);
            dec.decode(seq, tRow, dRow, draftTokens);
            if (seq.isFinished()) break;
        }

        check("draft==target 时接受率为 1.0", dec.acceptanceRate() > 0.99,
                String.format("acceptanceRate=%.4f, rounds=%d",
                        dec.acceptanceRate(), dec.totalRounds()));
        check("完全接受时理论加速比 > 1", dec.theoreticalSpeedup() > 1.0,
                String.format("speedup≈%.2fx", dec.theoreticalSpeedup()));
    }

    // ==================================================================
    // 4. 全接受路径：所有 draft token 都被接受
    // ==================================================================
    private static void verifyAllAcceptedPath() {
        int V = 5;
        Random rnd = new Random(31337);
        Tensor same = torchRand(V, rnd);

        Sequence seq = new Sequence(new int[]{1}, SamplingParams.builder()
                .maxTokens(20).doSample(true).temperature(1.0).build());

        Tensor qProbs = org.bytedeco.pytorch.global.torch.softmax(
                same.select(0, 0), 0L);
        int draftTok = (int) org.bytedeco.pytorch.global.torch.multinomial(qProbs, 1L).item_long();

        Tensor tRow = same;
        Tensor dRow = same;

        RejectionSampler.Result res = RejectionSampler.sample(
                List.of(draftTok), tRow, dRow, seq, new Random(5));
        check("p==q 时 draft token 必被接受", res.numAccepted == 1 && res.allAccepted,
                "accepted=" + res.numAccepted + " allAccepted=" + res.allAccepted);
    }

    // ==================================================================
    // helpers
    // ==================================================================

    /** 由概率向量构造 logits（log 概率，单调变换，softmax 后还原）。shape [1, V]。 */
    private static Tensor logitsFrom(float[] probs) {
        float[] lg = new float[probs.length];
        for (int i = 0; i < probs.length; i++) {
            lg[i] = (float) Math.log(Math.max(1e-9, probs[i]));
        }
        return tensor(lg).reshape(new long[]{1, probs.length});
    }

    private static Tensor torchRand(int V, Random rnd) {
        float[] v = new float[V];
        for (int i = 0; i < V; i++) v[i] = rnd.nextFloat() * 4f - 2f;
        return tensor(v).reshape(new long[]{1, V});
    }

    /** 把 [1, V] 展开成 [k, V]（每行相同）。 */
    private static Tensor expandRows(Tensor t, int k) {
        return t.expand(new long[]{k, t.size(1)}).contiguous();
    }

    /** 恒定返回同一份 logits 的 draft 模型桩。 */
    private static final class StubDraft implements SpeculativeDecoder.DraftModel {
        private final Tensor logits;

        StubDraft(Tensor logits) { this.logits = logits; }

        @Override
        public Tensor nextLogits(Sequence seq, int lastToken) {
            return logits.select(0, 0);
        }

        @Override
        public void acceptToken(Sequence seq, int tokenId) { }

        @Override
        public void rejectToken(Sequence seq, int rejectedToken, int bonusToken) { }

        @Override
        public void reset(Sequence seq) { }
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
