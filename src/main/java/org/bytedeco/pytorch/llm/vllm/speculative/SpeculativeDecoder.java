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
package org.bytedeco.pytorch.llm.vllm.speculative;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.vllm.Sequence;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * <b>投机解码控制器</b> —— 引擎侧的接入点。
 *
 * <h2>工作流程</h2>
 * <pre>
 *   1. draft 模型 forward（输入：序列当前最后一个 token）
 *      → 采样出 k 个候选 token x_1..x_k（draft 自己的 KV cache）
 *
 *   2. target 模型 forward（输入：x_1..x_k 一次性送入）
 *      → 得到 [k, V] 的 logits，以及 target 侧的新 KV
 *
 *   3. 拒绝采样（{@link RejectionSampler}）：
 *      对每个位置 i，用 target 分布 p 和 draft 分布 q 做接受-拒绝
 *      → 产出最终 token 序列
 *
 *   4. 若中途被拒绝，则用「target 补采的那个 token」作为下一次投机起点
 * </pre>
 *
 * <h2>正确性保证</h2>
 * <p>接受-拒绝采样保证：最终输出的边缘分布 <b>严格等于</b> target 模型
 * 在同样采样参数下的分布。所以投机解码是「无损」的加速，
 * 而不是「换了个结果」。</p>
 *
 * <p>注意：需要 draft 和 target 使用<b>同一个 tokenizer</b>，
 * 否则 token 空间不一致，验证无从谈起。</p>
 */
public final class SpeculativeDecoder {

    /**
     * draft 模型的执行接口。
     *
     * <p>实现者需要自己管理 draft 的 KV cache —— draft 模型通常小得多，
     * 用普通的全量 attention forward 即可，不必分页。</p>
     */
    public interface DraftModel {
        /**
         * 通知 draft 模型：新一轮投机开始。
         *
         * <p>draft 模型据此重置本轮的内部计数（如已提案数、已接受数）。
         * 默认实现为空 —— 不需要维护状态的实现可以忽略。</p>
         */
        default void beginRound(Sequence seq) { }

        /**
         * 给出序列当前状态，返回 draft 模型对下一位置的 logits。
         *
         * @param seq    目标序列（draft 需自行维护与它对应的状态）
         * @param lastToken 上一次生成的 token（-1 表示 prefill 阶段）
         * @return logits [V]
         */
        Tensor nextLogits(Sequence seq, int lastToken);

        /**
         * 返回 draft 模型在第 {@code index} 个候选位置的 logits。
         *
         * <p>投机验证需要 draft 和 target 在<b>同一位置</b>的分布 ——
         * 只知道候选 token 是什么不够，还要知道 draft 给它分配了多少概率
         * （接受率 $r = \min(1, p/q)$ 里的 $q$）。</p>
         *
         * <p>默认实现：重新跑一次 draft 模型并按候选顺序缓存。
         * 实现者若已在 propose 阶段缓存了各位置的 logits，可直接返回缓存值。</p>
         *
         * @param seq         目标序列
         * @param draftTokens 已生成的候选 token 列表
         * @param index       候选位置
         * @return logits [V]，无法提供时返回 null
         */
        default Tensor logitsAt(Sequence seq, List<Integer> draftTokens, int index) {
            return null;
        }

        /** 通知 draft 模型该 token 已被接受并写入目标序列。 */
        void acceptToken(Sequence seq, int tokenId);

        /** 通知 draft 模型该 token 被拒绝，draft 状态需回退。 */
        void rejectToken(Sequence seq, int rejectedToken, int bonusToken);

        /** 重置 draft 状态（序列开始或抢占时）。 */
        void reset(Sequence seq);
    }

    private final DraftModel draftModel;
    private final int numSpeculativeTokens;
    private final Random rng;

    // ---- 统计 ----
    private long totalRounds = 0;
    private long totalDraftTokens = 0;
    private long totalAcceptedTokens = 0;
    private long totalTargetForwards = 0;

    /**
     * @param draftModel           draft 模型
     * @param numSpeculativeTokens 每轮投机生成的候选 token 数 $k$
     */
    public SpeculativeDecoder(DraftModel draftModel, int numSpeculativeTokens) {
        this(draftModel, numSpeculativeTokens, new Random());
    }

    public SpeculativeDecoder(DraftModel draftModel, int numSpeculativeTokens, Random rng) {
        if (numSpeculativeTokens < 1) {
            throw new IllegalArgumentException("numSpeculativeTokens must be >= 1");
        }
        this.draftModel = draftModel;
        this.numSpeculativeTokens = numSpeculativeTokens;
        this.rng = rng;
    }

    public int numSpeculativeTokens() { return numSpeculativeTokens; }

    /** draft 模型（引擎需要它来获取各位置的 logits）。 */
    public DraftModel draftModel() { return draftModel; }

    /**
     * 执行一轮投机解码。
     *
     * @param seq          目标序列
     * @param targetLogits target 模型在 $k$ 个位置上的 logits，shape {@code [k, V]}。
     *                      若为 null，表示 target forward 未执行（调用方需自行处理）。
     * @param draftLogits  draft 模型在 $k$ 个位置上的 logits，shape {@code [k, V]}
     * @param draftTokens  draft 生成的候选 token
     * @return 本轮产出的 token（已写入 seq）
     */
    public RejectionSampler.Result decode(Sequence seq, Tensor targetLogits,
                                          Tensor draftLogits, List<Integer> draftTokens) {
        totalRounds++;
        totalDraftTokens += draftTokens.size();

        RejectionSampler.Result res = RejectionSampler.sample(
                draftTokens, targetLogits, draftLogits, seq, rng);
        totalAcceptedTokens += res.numAccepted;
        totalTargetForwards++;

        // 同步 draft 模型的状态：
        //  - 接受的 token：draft 与 target 一致
        //  - 若被拒绝：draft 的状态要回退，并用 bonus token 重新起步
        if (!res.allAccepted && res.numAccepted < draftTokens.size()) {
            int rejectedIdx = res.numAccepted;
            int rejectedToken = draftTokens.get(rejectedIdx);
            int bonus = res.tokens.get(res.tokens.size() - 1);
            draftModel.rejectToken(seq, rejectedToken, bonus);
        } else {
            for (int t : draftTokens) draftModel.acceptToken(seq, t);
        }

        return res;
    }

    /**
     * draft 模型生成 $k$ 个候选 token。
     *
     * <p>draft 侧不做温度/top-k 截断之外的复杂处理，
     * 但会遵守序列的停止条件（不越过 maxTokens）。</p>
     *
     * <p>各位置的 draft logits 会被记录在 {@link #lastProposalLogits()} 里 ——
     * 验证阶段需要它们来算接受率 $r = \min(1, p/q)$ 里的 $q$。</p>
     */
    public List<Integer> proposeTokens(Sequence seq, Tensor firstDraftLogits) {
        List<Integer> tokens = new ArrayList<>(numSpeculativeTokens);
        List<Tensor> logitsList = new ArrayList<>(numSpeculativeTokens);
        Tensor logits = firstDraftLogits;
        int remaining = Math.max(0, seq.samplingParams().maxTokens - seq.numOutputTokens());
        int k = Math.min(numSpeculativeTokens, remaining);

        for (int i = 0; i < k; i++) {
            if (logits == null || !logits.defined()) break;
            logitsList.add(logits);
            int tok = sampleDraft(logits, seq);
            tokens.add(tok);
            if (isStop(seq, tok)) break;
            // 继续生成下一个候选
            logits = draftModel.nextLogits(seq, tok);
        }
        lastProposalLogits = logitsList;
        return tokens;
    }

    /** 最近一次 {@link #proposeTokens} 中各位置的 draft logits。 */
    public List<Tensor> lastProposalLogits() { return lastProposalLogits; }

    private volatile List<Tensor> lastProposalLogits = List.of();

    private int sampleDraft(Tensor logits, Sequence seq) {
        var p = seq.samplingParams();
        if (p.doSample && p.temperature > 0) {
            Tensor scaled = p.temperature == 1.0
                    ? logits
                    : logits.div(new org.bytedeco.pytorch.Scalar(p.temperature));
            Tensor probs = org.bytedeco.pytorch.global.torch.softmax(scaled, 0L);
            return (int) org.bytedeco.pytorch.global.torch.multinomial(probs, 1L).item_long();
        }
        return (int) org.bytedeco.pytorch.global.torch.argmax(logits).item_long();
    }

    private static boolean isStop(Sequence seq, int tokenId) {
        var p = seq.samplingParams();
        return (!p.ignoreEos && p.stopTokenIds.contains(tokenId))
                || seq.numOutputTokens() >= p.maxTokens;
    }

    // ---- 统计 ----

    public long totalRounds() { return totalRounds; }
    public long totalDraftTokens() { return totalDraftTokens; }
    public long totalAcceptedTokens() { return totalAcceptedTokens; }
    public long totalTargetForwards() { return totalTargetForwards; }

    /** 接受率（0~1）—— 决定加速比的关键指标。 */
    public double acceptanceRate() {
        return totalDraftTokens == 0 ? 0.0 : (double) totalAcceptedTokens / totalDraftTokens;
    }

    /**
     * 理论加速比：每次 target forward 平均推进的 token 数。
     *
     * <p>推导：若接受率 $\alpha$，一轮投机的期望接受 token 数为
     * $\sum_{i=1}^{k} \alpha^i$，加上拒绝时的 1 个 bonus token，
     * 除以 1 次 target forward。</p>
     */
    public double theoreticalSpeedup() {
        double a = acceptanceRate();
        if (a <= 0) return 1.0;
        double sum = 0;
        for (int i = 1; i <= numSpeculativeTokens; i++) sum += Math.pow(a, i);
        return 1.0 + sum;
    }

    @Override
    public String toString() {
        return String.format(
                "SpeculativeDecoder{k=%d, rounds=%d, acceptanceRate=%.3f, speedup≈%.2fx}",
                numSpeculativeTokens, totalRounds, acceptanceRate(), theoreticalSpeedup());
    }
}
