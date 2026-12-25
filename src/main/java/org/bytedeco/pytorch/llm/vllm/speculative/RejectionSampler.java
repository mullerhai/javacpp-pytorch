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

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.sampling.Sampler;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.bytedeco.pytorch.global.torch.argmax;
import static org.bytedeco.pytorch.global.torch.multinomial;
import static org.bytedeco.pytorch.global.torch.softmax;

/**
 * <b>投机解码的拒绝采样器</b> —— 对齐 vLLM / HF 的 speculative sampling。
 *
 * <h2>算法</h2>
 * <p>draft 模型一次生成 $k$ 个候选 token $x_1 \dots x_k$，target 模型
 * 在<b>一次</b> forward 里验证这 $k$ 个 token。对第 $i$ 个位置：</p>
 *
 * <pre>
 *   p = target 分布（经采样参数处理后）
 *   q = draft 分布
 *
 *   r_i = min(1, p(x_i) / q(x_i))
 *
 *   以概率 r_i 接受 x_i；
 *   以概率 1 - r_i 拒绝，则从 (p(x) - q(x))_+ 归一化后的残差分布里采一个 token
 * </pre>
 *
 * <p>关键性质：<b>接受-拒绝采样不改变输出分布</b> ——
 * 最终每个位置的边缘分布严格等于 target 模型的分布 $p$。
 * 这是投机解码「加速但不改变结果」的理论保证。</p>
 *
 * <h2>收益来源</h2>
 * <p>draft 模型远小于 target（比如 1B vs 70B），单次 forward 便宜 70 倍。
 * 一轮投机解码用 1 次 draft forward（生成 k 个 token）+ 1 次 target forward
 * （验证 k 个 token），如果接受率 $\alpha$ 够高，平均每次 target forward
 * 能推进 $1/(1-\alpha)$ 个 token。</p>
 *
 * <p>典型配置：draft 接受率 $\alpha \approx 0.8$、$k = 5$ 时，
 * 理论上可获得 2~3 倍加速。</p>
 */
public final class RejectionSampler {

    private RejectionSampler() { }

    /**
     * 一轮投机解码的结果。
     */
    public static final class Result {
        /** 被接受的 token 数（不含拒绝后补采的那个 token）。 */
        public final int numAccepted;
        /** 实际产出的 token 列表（接受 + 拒绝后补采）。 */
        public final List<Integer> tokens;
        /** 是否因为全部接受而没有产生额外 token。 */
        public final boolean allAccepted;

        Result(int numAccepted, List<Integer> tokens, boolean allAccepted) {
            this.numAccepted = numAccepted;
            this.tokens = tokens;
            this.allAccepted = allAccepted;
        }

        @Override
        public String toString() {
            return "Result{accepted=" + numAccepted + ", tokens=" + tokens + "}";
        }
    }

    /**
     * 执行一轮拒绝采样。
     *
     * @param draftTokens draft 模型生成的候选 token（长度 $k$）
     * @param targetLogits target 模型对每个位置的 logits，shape {@code [k, V]}
     * @param draftLogits  draft 模型对每个位置的 logits，shape {@code [k, V]}
     * @param seq          目标序列（用于读取采样参数）
     * @param rng          随机源
     * @return 本轮结果
     */
    public static Result sample(List<Integer> draftTokens,
                                Tensor targetLogits,
                                Tensor draftLogits,
                                Sequence seq,
                                Random rng) {
        int k = draftTokens.size();
        if (k == 0) {
            return new Result(0, new ArrayList<>(), true);
        }
        if (targetLogits.dim() != 2 || draftLogits.dim() != 2) {
            throw new IllegalArgumentException(
                    "targetLogits/draftLogits must be [k, V], got "
                    + targetLogits.dim() + "D / " + draftLogits.dim() + "D");
        }
        if (targetLogits.size(0) < k) {
            throw new IllegalArgumentException(
                    "targetLogits has fewer positions than draft tokens: "
                    + targetLogits.size(0) + " < " + k);
        }

        List<Integer> out = new ArrayList<>(k + 1);
        int numAccepted = 0;

        for (int i = 0; i < k; i++) {
            Tensor pRow = targetLogits.select(0, i);   // [V]
            Tensor qRow = draftLogits.select(0, i);    // [V]

            // 复用主采样器的全部截断/惩罚策略，得到与普通解码<b>一致</b>的 p
            Tensor pFiltered = applySamplingPipeline(pRow, seq);

            // draft 分布 q：只做 softmax（draft 模型不做截断，否则分布会退化）
            Tensor qProbs = softmax(qRow, 0L);

            // p 的概率分布（归一化）
            Tensor pProbs = softmax(pFiltered, 0L);

            int draftToken = draftTokens.get(i);

            // r = min(1, p(x)/q(x))
            double pX = probAt(pProbs, draftToken);
            double qX = probAt(qProbs, draftToken);
            double r = (qX <= 0) ? 1.0 : Math.min(1.0, pX / qX);

            if (rng.nextDouble() < r) {
                // ---- 接受 ----
                out.add(draftToken);
                numAccepted++;
                seq.appendToken(draftToken);
                if (shouldStop(seq, draftToken)) {
                    return new Result(numAccepted, out, false);
                }
            } else {
                // ---- 拒绝：从残差分布 (p - q)_+ 采一个 token ----
                Tensor residual = residualDistribution(pProbs, qProbs, draftToken);
                int bonus = (int) multinomial(residual, 1L).item_long();
                out.add(bonus);
                seq.appendToken(bonus);
                // 拒绝后本轮结束：后续位置的前缀已经变了，必须重新投机
                return new Result(numAccepted, out, false);
            }
        }
        return new Result(numAccepted, out, true);
    }

    /**
     * 残差分布 $\max(0, p(x) - q(x))$，归一化后返回。
     *
     * <p>数学上：在拒绝事件下，从 $\frac{\max(0, p-q)}{\sum \max(0, p-q)}$ 采样，
     * 可以保证最终输出分布严格等于 $p$。</p>
     */
    private static Tensor residualDistribution(Tensor pProbs, Tensor qProbs, int draftToken) {
        Tensor diff = pProbs.sub(qProbs);
        Tensor clamped = diff.clamp_min(new Scalar(0.0));
        // 被拒绝的 draft token 本身不能再被采到（否则接受概率对不上）
        try {
            clamped = clamped.clone();
            clamped.select(0, draftToken).fill_(new Scalar(0.0));
        } catch (Throwable ignored) { }

        double sum = clamped.sum().item_float();
        if (!(sum > 1e-12)) {
            // 退化：残差为空 → 直接用 target 分布（等价于普通解码）
            return pProbs;
        }
        return clamped.div(new Scalar((float) sum));
    }

    private static double probAt(Tensor probs, int tokenId) {
        if (tokenId < 0 || tokenId >= (int) probs.size(0)) return 0.0;
        try {
            return probs.select(0, tokenId).item_float();
        } catch (Throwable t) {
            return 0.0;
        }
    }

    /**
     * 对 target logits 应用与主采样器完全一致的截断/惩罚流水线。
     *
     * <p>这是投机解码正确性的核心：如果这里用的分布 $p$ 与普通解码的
     * 分布不一致，投机解码就会改变输出 —— 那就失去了「无损加速」的意义。</p>
     */
    private static Tensor applySamplingPipeline(Tensor logits, Sequence seq) {
        // Sampler 内部把这些步骤封装在 sample() 里，这里通过一个
        // 「临时序列」复用同一套逻辑：构造一个只含 prompt 的影子序列，
        // 让 Sampler 走完截断流程，但拿到的是 logits 而不是 token。
        return Sampler.filterLogits(logits, seq);
    }

    /** 判断采样出的 token 是否应该终止生成。 */
    private static boolean shouldStop(Sequence seq, int tokenId) {
        var p = seq.samplingParams();
        boolean isStop = !p.ignoreEos && p.stopTokenIds.contains(tokenId);
        boolean maxReached = seq.numOutputTokens() >= p.maxTokens;
        if (isStop || maxReached) {
            seq.markFinished(isStop ? "stop" : "length");
            return true;
        }
        return false;
    }
}
