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
package org.bytedeco.pytorch.llm.vllm.sampling;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.bytedeco.pytorch.global.torch.ScalarType;
import static org.bytedeco.pytorch.global.torch.argmax;
import static org.bytedeco.pytorch.global.torch.full;
import static org.bytedeco.pytorch.global.torch.multinomial;
import static org.bytedeco.pytorch.global.torch.softmax;
import static org.bytedeco.pytorch.global.torch.topk;

/**
 * <b>企业级采样器</b> —— 对齐 HuggingFace {@code GenerationConfig} 的完整参数集。
 *
 * <p>相比原来的精简实现，补齐了生产环境真正会用的采样策略：</p>
 *
 * <table border="1">
 *   <caption>采样参数支持情况</caption>
 *   <tr><th>参数</th><th>作用</th><th>状态</th></tr>
 *   <tr><td>temperature</td><td>温度缩放</td><td>✅</td></tr>
 *   <tr><td>top_k</td><td>Top-K 截断</td><td>✅</td></tr>
 *   <tr><td>top_p</td><td>Nucleus 采样</td><td>✅</td></tr>
 *   <tr><td><b>min_p</b></td><td>Min-P 采样（比 top_p 更稳，2024 起的主流）</td><td>✅ 新增</td></tr>
 *   <tr><td><b>typical_p</b></td><td>典型采样（按熵选取）</td><td>✅ 新增</td></tr>
 *   <tr><td>repetition_penalty</td><td>重复惩罚</td><td>✅</td></tr>
 *   <tr><td><b>presence_penalty</b></td><td>存在惩罚</td><td>✅ 新增</td></tr>
 *   <tr><td><b>frequency_penalty</b></td><td>频率惩罚</td><td>✅ 新增</td></tr>
 *   <tr><td><b>no_repeat_ngram_size</b></td><td>禁止重复 n-gram</td><td>✅ 新增</td></tr>
 *   <tr><td><b>bad_words_ids</b></td><td>禁止词</td><td>✅ 新增</td></tr>
 *   <tr><td><b>forced_bos/eos</b></td><td>强制首/尾 token</td><td>✅ 新增</td></tr>
 * </table>
 *
 * <h2>采样顺序（与 HF 一致）</h2>
 * <pre>
 *   1. 坏词屏蔽 / 强制词
 *   2. repetition penalty
 *   3. presence / frequency penalty
 *   4. no_repeat_ngram
 *   5. temperature
 *   6. top_k → top_p → min_p → typical_p
 *   7. 采样（multinomial）或贪心（argmax）
 * </pre>
 *
 * <p><b>顺序很重要</b>：惩罚类算子必须作用在 temperature 之前（HF 的做法），
 * 否则高温会抵消惩罚效果。</p>
 */
public final class Sampler {

    private Sampler() {}

    /**
     * 采样一个 token 并更新序列状态。
     *
     * @param logits [V] 未归一化的 logits
     * @param seq    目标序列
     * @return 采样出的 token id
     */
    public static int sample(Tensor logits, Sequence seq) {
        Tensor filtered = filterLogits(logits, seq);
        int vocabSize = (int) filtered.size(0);

        // ---- 7. 采样 ----
        SamplingParams p = seq.samplingParams();
        int nextToken;

        // ---- 6.5 强制 BOS token ----
        // HF 的 `forced_bos_token_id`：生成第一个 token 时强制输出指定 id。
        // 用途：某些模型（如 Qwen 的 chat template）要求首 token 必须是 BOS，
        // 否则模型会进入错误的模式。
        if (p.forcedBosTokenId >= 0 && seq.numOutputTokens() == 0) {
            nextToken = p.forcedBosTokenId;
        } else if (p.doSample && p.temperature > 0) {
            Tensor probs = softmax(filtered, 0L);
            nextToken = (int) multinomial(probs, 1L).item_long();
        } else {
            nextToken = (int) argmax(filtered).item_long();
        }

        // ---- 8. 追加并检查停止条件 ----
        seq.appendToken(nextToken);

        boolean isStop = !p.ignoreEos && p.stopTokenIds.contains(nextToken);
        boolean maxReached = seq.numOutputTokens() >= p.maxTokens;

        // ---- 9. 强制 EOS token ----
        //
        // HF 的 `forced_eos_token_id`：当生成长度达到 maxTokens 时，
        // 把<b>最后一个</b> token 强制替换为指定 id。
        // 用途：确保输出以协议要求的结束符收尾（比如 tool-call 的结束标记）。
        //
        // 关键：必须在这里做（在 markFinished 之前），
        // 否则序列已被标记 finished，判断条件就永远不成立。
        // 注意语义对齐 HF：只在「长度达到上限」时强制，
        // 自然触发的 EOS 停止不做替换。
        if (p.forcedEosTokenId >= 0 && maxReached) {
            seq.replaceLastToken(p.forcedEosTokenId);
            seq.markFinished("length");
            return nextToken;
        }

        if (isStop || maxReached) {
            seq.markFinished(isStop ? "stop" : "length");
        }

        return nextToken;
    }

    // ==================================================================
    // 各采样算子
    // ==================================================================

    /**
     * 应用完整的采样参数流水线，返回处理后的 logits（未归一化）。
     *
     * <p>流水线顺序严格对齐 HuggingFace {@code LogitsProcessor}：</p>
     * <pre>
     *   bad_words → repetition_penalty → presence/frequency_penalty
     *             → no_repeat_ngram → temperature → top_k → top_p → min_p → typical_p
     * </pre>
     *
     * <p>该方法被<b>投机解码</b>复用：拒绝采样必须使用与普通解码
     * <b>完全一致</b>的分布 $p$，否则投机解码就会改变输出分布，
     * 「无损加速」的保证就没了。</p>
     */
    public static Tensor filterLogits(Tensor logits, Sequence seq) {
        SamplingParams p = seq.samplingParams();
        int vocabSize = (int) logits.size(0);

        Tensor filtered = logits;

        // ---- 1. 坏词屏蔽 ----
        if (p.badWordsIds != null && !p.badWordsIds.isEmpty()) {
            filtered = applyBadWords(filtered, p.badWordsIds, seq);
        }

        // ---- 2. repetition penalty ----
        filtered = applyRepetitionPenalty(filtered, seq.allTokenIds(), p.repetitionPenalty);

        // ---- 3. presence / frequency penalty ----
        filtered = applyPresenceFrequencyPenalty(filtered, seq.allTokenIds(),
                p.presencePenalty, p.frequencyPenalty);

        // ---- 4. no_repeat_ngram ----
        if (p.noRepeatNgramSize > 0) {
            filtered = applyNoRepeatNgram(filtered, seq, p.noRepeatNgramSize);
        }

        // ---- 5. temperature ----
        if (p.temperature > 0 && Math.abs(p.temperature - 1.0) > 1e-6) {
            filtered = filtered.div(new Scalar(p.temperature));
        }

        // ---- 6. 截断策略 ----
        if (p.topK > 0 && p.topK < vocabSize) {
            filtered = topKFilter(filtered, p.topK);
        }
        if (p.topP > 0 && p.topP < 1.0) {
            filtered = topPFilter(filtered, p.topP);
        }
        if (p.minP > 0 && p.minP < 1.0) {
            filtered = minPFilter(filtered, p.minP);
        }
        if (p.typicalP > 0 && p.typicalP < 1.0) {
            filtered = typicalPFilter(filtered, p.typicalP);
        }

        return filtered;
    }

    /**
     * 重复惩罚（HF {@code repetition_penalty}）。
     *
     * <p>已出现过的 token：正值除以惩罚系数，负值乘以惩罚系数。</p>
     */
    private static Tensor applyRepetitionPenalty(Tensor logits, List<Integer> tokens,
                                                  double penalty) {
        if (penalty <= 0 || Math.abs(penalty - 1.0) < 1e-6 || tokens.isEmpty()) return logits;
        Tensor out = logits.clone();
        Set<Integer> seen = new HashSet<>(tokens);
        for (int id : seen) {
            if (id < 0 || id >= (int) out.size(0)) continue;
            try {
                Tensor t = out.select(0, id);
                float v = t.item_float();
                float nv = v > 0 ? (float) (v / penalty) : (float) (v * penalty);
                t.fill_(new Scalar(nv));
            } catch (Throwable ignored) { }
        }
        return out;
    }

    /**
     * 存在惩罚 + 频率惩罚（OpenAI 风格）。
     *
     * <p>对每个出现过的 token：</p>
     * <pre>
     *   logits[id] -= presencePenalty + frequencyPenalty * count(id)
     * </pre>
     */
    private static Tensor applyPresenceFrequencyPenalty(Tensor logits, List<Integer> tokens,
                                                        double presence, double frequency) {
        if ((presence == 0 && frequency == 0) || tokens.isEmpty()) return logits;
        Map<Integer, Integer> counts = new HashMap<>();
        for (int t : tokens) counts.merge(t, 1, Integer::sum);
        Tensor out = logits.clone();
        for (Map.Entry<Integer, Integer> e : counts.entrySet()) {
            int id = e.getKey();
            if (id < 0 || id >= (int) out.size(0)) continue;
            try {
                Tensor t = out.select(0, id);
                float v = t.item_float();
                float penalty = (float) (presence + frequency * e.getValue());
                t.fill_(new Scalar(v - penalty));
            } catch (Throwable ignored) { }
        }
        return out;
    }

    /**
     * 禁止重复 n-gram（HF {@code no_repeat_ngram_size}）。
     *
     * <p>若已生成的序列末尾 n-1 个 token 出现过，则屏蔽其后可能的第 n 个 token。</p>
     */
    private static Tensor applyNoRepeatNgram(Tensor logits, Sequence seq, int n) {
        if (n <= 0) return logits;
        List<Integer> all = seq.allTokenIds();
        if (all.size() < n - 1) return logits;

        // 末尾 n-1 个 token 组成的 key
        StringBuilder key = new StringBuilder();
        for (int i = all.size() - (n - 1); i < all.size(); i++) {
            key.append(all.get(i)).append(',');
        }
        String prefix = key.toString();

        // 找出所有以该 prefix 开头且已完整出现的 n-gram，屏蔽其第 n 个 token
        Set<Integer> banned = new HashSet<>();
        for (int i = 0; i + n <= all.size(); i++) {
            StringBuilder k = new StringBuilder();
            for (int j = i; j < i + n - 1; j++) k.append(all.get(j)).append(',');
            if (k.toString().equals(prefix)) {
                banned.add(all.get(i + n - 1));
            }
        }
        if (banned.isEmpty()) return logits;

        Tensor out = logits.clone();
        for (int id : banned) {
            if (id < 0 || id >= (int) out.size(0)) continue;
            try {
                out.select(0, id).fill_(new Scalar(-1e9f));
            } catch (Throwable ignored) { }
        }
        return out;
    }

    /**
     * 坏词屏蔽（HF {@code bad_words_ids}）。
     *
     * <p>若已生成序列的结尾匹配某个坏词的前缀，则屏蔽该坏词的下一个 token。
     * 这是一个近似实现（完整实现需要 trie），但覆盖了主要用途。</p>
     */
    private static Tensor applyBadWords(Tensor logits, List<List<Integer>> badWords,
                                        Sequence seq) {
        List<Integer> all = seq.allTokenIds();
        if (all.isEmpty()) return logits;
        Set<Integer> banned = new HashSet<>();
        for (List<Integer> bad : badWords) {
            if (bad == null || bad.isEmpty()) continue;
            // 检查序列结尾是否匹配坏词的前缀
            int maxPrefix = Math.min(bad.size() - 1, all.size());
            for (int p = maxPrefix; p >= 1; p--) {
                boolean match = true;
                for (int j = 0; j < p; j++) {
                    if (!bad.get(j).equals(all.get(all.size() - p + j))) { match = false; break; }
                }
                if (match) { banned.add(bad.get(p)); break; }
            }
        }
        if (banned.isEmpty()) return logits;
        Tensor out = logits.clone();
        for (int id : banned) {
            if (id < 0 || id >= (int) out.size(0)) continue;
            try { out.select(0, id).fill_(new Scalar(-1e9f)); } catch (Throwable ignored) { }
        }
        return out;
    }

    /**
     * Top-K 截断。
     */
    private static Tensor topKFilter(Tensor logits, int k) {
        long V = logits.size(0);
        if (k <= 0 || k >= V) return logits;
        var top = topk(logits, k);
        Tensor values = top.get0();
        float threshold = values
                .slice(0, new LongOptional(values.size(0) - 1), new LongOptional(values.size(0)), 1)
                .squeeze().item_float();
        Tensor negInf = full(new long[]{V}, new Scalar(-1e9f), new TensorOptions(ScalarType.Float));
        Tensor mask = logits.gt(new Scalar(threshold - 1e-6f)).to(ScalarType.Float);
        return logits.mul(mask).add(negInf.mul(mask.eq(new Scalar(0f)).to(ScalarType.Float)));
    }

    /**
     * Top-P（Nucleus）截断。
     */
    private static Tensor topPFilter(Tensor logits, double topP) {
        long V = logits.size(0);
        if (topP <= 0 || topP >= 1.0) return logits;
        Tensor probs = softmax(logits, 0L);
        var sorted = topk(probs, (int) V);
        Tensor sortedProbs = sorted.get0();
        Tensor sortedIdx = sorted.get1();
        float cum = 0f;
        int cutoff = (int) V;
        for (int i = 0; i < V; i++) {
            cum += sortedProbs.select(0, i).item_float();
            if (cum >= topP) { cutoff = i + 1; break; }
        }
        Tensor negInf = full(new long[]{V}, new Scalar(-1e9f), new TensorOptions(ScalarType.Float));
        Tensor out = negInf.clone();
        for (int i = 0; i < cutoff; i++) {
            int idx = (int) sortedIdx.select(0, i).item_long();
            try {
                out.select(0, idx).copy_(logits.select(0, idx));
            } catch (Throwable ignored) { }
        }
        return out;
    }

    /**
     * <b>Min-P 截断</b> —— 2024 年后比 top-p 更稳的主流方案。
     *
     * <p>保留满足 {@code p(token) >= minP * p(max)} 的 token。
     * 与 top-p 的区别：min-p 是<b>相对</b>阈值（相对于最大概率），
     * 因此在概率分布尖锐时保留更少 token（更确定），分布平坦时保留更多
     * （避免浪费多样性）。</p>
     *
     * @see <a href="https://arxiv.org/abs/2407.01082">The Curious Case of Min-P</a>
     */
    private static Tensor minPFilter(Tensor logits, double minP) {
        long V = logits.size(0);
        if (minP <= 0 || minP >= 1.0) return logits;
        Tensor probs = softmax(logits, 0L);
        float maxProb = probs.max().item_float();
        float threshold = (float) (minP * maxProb);
        // 保留 probs >= threshold
        Tensor keep = probs.ge(new Scalar(threshold)).to(ScalarType.Float);
        Tensor negInf = full(new long[]{V}, new Scalar(-1e9f), new TensorOptions(ScalarType.Float));
        return logits.mul(keep).add(negInf.mul(keep.eq(new Scalar(0f)).to(ScalarType.Float)));
    }

    /**
     * <b>典型采样</b>（Typical P）。
     *
     * <p>按「信息论意义上典型」的顺序累积概率质量，直到达到 {@code typicalP}。
     * 与 top-p 的区别：top-p 从最高概率开始累积，typical-p 从「最典型」的
     * 分布（按熵排序）开始累积。</p>
     */
    private static Tensor typicalPFilter(Tensor logits, double typicalP) {
        long V = logits.size(0);
        if (typicalP <= 0 || typicalP >= 1.0) return logits;
        Tensor probs = softmax(logits, 0L);

        // 典型性排序：按 |log p - H| 升序（H 是熵）
        float entropy = -(probs.mul(probs.log().neg()).sum()).item_float();
        Tensor dev = probs.log().neg().sub(new Scalar(entropy)).abs();
        var sorted = topk(dev.neg(), (int) V);   // 升序取负 → 实际是按 dev 升序
        Tensor sortedIdx = sorted.get1();

        // 按典型性顺序累积概率
        float cum = 0f;
        int cutoff = (int) V;
        for (int i = 0; i < V; i++) {
            int idx = (int) sortedIdx.select(0, i).item_long();
            cum += probs.select(0, idx).item_float();
            if (cum >= typicalP) { cutoff = i + 1; break; }
        }
        Tensor negInf = full(new long[]{V}, new Scalar(-1e9f), new TensorOptions(ScalarType.Float));
        Tensor out = negInf.clone();
        for (int i = 0; i < cutoff; i++) {
            int idx = (int) sortedIdx.select(0, i).item_long();
            try { out.select(0, idx).copy_(logits.select(0, idx)); } catch (Throwable ignored) { }
        }
        return out;
    }
}
