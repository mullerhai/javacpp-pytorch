/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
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
    20| * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.generation;

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.logits.LogitsProcessorList;
import org.bytedeco.pytorch.llm.transformers.generation.logits.NoRepeatNGramLogitsProcessor;
import org.bytedeco.pytorch.llm.transformers.generation.logits.TypicalPLogitsWarper;
import org.bytedeco.pytorch.llm.transformers.generation.stopping.StoppingCriteriaList;
import org.bytedeco.pytorch.nn.Module;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.argmax;
import static org.bytedeco.pytorch.global.torch.multinomial;
import static org.bytedeco.pytorch.global.torch.softmax;
import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * 对齐 Python {@code transformers.GenerationMixin.generate()} 的生成器。
 *
 * <p>相比旧的 {@link Generator}，本类补齐了以下能力：</p>
 * <table>
 *   <caption>能力对照</caption>
 *   <tr><th>能力</th><th>说明</th></tr>
 *   <tr><td>KV cache 增量解码</td><td>只喂最后一个 token，历史走缓存 ——
 *       时间复杂度从 O(T²) 降到 O(T)</td></tr>
 *   <tr><td>beam search</td><td>{@code numBeams > 1} 时启用</td></tr>
 *   <tr><td>多返回序列</td><td>{@code numReturnSequences > 1}</td></tr>
 *   <tr><td>完整 logits pipeline</td><td>复用 {@code LogitsProcessorList}，
 *       顺序与 Python 一致</td></tr>
 *   <tr><td>stopping criteria</td><td>复用 {@code StoppingCriteriaList}</td></tr>
 *   <tr><td>无 KV cache 回退</td><td>模型不支持缓存时退化为全量重算</td></tr>
 * </table>
 *
 * <p><b>Python 的 logits pipeline 顺序</b>（{@code _get_logits_processor}）：</p>
 * <pre>
 *   1. min_length / forced_eos  (MinLengthLogitsProcessor)
 *   2. bad_words               (NoBadWordsLogitsProcessor)
 *   3. force_words              (ForcedBOSTokenLogitsProcessor)
 *   4. repetition_penalty
 *   5. encoder_repetition_penalty
 *   6. no_repeat_ngram
 *   7. temperature
 *   8. top_k
 *   9. top_p
 *   10. min_p
 *   11. typical_p
 *   12. epsilon / eta (contrastive)
 *   13. suppress_tokens
 * </pre>
 */
public final class HFGenerator {

    private HFGenerator() {}

    /** 生成结果。 */
    public record GenerateOutput(
            List<int[]> sequences,
            List<float[]> scores
    ) {
        public int[] first() { return sequences.isEmpty() ? new int[0] : sequences.get(0); }
    }

    // ==================================================================
    // 便捷入口
    // ==================================================================

    /**
     * 生成并返回<b>新生成的 token</b>（不含 prompt）。
     *
     * <p>与 HuggingFace {@code model.generate()} 的语义一致：返回的序列里
     * <b>没有</b> prompt 部分。</p>
     *
     * <p>★ 这一点很关键 ★：直接把完整序列（含 prompt）decode 出来，得到的是
     * 「system You are a helpful assistant. user 中国的义务教育包括哪些阶段？…」
     * 这样的<b>复述</b>，而不是模型的回答。</p>
     */
    public static int[] generate(Module model, int[] promptIds, GenerationConfig gen, int maxContext) {
        GenerateOutput out = generateFull(model, promptIds, gen, maxContext);
        int[] full = out.first();
        // generateFull 返回的是「prompt + 生成」，这里切掉 prompt 前缀。
        if (full.length <= promptIds.length) {
            return new int[0];
        }
        int[] genOnly = new int[full.length - promptIds.length];
        System.arraycopy(full, promptIds.length, genOnly, 0, genOnly.length);
        return genOnly;
    }

    /** 生成并返回全部序列（beam search / 多返回时长度 &gt; 1）。 */
    public static GenerateOutput generateFull(Module model, int[] promptIds,
                                              GenerationConfig gen, int maxContext) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(promptIds, "promptIds");
        GenerationConfig g = gen == null ? GenerationConfig.greedy() : gen;
        if (maxContext <= 0) maxContext = 2048;

        boolean wasTraining = model.is_training();
        model.eval();
        try {
            if (g.numBeams > 1) {
                return BeamSearch.generate(model, promptIds, g, maxContext);
            }
            return generateSingle(model, promptIds, g, maxContext);
        } finally {
            if (wasTraining) model.train(true);
        }
    }

    // ==================================================================
    // 单序列生成（greedy / sampling）
    // ==================================================================

    private static GenerateOutput generateSingle(Module model, int[] promptIds,
                                                 GenerationConfig g, int maxContext) {
        int numReturn = Math.max(1, g.numReturnSequences);
        List<int[]> seqs = new ArrayList<>();
        List<float[]> scores = new ArrayList<>();

        for (int r = 0; r < numReturn; r++) {
            Result res = runOne(model, promptIds, g, maxContext);
            seqs.add(res.tokens);
            scores.add(res.scores);
        }
        return new GenerateOutput(seqs, scores);
    }

    private static final class Result {
        final int[] tokens;
        final float[] scores;
        Result(int[] tokens, float[] scores) { this.tokens = tokens; this.scores = scores; }
    }

    private static Result runOne(Module model, int[] promptIds, GenerationConfig g, int maxContext) {
        boolean useCache = g.useCache && CachedModelAdapter.supports(model);

        // ---- 状态 ----
        List<Integer> seq = new ArrayList<>(promptIds.length + g.maxNewTokens);
        for (int id : promptIds) seq.add(id);
        List<Integer> generated = new ArrayList<>();
        float[] scoreAcc = new float[Math.max(1, g.maxNewTokens)];

        LogitsProcessorList processors = buildProcessors(g);
        StoppingCriteriaList stopping = buildStopping(g, promptIds.length);

        // ---- KV cache 状态 ----
        Tensor[] pastKs = null;
        Tensor[] pastVs = null;
        long position = 0;
        int numLayers = 0;

        // ---- prefill ----
        Tensor ids = tensor(toLongArray(promptIds)).unsqueeze(0); // [1, T]
        Tensor logits;
        if (useCache) {
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    CachedModelAdapter.forwardCached(model, ids, 0, null, null);
            logits = r.logits();
            pastKs = r.newKs;
            pastVs = r.newVs;
            numLayers = r.numLayers();
            position = promptIds.length;
            logits = CachedModelAdapter.lastStepLogits(logits); // [1, V]
        } else {
            logits = model.forward(ids);
            logits = CachedModelAdapter.lastStepLogits(logits);
        }
        Tensor lastScores = logits.select(0, 0); // [V]

        for (int step = 0; step < g.maxNewTokens; step++) {
            // ---- logits pipeline ----
            Tensor processed = applyProcessors(processors, seq, lastScores, g);
            // ---- 选 token ----
            int next;
            float score = 0f;
            if (g.doSample && g.temperature > 0) {
                Tensor probs = softmax(processed, 0L);
                Tensor picked = multinomial(probs, 1L);
                next = (int) picked.item_long();
                score = (float) probs.select(0, next).item_double();
            } else {
                Tensor idx = argmax(processed);
                next = (int) idx.item_long();
                score = (float) processed.select(0, next).item_double();
            }
            generated.add(next);
            seq.add(next);
            if (step < scoreAcc.length) scoreAcc[step] = score;

            // ---- stopping criteria ----
            if (stopping.shouldStop(seq, processed)) break;
            if (g.eosStop && g.eosTokenIds.contains(next)) break;

            // ---- 下一步 forward ----
            if (useCache) {
                Tensor nextIds = tensor(new long[]{next}).unsqueeze(0); // [1, 1]
                org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                        CachedModelAdapter.forwardCached(model, nextIds, position, pastKs, pastVs);
                pastKs = CachedModelAdapter.concat(pastKs, r.newKs, numLayers);
                pastVs = CachedModelAdapter.concat(pastVs, r.newVs, numLayers);
                position++;
                Tensor l2 = CachedModelAdapter.lastStepLogits(r.logits()); // [1, V]
                lastScores = l2.select(0, 0);
            } else {
                // 无缓存：全量重算
                int start = Math.max(0, seq.size() - maxContext);
                long[] cur = new long[seq.size() - start];
                for (int i = 0; i < cur.length; i++) cur[i] = seq.get(start + i);
                Tensor t = tensor(cur).unsqueeze(0);
                Tensor l2 = model.forward(t);
                lastScores = CachedModelAdapter.lastStepLogits(l2).select(0, 0);
            }
        }

        int[] out = new int[seq.size()];
        for (int i = 0; i < seq.size(); i++) out[i] = seq.get(i);
        return new Result(out, scoreAcc);
    }

    // ==================================================================
    // logits processors
    // ==================================================================

    /** 按 Python 的顺序构建 logits processor 链。 */
    public static LogitsProcessorList buildProcessors(GenerationConfig g) {
        LogitsProcessorList list = new LogitsProcessorList();
        // 1. min_length（禁止在达到最小长度前生成 EOS）
        if (g.minNewTokens > 0 && !g.eosTokenIds.isEmpty()) {
            int[] eos = new int[g.eosTokenIds.size()];
            for (int i = 0; i < eos.length; i++) eos[i] = g.eosTokenIds.get(i);
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.MinLengthLogitsProcessor(
                    g.minNewTokens, eos));
        }
        // 2. bad_words
        if (g.badWordsIds != null && !g.badWordsIds.isEmpty()) {
            List<int[]> bad = new ArrayList<>();
            for (List<Integer> seq : g.badWordsIds) {
                int[] a = new int[seq.size()];
                for (int i = 0; i < a.length; i++) a[i] = seq.get(i);
                bad.add(a);
            }
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.NoBadWordsLogitsProcessor(bad));
        }
        // 3. repetition_penalty
        if (g.repetitionPenalty > 0 && Math.abs(g.repetitionPenalty - 1.0) > 1e-6) {
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.RepetitionPenaltyLogitsProcessor(
                    (float) g.repetitionPenalty));
        }
        // 4. no_repeat_ngram_size
        if (g.noRepeatNgramSize > 0) {
            list.add(new NoRepeatNGramLogitsProcessor(g.noRepeatNgramSize));
        }
        // 5. temperature
        if (g.doSample && g.temperature > 0 && Math.abs(g.temperature - 1.0) > 1e-6) {
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.TemperatureLogitsWarper(
                    (float) g.temperature));
        }
        // 6. top_k
        if (g.doSample && g.topK > 0) {
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.TopKLogitsWarper(g.topK));
        }
        // 7. top_p
        if (g.doSample && g.topP > 0 && g.topP < 1.0) {
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.TopPLogitsWarper((float) g.topP));
        }
        // 8. min_p
        if (g.doSample && g.minP > 0) {
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.MinPLogitsWarper((float) g.minP));
        }
        // 9. typical_p
        if (g.doSample && g.typicalP > 0 && g.typicalP < 1.0) {
            list.add(new TypicalPLogitsWarper((float) g.typicalP));
        }
        // 10. suppress_tokens
        if (g.suppressTokens != null && g.suppressTokens.length > 0) {
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.SuppressTokensLogitsProcessor(
                    g.suppressTokens));
        }
        // 11. forced_bos / forced_eos
        if (g.forcedBosTokenId >= 0) {
            java.util.Map<Integer, Integer> m = new java.util.HashMap<>();
            m.put(0, g.forcedBosTokenId);
            list.add(new org.bytedeco.pytorch.llm.transformers.generation.logits.ForcedBOSTokenLogitsProcessor(m));
        }
        return list;
    }

    private static Tensor applyProcessors(LogitsProcessorList list, List<Integer> seq,
                                          Tensor scores, GenerationConfig g) {
        if (list == null || list.isEmpty()) return scores;
        long[] a = new long[seq.size()];
        for (int i = 0; i < a.length; i++) a[i] = seq.get(i);
        Tensor inputIds = tensor(a).unsqueeze(0);
        return list.call(inputIds, scores);
    }

    // ==================================================================
    // stopping criteria
    // ==================================================================

    public static StoppingCriteriaList buildStopping(GenerationConfig g, int promptLength) {
        StoppingCriteriaList list = new StoppingCriteriaList();
        list.add(new org.bytedeco.pytorch.llm.transformers.generation.stopping.MaxNewTokensCriteria(
                g.maxNewTokens));
        return list;
    }

    // ==================================================================
    // 工具
    // ==================================================================

    static long[] toLongArray(int[] a) {
        long[] out = new long[a.length];
        for (int i = 0; i < a.length; i++) out[i] = a[i];
        return out;
    }

    /** 取 {@code [V]} logits 的 argmax（比全局 argmax 快，且不做图外运算）。 */
    static int argmaxOf(Tensor logits) {
        return (int) argmax(logits).item_long();
    }

    /** 加一个常数（用于 length_penalty 的 beam 归一化）。 */
    static Tensor scale(Tensor t, double f) {
        return t.mul(new Scalar(f));
    }

    /** 取 {@code [V]} 里第 i 大的值。 */
    static float kthValue(Tensor logits, int k) {
        Tensor v = org.bytedeco.pytorch.global.torch.topk(logits, k + 1).get0();
        return v.select(0, k).item_float();
    }

    /** 在 {@code [V]} 上做 softmax。 */
    static Tensor softmax1d(Tensor logits) {
        return softmax(logits, 0L);
    }

    /** 取某一行的切片（{@code [B, V]} → {@code [V]}）。 */
    static Tensor row(Tensor t, int b) {
        return t.select(0, b);
    }

    /** 保留最后 {@code n} 个元素。 */
    static int[] tail(int[] a, int n) {
        if (a.length <= n) return a;
        int[] out = new int[n];
        System.arraycopy(a, a.length - n, out, 0, n);
        return out;
    }

    /** 用于 {@code LongOptional} 的辅助。 */
    static LongOptional opt(long v) {
        return new LongOptional(v);
    }
}
