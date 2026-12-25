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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.logits.LogitsProcessorList;
import org.bytedeco.pytorch.nn.Module;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

/**
 * Beam search —— 对齐 Python {@code transformers.GenerationMixin._beam_search}。
 *
 * <p>算法概要：</p>
 * <ol>
 *   <li>维护 {@code numBeams} 条候选序列，每条带一个累计 log-prob 分数；</li>
 *   <li>每步把每条 beam 的 logits 展开成 {@code numBeams × V} 个候选，
 *       取全局 top-{@code numBeams}；</li>
 *   <li>分数按 {@code length_penalty} 归一化：
 *       $\text{score} = \text{logprob} / (\text{len}^{\alpha})$
 *       （{@code length_penalty > 0} 偏好长序列，{@code < 0} 偏好短序列）；</li>
 *   <li>遇到 EOS 的 beam 进入「已完成」集合，不再扩展；</li>
 *   <li>最后按分数排序，返回 {@code numReturnSequences} 条。</li>
 * </ol>
 *
 * <p><b>与 Python 的差异</b>：Python 用 {@code group_beams} 做 diverse beam search
 * （按分组限制不同 beam 选同一个 token）。本实现提供基础的 beam search，
 * diverse 变体留待后续。</p>
 */
public final class BeamSearch {

    private BeamSearch() {}

    /** 一条 beam。 */
    private static final class Beam {
        final int[] tokens;
        final float[] logProbs;   // 每个位置的 log-prob
        final double score;      // 累计分数（含 length penalty）
        final boolean finished;

        Beam(int[] tokens, float[] logProbs, double score, boolean finished) {
            this.tokens = tokens;
            this.logProbs = logProbs;
            this.score = score;
            this.finished = finished;
        }
    }

    /**
     * 跑 beam search。
     *
     * @param model    模型
     * @param promptIds prompt token ids
     * @param g        生成配置（{@code numBeams} / {@code lengthPenalty} / ...）
     * @param maxContext 最大上下文长度
     */
    public static HFGenerator.GenerateOutput generate(Module model, int[] promptIds,
                                                      GenerationConfig g, int maxContext) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(promptIds, "promptIds");
        int numBeams = Math.max(2, g.numBeams);
        int numReturn = Math.max(1, Math.min(g.numReturnSequences, numBeams));
        double alpha = g.lengthPenalty;

        // 起始：numBeams 条相同的 prompt
        List<Beam> beams = new ArrayList<>(numBeams);
        for (int i = 0; i < numBeams; i++) {
            beams.add(new Beam(promptIds.clone(), new float[0], 0.0, false));
        }
        List<Beam> finished = new ArrayList<>();

        LogitsProcessorList processors = HFGenerator.buildProcessors(g);
        boolean useCache = g.useCache && CachedModelAdapter.supports(model);

        // KV cache：每条 beam 一份
        Tensor[][] beamKs = new Tensor[numBeams][];
        Tensor[][] beamVs = new Tensor[numBeams][];
        long[] beamPos = new long[numBeams];
        int numLayers = 0;

        for (int step = 0; step < g.maxNewTokens; step++) {
            // ---- 1. 对每条 beam 做一次 forward，拿到 logits ----
            List<float[]> beamLogProbs = new ArrayList<>(numBeams);
            List<int[]> beamNextTokens = new ArrayList<>(numBeams);
            for (int b = 0; b < beams.size(); b++) {
                Beam beam = beams.get(b);
                Tensor logits = forwardBeam(model, beam, beamKs, beamVs, beamPos, b,
                        useCache, numLayers);
                if (logits == null) continue;
                // logits [V] → log-softmax
                Tensor logProbs = org.bytedeco.pytorch.global.torch.log_softmax(logits, 0L);
                long V = logProbs.size(0);
                float[] lp = new float[(int) V];
                for (int v = 0; v < V; v++) lp[v] = logProbs.select(0, v).item_float();

                // 应用 logits processors（只对最后一个位置生效）
                Tensor processed = applyProcessors(processors, beam.tokens, logProbs);
                if (processed != logProbs) {
                    Tensor p2 = org.bytedeco.pytorch.global.torch.log_softmax(processed, 0L);
                    for (int v = 0; v < V; v++) lp[v] = p2.select(0, v).item_float();
                }
                beamLogProbs.add(lp);
            }
            if (beamLogProbs.isEmpty()) break;

            // ---- 2. 展开候选，取全局 top-k ----
            List<Candidate> candidates = new ArrayList<>();
            for (int b = 0; b < beams.size(); b++) {
                Beam beam = beams.get(b);
                float[] lp = beamLogProbs.get(b);
                int V = lp.length;
                // 只考虑 top-2*numBeams 个 token（Python 的做法，避免全展开）
                Integer[] order = new Integer[V];
                for (int i = 0; i < V; i++) order[i] = i;
                Arrays.sort(order, (x, y) -> Float.compare(lp[y], lp[x]));
                int consider = Math.min(V, numBeams * 2);
                for (int c = 0; c < consider; c++) {
                    int tok = order[c];
                    candidates.add(new Candidate(b, tok, beam.score + lp[tok]));
                }
            }
            candidates.sort(Comparator.comparingDouble((Candidate c) -> c.rawScore).reversed());

            // ---- 3. 选出新的 beams ----
            List<Beam> nextBeams = new ArrayList<>(numBeams);
            int[] srcBeam = new int[numBeams];
            for (int i = 0; i < candidates.size() && nextBeams.size() < numBeams; i++) {
                Candidate cand = candidates.get(i);
                Beam src = beams.get(cand.beamIdx);
                int[] newTokens = Arrays.copyOf(src.tokens, src.tokens.length + 1);
                newTokens[src.tokens.length] = cand.token;
                float[] newLps = Arrays.copyOf(src.logProbs, src.logProbs.length + 1);
                newLps[src.logProbs.length] = cand.tokenLogProb;
                boolean isEos = g.eosTokenIds.contains(cand.token);
                double norm = normalize(cand.rawScore, newTokens.length, alpha);
                Beam nb = new Beam(newTokens, newLps, norm, isEos);
                nextBeams.add(nb);
                srcBeam[nextBeams.size() - 1] = cand.beamIdx;
                if (isEos) {
                    finished.add(nb);
                    nextBeams.remove(nextBeams.size() - 1);
                    if (finished.size() >= numReturn * 2) break;
                }
            }
            if (nextBeams.isEmpty()) break;

            // ---- 4. KV cache 重排（保留被选中 beam 的缓存）----
            if (useCache) {
                Tensor[][] nk = new Tensor[nextBeams.size()][];
                Tensor[][] nv = new Tensor[nextBeams.size()][];
                long[] np = new long[nextBeams.size()];
                for (int i = 0; i < nextBeams.size(); i++) {
                    int s = srcBeam[i];
                    nk[i] = beamKs[s];
                    nv[i] = beamVs[s];
                    np[i] = beamPos[s] + 1;
                }
                beamKs = nk;
                beamVs = nv;
                beamPos = np;
            }
            beams = nextBeams;

            if (finished.size() >= numReturn * 2) break;
        }

        // ---- 5. 汇总 ----
        List<Beam> all = new ArrayList<>(finished);
        all.addAll(beams);
        all.sort(Comparator.comparingDouble((Beam b) -> b.score).reversed());
        int take = Math.min(numReturn, all.size());
        List<int[]> seqs = new ArrayList<>();
        List<float[]> scores = new ArrayList<>();
        for (int i = 0; i < take; i++) {
            seqs.add(all.get(i).tokens);
            scores.add(all.get(i).logProbs);
        }
        return new HFGenerator.GenerateOutput(seqs, scores);
    }

    /** length penalty 归一化。 */
    private static double normalize(double logProbSum, int length, double alpha) {
        if (alpha == 0.0) return logProbSum;
        return logProbSum / Math.pow(Math.max(1, length), alpha);
    }

    private static final class Candidate {
        final int beamIdx;
        final int token;
        final double rawScore;
        final float tokenLogProb;

        Candidate(int beamIdx, int token, double rawScore) {
            this.beamIdx = beamIdx;
            this.token = token;
            this.rawScore = rawScore;
            this.tokenLogProb = (float) rawScore;
        }
    }

    /** 对一条 beam 做 forward，返回最后一个位置的 logits（{@code [V]}）。 */
    private static Tensor forwardBeam(Module model, Beam beam,
                                      Tensor[][] beamKs, Tensor[][] beamVs, long[] beamPos,
                                      int b, boolean useCache, int numLayersRef) {
        int T = beam.tokens.length;
        long[][] idsArr = new long[T][1];
        for (int i = 0; i < T; i++) idsArr[i][0] = beam.tokens[i];
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(idsArr).reshape(new long[]{1, T});
        if (!useCache) {
            Tensor logits = model.forward(ids);
            long Lt = logits.size(1);
            return logits.slice(1, new org.bytedeco.pytorch.LongOptional(Lt - 1),
                            new org.bytedeco.pytorch.LongOptional(Lt), 1)
                    .squeeze(1).squeeze(0).contiguous();
        }
        // 有缓存：只喂最后一个 token
        long[][] last = new long[1][1];
        last[0][0] = beam.tokens[T - 1];
        Tensor lastIds = org.bytedeco.pytorch.global.torch.tensor(last).reshape(new long[]{1, 1});
        long pastLen = beamPos[b];
        Tensor[] pastKs = beamKs[b];
        Tensor[] pastVs = beamVs[b];
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                CachedModelAdapter.forwardCached(model, lastIds, pastLen, pastKs, pastVs);
        int numLayers = r.numLayers();
        beamKs[b] = CachedModelAdapter.concat(pastKs, r.newKs, numLayers);
        beamVs[b] = CachedModelAdapter.concat(pastVs, r.newVs, numLayers);
        beamPos[b] = pastLen + 1;
        Tensor l = CachedModelAdapter.lastStepLogits(r.logits());
        return l.select(0, 0);
    }

    private static Tensor applyProcessors(LogitsProcessorList list, int[] tokens, Tensor scores) {
        if (list == null || list.isEmpty()) return scores;
        long[] a = new long[tokens.length];
        for (int i = 0; i < a.length; i++) a[i] = tokens[i];
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(a).unsqueeze(0);
        return list.call(ids, scores);
    }
}
