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
package org.bytedeco.pytorch.llm.transformers.generation.logits;

import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.softmax;
import static org.bytedeco.pytorch.global.torch.sort;

/**
 * Typical-P 采样 —— 对齐 Python
 * {@code transformers.generation.logits_process.TypicalLogitsWarper}。
 *
 * <p>算法（{@code _getTypicalDistribution}）：</p>
 * <ol>
 *   <li>把 logits 变成概率 $p_i$；</li>
 *   <li>计算每个位置与其<b>期望偏移</b> $E = \sum_i |p_i - q_i|$ 的距离，
 *       其中 $q_i$ 是「把 $p$ 排序后按均匀分布重新分配」的概率；</li>
 *   <li>按距离升序排列，取累加概率首次超过 {@code mass}（即 $1 - \text{typical\_p}$）
 *       的那一段作为保留集合；</li>
 *   <li>不在保留集合里的位置置为 {@code -inf}。</li>
 * </ol>
 *
 * <p>直觉：typical sampling 保留的是「概率分布最典型（typical）」的那部分 token，
 * 比 top-p 更能避免长尾噪声，同时又不像 top-k 那样硬截断。</p>
 */
public final class TypicalPLogitsWarper extends LogitsProcessor {

    private final float mass;
    private final int minTokensToKeep;

    public TypicalPLogitsWarper(float typicalP) {
        this(typicalP, 1);
    }

    public TypicalPLogitsWarper(float typicalP, int minTokensToKeep) {
        if (typicalP < 0 || typicalP > 1) {
            throw new IllegalArgumentException("typicalP must be in [0,1], got: " + typicalP);
        }
        if (minTokensToKeep < 1) {
            throw new IllegalArgumentException("minTokensToKeep must be >= 1, got: " + minTokensToKeep);
        }
        this.mass = 1.0f - typicalP;
        this.minTokensToKeep = minTokensToKeep;
    }

    public float typicalP() { return 1.0f - mass; }
    public float mass() { return mass; }
    public int minTokensToKeep() { return minTokensToKeep; }

    @Override
    public Tensor call(Tensor inputIds, Tensor scores) {
        if (scores == null) return scores;
        long B = scores.size(0);
        long V = scores.size(1);
        if (V <= minTokensToKeep) return scores;

        for (long b = 0; b < B; b++) {
            Tensor row = scores.select(0, b);
            Tensor probs = softmax(row, 0L); // [V]

            // 排序后的概率（降序）
            Tensor sorted = sort(probs, 0L, /*descending=*/true).get0();

            int n = (int) V;
            // 期望偏移 E = sum |p_i - q_i|，其中 q 是排序后按均匀分布重排的概率
            // 注意：Python 的实现里 q 是「原始顺序下按排序名次分配的概率」。
            double[] p = new double[n];
            for (int i = 0; i < n; i++) p[i] = probs.select(0, i).item_double();
            double[] pSorted = new double[n];
            for (int i = 0; i < n; i++) pSorted[i] = sorted.select(0, i).item_double();

            // rank[i] = p_i 在降序排列中的名次
            int[] rank = new int[n];
            java.util.Arrays.fill(rank, -1);
            for (int r = 0; r < n; r++) {
                for (int i = 0; i < n; i++) {
                    if (rank[i] < 0 && pSorted[r] == p[i]) {
                        rank[i] = r;
                        break;
                    }
                }
            }
            // 累计期望偏移
            double[] shift = new double[n];
            double cum = 0.0;
            for (int r = 0; r < n; r++) {
                cum += Math.abs(pSorted[r] - (1.0 / n));
                shift[r] = cum;
            }
            // 每个 token 的距离
            double[] dev = new double[n];
            for (int i = 0; i < n; i++) dev[i] = shift[rank[i]];

            // 按距离升序取，累计概率达 mass
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) order[i] = i;
            java.util.Arrays.sort(order, (x, y) -> Double.compare(dev[x], dev[y]));

            double acc = 0.0;
            int keep = minTokensToKeep;
            java.util.Set<Integer> kept = new java.util.HashSet<>();
            for (int idx : order) {
                if (keep >= minTokensToKeep && acc >= mass) break;
                kept.add(idx);
                acc += p[idx];
                keep++;
            }
            // 兜底：至少保留 minTokensToKeep 个
            for (int idx : order) {
                if (kept.size() >= Math.max(minTokensToKeep, keep)) break;
                kept.add(idx);
            }

            for (int i = 0; i < n; i++) {
                if (!kept.contains(i)) {
                    try {
                        row.select(0, i).fill_(new org.bytedeco.pytorch.Scalar(-Float.MAX_VALUE));
                    } catch (Throwable ignored) {
                        // 忽略写入失败
                    }
                }
            }
        }
        return scores;
    }
}
