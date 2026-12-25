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
package org.bytedeco.pytorch.llm.transformers.generation.stopping;

import java.util.List;

/**
 * 基于 token id 序列的停止条件 —— 无需构造 Tensor 即可判断。
 *
 * <p>用于「停止字符串」（stop sequences）与「EOS token 列表」两类条件：
 * 二者的判断都只依赖已生成的 token 序列，与 logits 无关。</p>
 */
public class TokenSequenceCriteria extends StoppingCriteria {

    private final List<int[]> sequences;
    private final boolean matchWholeSequence;

    public TokenSequenceCriteria(List<int[]> sequences) {
        this(sequences, false);
    }

    public TokenSequenceCriteria(List<int[]> sequences, boolean matchWholeSequence) {
        this.sequences = sequences == null ? List.of() : List.copyOf(sequences);
        this.matchWholeSequence = matchWholeSequence;
    }

    public List<int[]> sequences() { return sequences; }
    public boolean matchWholeSequence() { return matchWholeSequence; }

    /**
     * 判断已生成的 token 序列是否命中任一停止序列。
     *
     * @param generated 已生成的 token（含 prompt）
     */
    public boolean shouldStop(List<Integer> generated) {
        if (sequences.isEmpty() || generated == null) return false;
        int n = generated.size();
        for (int[] seq : sequences) {
            if (seq == null || seq.length == 0) continue;
            if (matchWholeSequence) {
                if (n == seq.length) {
                    boolean match = true;
                    for (int i = 0; i < seq.length; i++) {
                        if (generated.get(i) != seq[i]) { match = false; break; }
                    }
                    if (match) return true;
                }
            } else {
                // 只要序列尾部出现该 pattern 即停止
                if (n >= seq.length) {
                    boolean match = true;
                    int off = n - seq.length;
                    for (int i = 0; i < seq.length; i++) {
                        if (generated.get(off + i) != seq[i]) { match = false; break; }
                    }
                    if (match) return true;
                }
            }
        }
        return false;
    }

    @Override
    public boolean call(org.bytedeco.pytorch.Tensor inputIds, org.bytedeco.pytorch.Tensor scores) {
        if (inputIds == null) return false;
        long[] shape = inputIds.shape();
        long seqLen = shape[shape.length - 1];
        java.util.List<Integer> ids = new java.util.ArrayList<>((int) seqLen);
        for (long i = 0; i < seqLen; i++) {
            ids.add((int) inputIds.select(0, inputIds.size(0) - 1).select(0, i).item_long());
        }
        return shouldStop(ids);
    }

    @Override
    public int getMaxLength() {
        int max = 0;
        for (int[] s : sequences) if (s != null) max = Math.max(max, s.length);
        return max;
    }
}
