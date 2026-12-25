/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.generation.stopping;

import org.bytedeco.pytorch.Tensor;

import java.util.ArrayList;
import java.util.List;

/**
 * HF-style stopping criteria container.
 *
 * <p>Mirrors {@code transformers/generation/stopping_criteria.py:StoppingCriteriaList}.
 * Each criterion receives the current input ids and the latest scores; it
 * returns {@code true} to halt generation.
 *
 * <p>Provided criteria:
 * <ul>
 *   <li>{@link MaxLengthCriteria}</li>
 *   <li>{@link MaxNewTokensCriteria}</li>
 *   <li>{@link MaxTimeCriteria}</li>
 *   <li>{@link EosTokenCriteria}</li>
 *   <li>{@link StopSequenceCriteria}</li>
 * </ul>
 */
public class StoppingCriteriaList extends ArrayList<StoppingCriteria> {

    private static final long serialVersionUID = 1L;

    public StoppingCriteriaList() {}

    public StoppingCriteriaList(Iterable<StoppingCriteria> seed) {
        for (StoppingCriteria c : seed) add(c);
    }

    public boolean call(Tensor inputIds, Tensor scores) {
        for (StoppingCriteria c : this) {
            if (c.call(inputIds, scores)) return true;
        }
        return false;
    }

    /**
     * @return maximum {@link StoppingCriteria#getMaxLength()} across all
     *         criteria, or {@link Integer#MAX_VALUE} when none.
     */
    public int maxLength() {
        int max = Integer.MAX_VALUE;
        for (StoppingCriteria c : this) {
            int m = c.getMaxLength();
            if (m < max) max = m;
        }
        return max;
    }

    /**
     * 基于<b>已生成的 token 序列</b>判断是否该停止。
     *
     * <p>{@link #call(Tensor, Tensor)} 需要把整个序列编码成 Tensor 才能判断，
     * 而在生成热路径上每步都构造 Tensor 太浪费。这里直接给出基于
     * {@code int[]} 的重载，让 criteria 可以直接读 token id。</p>
     *
     * @param generated 已生成的 token（含 prompt）
     * @return true 表示应停止
     */
    public boolean shouldStop(java.util.List<Integer> generated, Tensor scores) {
        for (StoppingCriteria c : this) {
            if (c instanceof TokenSequenceCriteria tsc) {
                if (tsc.shouldStop(generated)) return true;
                continue;
            }
            // 需要 Tensor 的 criteria：用已生成的 token 构造一次
            if (c.call(toTensor(generated), scores)) return true;
        }
        return false;
    }

    private static Tensor toTensor(java.util.List<Integer> tokens) {
        long[] a = new long[tokens.size()];
        for (int i = 0; i < a.length; i++) a[i] = tokens.get(i);
        return org.bytedeco.pytorch.global.torch.tensor(a).unsqueeze(0);
    }
}
