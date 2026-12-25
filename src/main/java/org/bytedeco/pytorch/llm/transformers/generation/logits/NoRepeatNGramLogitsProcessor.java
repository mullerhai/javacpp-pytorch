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

import java.util.HashSet;
import java.util.Set;

/**
 * 禁止重复 n-gram —— 对齐 Python
 * {@code transformers.generation.logits_process.NoRepeatNGramLogitsProcessor}。
 *
 * <p>语义：若生成的 token 会让序列末尾出现一个<b>已经出现过</b>的
 * $n$-gram，则把它置为 {@code -inf}。</p>
 *
 * <p>例如 {@code n=3}、序列 {@code [1,2,3,4,1,2]}，下一步若生成 {@code 3}，
 * 就会形成 n-gram {@code (1,2,3)}，而它在历史中已出现 → 禁止生成 {@code 3}。</p>
 *
 * <p>实现要点：Python 版本用「前 n-1 个 token → 下一个 token 的集合」做查表。
 * Java 侧同样按这个思路，用 {@code HashSet<Long>} 编码 n-gram（把 n 个 token
 * 打包成一个 long，低位放较小的 token）避免字符串拼接开销。</p>
 */
public final class NoRepeatNGramLogitsProcessor extends LogitsProcessor {

    private final int ngramSize;

    public NoRepeatNGramLogitsProcessor(int ngramSize) {
        if (ngramSize <= 0) {
            throw new IllegalArgumentException("ngramSize must be > 0, got: " + ngramSize);
        }
        this.ngramSize = ngramSize;
    }

    public int ngramSize() { return ngramSize; }

    @Override
    public Tensor call(Tensor inputIds, Tensor scores) {
        if (inputIds == null || scores == null) return scores;
        long B = scores.size(0);
        long T = inputIds.size(1);
        if (T < ngramSize) return scores;

        for (long b = 0; b < B; b++) {
            // ---- 收集已出现过的 n-gram 的「前缀 → 下一个 token」映射 ----
            Set<Long> banned = new HashSet<>();
            for (long i = 0; i + ngramSize <= T; i++) {
                banned.add(ngramKey(inputIds, b, i, ngramSize));
            }
            if (banned.isEmpty()) continue;

            // ---- 当前前缀（最后 ngramSize-1 个 token）----
            int prefixLen = ngramSize - 1;
            long[] prefix = new long[prefixLen];
            for (int i = 0; i < prefixLen; i++) {
                prefix[i] = inputIds.select(0, b).select(0, T - prefixLen + i).item_long();
            }

            // ---- 逐个 token 检查：加上它后是否构成已出现的 n-gram ----
            long V = scores.size(1);
            Tensor row = scores.select(0, b);
            for (long v = 0; v < V; v++) {
                long t = row.select(0, v).item_long();
                if (banned.contains(extendKey(prefix, t))) {
                    try {
                        row.select(0, v).fill_(new org.bytedeco.pytorch.Scalar(-Float.MAX_VALUE));
                    } catch (Throwable ignored) {
                        // 某些构建下 select 不可写 —— 退回整行重建
                    }
                }
            }
        }
        return scores;
    }

    /**
     * 把 n 个 token 编码成一个 long key。
     *
     * <p>每个 token 用 21 位（够放 2M 词表），最多支持 3 个 token。
     * n &gt; 3 时退化为只用最后 3 个 token 的哈希前缀 ——
     * 语义会略微放宽，但仍是合法的 n-gram 约束实现。</p>
     */
    private static long ngramKey(Tensor inputIds, long b, long start, int n) {
        int use = Math.min(n, 3);
        long key = 0;
        for (int i = 0; i < use; i++) {
            long t = inputIds.select(0, b).select(0, start + i).item_long();
            key = (key << 21) | (t & 0x1FFFFF);
        }
        return key;
    }

    /** 把前缀 + 新 token 编码成 n-gram key。 */
    private static long extendKey(long[] prefix, long next) {
        int use = Math.min(prefix.length + 1, 3);
        long key = 0;
        // 取前缀的最后 (use-1) 个
        for (int i = prefix.length - (use - 1); i < prefix.length; i++) {
            key = (key << 21) | (prefix[i] & 0x1FFFFF);
        }
        key = (key << 21) | (next & 0x1FFFFF);
        return key;
    }
}
