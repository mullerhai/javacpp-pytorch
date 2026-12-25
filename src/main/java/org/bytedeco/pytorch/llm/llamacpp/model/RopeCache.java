/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */

package org.bytedeco.pytorch.llm.llamacpp.model;

/**
 * Rotary position embedding cos/sin cache (llama-style).
 *
 * <p>★ RoPE 风格：<b>half-split</b>（HF 的 {@code rotate_half}）★</p>
 *
 * <p>★ 为什么不是交错（interleaved）★</p>
 *
 * <p>HF 的 Qwen3 / Llama / Mistral 全部用 {@code rotate_half}：
 * 把 head_dim 切成前后两半，<b>前半和后半配对</b>旋转：</p>
 *
 * <pre>
 *   x1 = x[0     .. half)      // 前半
 *   x2 = x[half  .. D)         // 后半
 *   out[0     .. half) = x1*cos - x2*sin
 *   out[half .. D)    = x1*sin + x2*cos
 * </pre>
 *
 * <p>而 llama.cpp 的 <b>NORM</b> 型 RoPE 恰好也是这个布局。
 * 之前这里实现成了<b>交错</b>（{@code (x0,x1),(x2,x3)…}）——
 * 位置 0 时 cos=1、sin=0，两者结果相同，所以「单点前向」看起来是对的
 * （实测 cosine = 0.9995），但位置 &gt; 0 时频率项对不上，
 * 注意力分数逐渐漂移（实测 28 步平均 cosine 只有 0.717），
 * 生成出来是 {@code "\n\n<|im_start|>…"} 这种无意义重复。</p>
 *
 * <p>本类与项目自研的 HF 侧
 * {@code org.bytedeco.pytorch.llm.modules.RotaryEmbedding.apply}
 * 保持一致（half-split）。</p>
 *
 * <p>如果确实需要交错风格（少数 GPT-NeoX / Falcon 导出），
 * 用 {@link #applyInterleaved} 。</p>
 */
public final class RopeCache {
    private final int nRot;
    private final int nCtx;
    /** cos[pos * nRot + i]，i 取遍 [0, nRot)。 */
    private final float[] cos;
    private final float[] sin;

    public RopeCache(int nRot, int nCtx, float theta) {
        this.nRot = Math.max(2, nRot);
        this.nCtx = Math.max(1, nCtx);
        this.cos = new float[this.nCtx * this.nRot];
        this.sin = new float[this.nCtx * this.nRot];
        float base = theta > 0 ? theta : 10000f;
        // ★ half-split：只有 nRot/2 个频率，对应前后两半的配对 ★
        int half = this.nRot / 2;
        for (int pos = 0; pos < this.nCtx; pos++) {
            for (int i = 0; i < half; i++) {
                double freq = 1.0 / Math.pow(base, (double) (2.0 * i) / (double) this.nRot);
                double ang = pos * freq;
                int idx = pos * this.nRot + i;
                float c = (float) Math.cos(ang);
                float s = (float) Math.sin(ang);
                cos[idx] = c;
                sin[idx] = s;
                // 后半段复用同一组 cos/sin（配对时要用同一个角度）
                cos[idx + half] = c;
                sin[idx + half] = s;
            }
        }
    }

    /**
     * 应用 RoPE（<b>half-split</b> / {@code rotate_half} 风格），原地修改。
     *
     * @param x   head_dim 长度的向量（实际只处理前 {@code nRot} 维）
     * @param pos 位置序号
     */
    public void apply(float[] x, int pos) {
        if (x == null || x.length < 2) return;
        int p = Math.min(Math.max(pos, 0), nCtx - 1);
        int n = Math.min(x.length, nRot);
        int half = n / 2;
        if (half < 1) return;
        int base = p * nRot;
        for (int i = 0; i < half; i++) {
            float c = cos[base + i];
            float s = sin[base + i];
            float x1 = x[i];
            float x2 = x[i + half];
            x[i] = x1 * c - x2 * s;
            x[i + half] = x1 * s + x2 * c;
        }
    }

    /**
     * 应用 RoPE（<b>交错</b>风格：{@code (x0,x1),(x2,x3)…}），原地修改。
     *
     * <p>仅供少数确实使用交错 RoPE 的模型使用；
     * Qwen3 / Llama / Mistral / DeepSeek 都要用 {@link #apply} 。</p>
     */
    public void applyInterleaved(float[] x, int pos) {
        if (x == null || x.length < 2) return;
        int p = Math.min(Math.max(pos, 0), nCtx - 1);
        int n = Math.min(x.length, nRot);
        if ((n & 1) == 1) n--;
        int base = p * nRot;
        for (int i = 0; i < n; i += 2) {
            float c = cos[base + i];
            float s = sin[base + i];
            float x0 = x[i];
            float x1 = x[i + 1];
            x[i] = x0 * c - x1 * s;
            x[i + 1] = x0 * s + x1 * c;
        }
    }
}
