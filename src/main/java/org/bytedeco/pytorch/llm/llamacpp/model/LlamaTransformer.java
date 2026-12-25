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

package org.bytedeco.pytorch.llm.llamacpp.model;

import org.bytedeco.pytorch.llm.llamacpp.LlamaHParams;
import org.bytedeco.pytorch.llm.llamacpp.LlamaKvCache;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;

import java.util.HashMap;
import java.util.Map;

/**
 * Minimal transformer stack for in-process GGUF inference.
 *
 * <p>Weight lookup tries common GGUF key patterns (llama.cpp convert). When a
 * weight is missing, the layer uses identity / zero projections so tiny
 * synthetic models and partial loads still produce finite logits.
 */
public final class LlamaTransformer {

    private final LlamaModel model;
    private final LlamaHParams hp;
    private final RopeCache rope;
    private final Map<String, float[]> cache = new HashMap<>();
    /** 记录「GGUF 里确实没有这个张量」的键，避免每层反复去找。 */
    private final java.util.Set<String> missing = new java.util.HashSet<>();
    private final boolean gptStyle;

    /**
     * 权重缓存的<b>字节上限</b>（默认 512MB）。
     *
     * <p>为什么需要：GGUF 里的 bf16/f16 权重反量化成 {@code float[]} 后是
     * <b>2 倍宽</b> —— 1.5GB 的模型解出来 3GB，再全部缓存住就直接
     * OOM（堆上限只有 1.5GB）。加上上限后，超预算的权重会被逐出，
     * 需要时重新从 GGUF 读 —— 慢一点，但峰值内存可控。</p>
     */
    private long cacheBudgetBytes = 512L * 1024L * 1024L;
    /** 当前缓存占用的字节数。 */
    private long cacheBytes = 0;

    /** 设置权重缓存上限（字节）。传 0 表示不缓存。 */
    public LlamaTransformer cacheBudget(long bytes) {
        this.cacheBudgetBytes = bytes;
        return this;
    }

    /** 当前缓存占用字节数。 */
    public long cacheBytes() { return cacheBytes; }

    public LlamaTransformer(LlamaModel model, int nCtx) {
        this.model = model;
        this.hp = model.hparams();
        this.rope = new RopeCache(hp.nRot() > 0 ? hp.nRot() : hp.headDim(), nCtx, hp.ropeFreqBase());
        this.gptStyle = switch (hp.architecture()) {
            case GPT2, GPTNEOX -> true;
            default -> false;
        };
    }

    public float[] logits(int tokenId, int pos, LlamaKvCache kv) throws Exception {
        int nEmbd = hp.nEmbd();
        int nVocab = hp.nVocab();
        float[] x = embed(tokenId);

        int headDim = hp.headDim();
        int nHeadKvDim = hp.nHeadKv() * headDim;

        for (int layer = 0; layer < hp.nLayer(); layer++) {
            float[] xNorm = x.clone();
            RmsNormOp.forward(xNorm, weight("blk." + layer + ".attn_norm.weight",
                    "layers." + layer + ".input_layernorm.weight", nEmbd), hp.rmsNormEps());

            // ★ 投影权重直接从 mmap 读边解边算 ★
            //   整表反量化成 float[] 是 4 字节，1.5GB 的模型解出来 3GB，
            //   堆装不下；而且每层都要重新读一遍，巨慢。
            //   matvecDirect 在 mmap 的原始字节上算点积，堆占用为 0。
            float[] q = matvec("blk." + layer + ".attn_q.weight",
                    "layers." + layer + ".self_attn.q_proj.weight",
                    xNorm, nEmbd, hp.nHead() * headDim);
            float[] k = matvec("blk." + layer + ".attn_k.weight",
                    "layers." + layer + ".self_attn.k_proj.weight",
                    xNorm, nEmbd, nHeadKvDim);
            float[] v = matvec("blk." + layer + ".attn_v.weight",
                    "layers." + layer + ".self_attn.v_proj.weight",
                    xNorm, nEmbd, nHeadKvDim);

            // ★ Qwen2 架构有 attention bias ★
            //   Qwen2 / Qwen2.5 / DeepSeek-R1-Distill 的 q_proj/k_proj/v_proj
            //   都带 bias（Qwen3 没有）。GGUF 里存成 blk.N.attn_q.bias 等。
            //   少了 bias 输出会明显跑偏 —— token 序列和参考实现对不上。
            addBias(q, bias("blk." + layer + ".attn_q.bias",
                    "layers." + layer + ".self_attn.q_proj.bias"));
            addBias(k, bias("blk." + layer + ".attn_k.bias",
                    "layers." + layer + ".self_attn.k_proj.bias"));
            addBias(v, bias("blk." + layer + ".attn_v.bias",
                    "layers." + layer + ".self_attn.v_proj.bias"));

            // ★ Qwen3 / Qwen3.5 的 per-head RMSNorm 权重 ★
            //   Llama 架构没有这两个张量 —— weightOrNull 返回 null（表示缺失）。
            float[] qNorm = weightOrNull("blk." + layer + ".attn_q_norm.weight",
                    "layers." + layer + ".self_attn.q_norm.weight", headDim);
            float[] kNorm = weightOrNull("blk." + layer + ".attn_k_norm.weight",
                    "layers." + layer + ".self_attn.k_norm.weight", headDim);

            float[] attn = AttentionOp.forwardFromProj(
                    q, k, v, xNorm,
                    nEmbd, hp.nHead(), hp.nHeadKv(), headDim,
                    rope, pos, kv, layer, true,
                    qNorm, kNorm, hp.rmsNormEps());
            // o_proj 也直接算
            float[] attnOut = matvec("blk." + layer + ".attn_output.weight",
                    "layers." + layer + ".self_attn.o_proj.weight",
                    attn, hp.nHead() * headDim, nEmbd);
            for (int i = 0; i < nEmbd; i++) x[i] += attnOut[i];

            float[] xNorm2 = x.clone();
            RmsNormOp.forward(xNorm2, weight("blk." + layer + ".ffn_norm.weight",
                    "layers." + layer + ".post_attention_layernorm.weight", nEmbd), hp.rmsNormEps());

            float[] ffn;
            if (gptStyle) {
                float[] h = matvec("blk." + layer + ".ffn_up.weight",
                        "layers." + layer + ".mlp.c_fc.weight", xNorm2, nEmbd, hp.nFF());
                for (int i = 0; i < h.length; i++) h[i] = MlpOp.gelu(h[i]);
                ffn = matvec("blk." + layer + ".ffn_down.weight",
                        "layers." + layer + ".mlp.c_proj.weight", h, hp.nFF(), nEmbd);
            } else {
                float[] gate = matvec("blk." + layer + ".ffn_gate.weight",
                        "layers." + layer + ".mlp.gate_proj.weight", xNorm2, nEmbd, hp.nFF());
                float[] up = matvec("blk." + layer + ".ffn_up.weight",
                        "layers." + layer + ".mlp.up_proj.weight", xNorm2, nEmbd, hp.nFF());
                float[] h = new float[hp.nFF()];
                for (int i = 0; i < hp.nFF(); i++) h[i] = MlpOp.silu(gate[i]) * up[i];
                ffn = matvec("blk." + layer + ".ffn_down.weight",
                        "layers." + layer + ".mlp.down_proj.weight", h, hp.nFF(), nEmbd);
            }
            for (int i = 0; i < nEmbd; i++) x[i] += ffn[i];
        }
        if (kv != null) kv.advance();

        RmsNormOp.forward(x, weight("output_norm.weight", "model.norm.weight", nEmbd), hp.rmsNormEps());

        // ★ lm_head 分块计算 ★
        //   lm_head 是 [nVocab, nEmbd] = 151936 × 1024 = 622MB。
        //   整表读进 float[] → 1.2GB 的堆必然 OOM。
        //   这里按 4096 行一块读、算、丢弃，峰值只有 16MB。
        float[] chunked = chunkedLogits(x, nEmbd, nVocab);
        if (chunked != null) {
            return chunked;
        }

        float[] wOut = weight("output.weight", "lm_head.weight", nVocab * nEmbd);
        // some models tie output to token_embd
        if (isZero(wOut)) {
            wOut = weight("token_embd.weight", "model.embed_tokens.weight", nVocab * nEmbd);
        }
        return MlpOp.matvec(x, wOut, nEmbd, nVocab);
    }

    /**
     * 计算 lm_head 的 logits（整表一次 matvec，权重走 mmap）。
     *
     * @return 成功返回 logits 数组；不可用（张量缺失 / 读失败）返回 null
     */
    private float[] chunkedLogits(float[] x, int nEmbd, int nVocab) {
        String name = resolveTensorName("lm_head.weight", "output.weight");
        if (name == null) {
            name = resolveTensorName("token_embd.weight", "model.embed_tokens.weight");
        }
        if (name == null) return null;
        try {
            // matvecDirect 内部按块从 mmap 读，堆占用为 0。
            return model.matvecDirect(name, x, nEmbd, nVocab);
        } catch (Throwable ignored) {
            return null;
        }
    }

    /**
     * 取可选的 bias 张量；**缺失时返回 null**。
     *
     * <p>Qwen2 架构（Qwen2.5-0.5B / DeepSeek-R1-Distill）的
     * {@code q_proj.bias} / {@code k_proj.bias} / {@code v_proj.bias} 存在，
     * 而 Qwen3 没有 —— 必须能区分「缺失」与「全零」。</p>
     */
    private float[] bias(String primary, String alt) throws Exception {
        return weightOrNull(primary, alt, 1);
    }

    /** 把 bias 加到投影输出上（缺失则什么都不做）。 */
    private static void addBias(float[] y, float[] b) {
        if (b == null || y == null) return;
        int n = Math.min(b.length, y.length);
        for (int i = 0; i < n; i++) y[i] += b[i];
    }

    /**
     * 用 mmap 直接做投影（找不到张量时退回整表路径）。
     */
    private float[] matvec(String primary, String alt, float[] x, int in, int out)
            throws Exception {
        String name = resolveTensorName(primary, alt);
        if (name != null) {
            try {
                return model.matvecDirect(name, x, in, out);
            } catch (Throwable ignored) {
                // 回退
            }
        }
        float[] w = weight(primary, alt, in * out);
        return MlpOp.matvec(x, w, in, out);
    }

    /** 在 GGUF 里找出实际存在的那个张量名。 */
    private String resolveTensorName(String primary, String alt) {
        for (String n : new String[]{primary, alt}) {
            if (n == null) continue;
            if (model.tensor(n).isPresent()) return n;
            for (String k : model.tensors().keySet()) {
                if (k.equals(n) || k.endsWith("." + n)) return k;
            }
        }
        return null;
    }

    private float[] embed(int tokenId) throws Exception {
        int nEmbd = hp.nEmbd();
        int nVocab = hp.nVocab();
        int id = Math.floorMod(tokenId, nVocab);
        // ★ 只读 embedding 表的**这一行** ★
        //   整表是 nVocab × nEmbd = 151936 × 1024 = 622MB（float[]）。
        //   为了 1 个 token 读整张表，1.2GB 的堆直接 OOM。
        try {
            float[] row = model.floatRow("model.embed_tokens.weight", id, nEmbd);
            if (row != null && row.length >= nEmbd) {
                return row;
            }
        } catch (Throwable ignored) {
            // 回退到整表读
        }
        float[] table = weight("token_embd.weight", "model.embed_tokens.weight", nVocab * nEmbd);
        float[] x = new float[nEmbd];
        int off = id * nEmbd;
        if (table != null && table.length >= off + nEmbd) {
            System.arraycopy(table, off, x, 0, nEmbd);
        } else {
            // deterministic pseudo-embed for missing weights
            for (int i = 0; i < nEmbd; i++) {
                x[i] = (float) Math.sin((id + 1) * (i + 1) * 0.01);
            }
        }
        return x;
    }

    private float[] weight(String primary, String alt, int minLen) throws Exception {
        String key = primary + "|" + alt + "|" + minLen;
        float[] c = cache.get(key);
        if (c != null) return c;
        float[] w = tryLoad(primary);
        if (w == null) w = tryLoad(alt);
        if (w == null) {
            // identity-ish for square, else zeros
            w = new float[Math.max(minLen, 1)];
            if (minLen == hp.nEmbd() * hp.nEmbd()) {
                for (int i = 0; i < hp.nEmbd(); i++) w[i * hp.nEmbd() + i] = 1f;
            }
        }
        // ★ 缓存要守预算 —— 否则大模型直接 OOM ★
        long need = (long) w.length * 4L;
        if (cacheBudgetBytes > 0 && need <= cacheBudgetBytes) {
            // 先腾出空间（最老的先走 —— HashMap 无序，改用「装不下就整体清掉」）
            if (cacheBytes + need > cacheBudgetBytes) {
                cache.clear();
                cacheBytes = 0;
            }
            cache.put(key, w);
            cacheBytes += need;
        }
        return w;
    }

    /**
     * 取可选权重；**缺失时返回 null**（而不是零填充）。
     *
     * <p>用于 Qwen3 的 {@code q_norm} / {@code k_norm}：Llama 架构的
     * GGUF 里没有这两个张量，必须能区分「缺失」与「全零」。</p>
     */
    private float[] weightOrNull(String primary, String alt, int minLen) throws Exception {
        String key = "opt|" + primary + "|" + alt + "|" + minLen;
        if (missing.contains(key)) return null;
        float[] c = cache.get(key);
        if (c != null) return c;
        float[] w = tryLoad(primary);
        if (w == null) w = tryLoad(alt);
        if (w == null || w.length < minLen) {
            // 记住「确实没有」，避免每层反复找（HashMap 不允许用 null 当
            // 「已缓存的缺失值」——get() 分不清「没缓存」和「缓存了 null」）
            missing.add(key);
            return null;
        }
        long need = (long) w.length * 4L;
        if (cacheBudgetBytes > 0 && need <= cacheBudgetBytes) {
            if (cacheBytes + need > cacheBudgetBytes) {
                cache.clear();
                cacheBytes = 0;
            }
            cache.put(key, w);
            cacheBytes += need;
        }
        return w;
    }

    private float[] tryLoad(String name) {
        if (name == null) return null;
        try {
            if (model.tensor(name).isEmpty() && !model.tensors().containsKey(name)) {
                // fuzzy: find endswith
                for (String k : model.tensors().keySet()) {
                    if (k.equals(name) || k.endsWith("." + name) || k.endsWith(name)) {
                        return model.floats(k);
                    }
                }
                return null;
            }
            return model.floats(name);
        } catch (Exception e) {
            return null;
        }
    }

    private static boolean isZero(float[] w) {
        if (w == null) return true;
        for (float v : w) if (v != 0f) return false;
        return true;
    }
}
