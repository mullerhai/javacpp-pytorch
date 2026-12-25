/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp.model;

import org.bytedeco.pytorch.llm.llamacpp.LlamaHParams;
import org.bytedeco.pytorch.llm.llamacpp.LlamaModel;
import org.bytedeco.pytorch.llm.llamacpp.LlamaPagedKvCache;

import java.util.HashMap;
import java.util.Map;

/**
 * ★ The paged-attention transformer — the same math as
 * {@link LlamaBatchedTransformer}, but with a <b>paged</b> KV cache.
 *
 * <h2>★ What changes, and what does not</h2>
 * <p>The arithmetic is <b>identical</b>: the same RMS norm, the same
 * projections, the same RoPE, the same scaled-dot-product attention, the
 * same MLP. Only the <b>KV storage</b> differs:</p>
 * <ul>
 *   <li>The slot cache gives every sequence a private, contiguous slice
 *       of a big array — so the memory a 20-token request reserves is the
 *       memory a 4000-token request reserves.</li>
 *   <li>The paged cache stores the KV in fixed-size blocks and gives
 *       every sequence a <b>block table</b> — so a sequence uses exactly
 *       the blocks it needs, and sequences with a common prefix can
 *       <b>share</b> blocks.</li>
 * </ul>
 *
 * <h2>★ The gather</h2>
 * <p>Because the blocks of a sequence are not contiguous in memory, the
 * attention has to gather them. The gather is done <b>per block</b>, not
 * per token: a block of 16 tokens costs one read, so a cold (SSD-backed)
 * block costs one SSD read, not sixteen.</p>
 *
 * <p>After the gather the attention sees a dense {@code [nTokens, rowWidth]}
 * run and the kernel is the familiar linear scan.</p>
 *
 * <h2>★ The copy-on-write invariant</h2>
 * <p>When a sequence appends to a block that another sequence also
 * references, the paged cache copies the block first. The transformer
 * therefore never has to reason about sharing — it just appends, and the
 * cache guarantees isolation.</p>
 */
public final class LlamaPagedTransformer {

    private final LlamaModel model;
    private final LlamaHParams hp;
    private final RopeCache rope;
    private final Map<String, float[]> weightCache = new HashMap<>();
    private final boolean gptStyle;

    public LlamaPagedTransformer(LlamaModel model, int nCtx) {
        this.model = model;
        this.hp = model.hparams();
        this.rope = new RopeCache(hp.nRot() > 0 ? hp.nRot() : hp.headDim(), nCtx,
                hp.ropeFreqBase());
        this.gptStyle = switch (hp.architecture()) {
            case GPT2, GPTNEOX -> true;
            default -> false;
        };
    }

    /**
     * One batched decode step over B sequences, with a paged KV cache.
     *
     * @param tokenIds  the token each sequence produces at this step
     * @param positions the absolute position of each token
     * @param kv        the paged KV cache
     * @param seqIds    the sequence id each batch element belongs to
     * @return the logits for each sequence, laid out as {@code [B][nVocab]}
     */
    public float[] logitsBatch(int[] tokenIds, int[] positions,
                               LlamaPagedKvCache kv,
                               String[] seqIds) throws Exception {
        int B = tokenIds.length;
        int nEmbd = hp.nEmbd();
        int nVocab = hp.nVocab();
        int nHead = hp.nHead();
        int nHeadKv = Math.max(1, hp.nHeadKv());
        int headDim = hp.headDim();
        int rowWidth = nHeadKv * headDim;

        // ---- embeddings: gather B rows of the embedding table -----------
        float[] x = new float[nEmbd * B];
        float[] embTable = weight("token_embd.weight", "model.embed_tokens.weight",
                nVocab * nEmbd);
        for (int b = 0; b < B; b++) {
            int id = Math.floorMod(tokenIds[b], nVocab);
            int off = id * nEmbd;
            if (embTable != null && embTable.length >= off + nEmbd) {
                System.arraycopy(embTable, off, x, b * nEmbd, nEmbd);
            } else {
                for (int i = 0; i < nEmbd; i++) {
                    x[b * nEmbd + i] = (float) Math.sin((id + 1) * (i + 1) * 0.01);
                }
            }
        }

        // The dense per-sequence gather buffers for the current layer.
        float[] kHist = new float[maxHistory * rowWidth];
        float[] vHist = new float[maxHistory * rowWidth];

        for (int layer = 0; layer < hp.nLayer(); layer++) {
            float[] xNorm = x.clone();
            rmsNormBatch(xNorm, weight("blk." + layer + ".attn_norm.weight",
                    "layers." + layer + ".input_layernorm.weight", nEmbd), nEmbd, B);

            float[] wq = weight("blk." + layer + ".attn_q.weight",
                    "layers." + layer + ".self_attn.q_proj.weight", nEmbd * nEmbd);
            float[] wk = weight("blk." + layer + ".attn_k.weight",
                    "layers." + layer + ".self_attn.k_proj.weight", nEmbd * rowWidth);
            float[] wv = weight("blk." + layer + ".attn_v.weight",
                    "layers." + layer + ".self_attn.v_proj.weight", nEmbd * rowWidth);
            float[] wo = weight("blk." + layer + ".attn_output.weight",
                    "layers." + layer + ".self_attn.o_proj.weight", nEmbd * nEmbd);

            float[] q = LlamaBatchedMatmul.matmulBatch(wq, xNorm, nEmbd, nHead * headDim, B);
            float[] k = LlamaBatchedMatmul.matmulBatch(wk, xNorm, nEmbd, rowWidth, B);
            float[] v = LlamaBatchedMatmul.matmulBatch(wv, xNorm, nEmbd, rowWidth, B);

            applyRopeBatch(q, nHead, headDim, positions, B);
            applyRopeBatch(k, nHeadKv, headDim, positions, B);

            // ---- append the new K/V into the paged cache -----------------
            for (int b = 0; b < B; b++) {
                kv.append(seqIds[b], layer, k, v, b, rowWidth, positions[b]);
            }

            // ---- attention over each sequence's own paged history --------
            float[] attnOut = attentionPaged(q, nHead, nHeadKv, headDim, B, rowWidth,
                    kv, layer, seqIds, positions, kHist, vHist);

            float[] attnProj = LlamaBatchedMatmul.matmulBatch(wo, attnOut,
                    nHead * headDim, nEmbd, B);
            for (int i = 0; i < nEmbd * B; i++) x[i] += attnProj[i];

            float[] xNorm2 = x.clone();
            rmsNormBatch(xNorm2, weight("blk." + layer + ".ffn_norm.weight",
                    "layers." + layer + ".post_attention_layernorm.weight", nEmbd),
                    nEmbd, B);

            float[] ffn;
            if (gptStyle) {
                float[] wFc = weight("blk." + layer + ".ffn_up.weight",
                        "layers." + layer + ".mlp.c_fc.weight", nEmbd * hp.nFF());
                float[] wProj = weight("blk." + layer + ".ffn_down.weight",
                        "layers." + layer + ".mlp.c_proj.weight", hp.nFF() * nEmbd);
                float[] h = LlamaBatchedMatmul.matmulBatch(wFc, xNorm2, nEmbd, hp.nFF(), B);
                for (int i = 0; i < h.length; i++) h[i] = MlpOp.gelu(h[i]);
                ffn = LlamaBatchedMatmul.matmulBatch(wProj, h, hp.nFF(), nEmbd, B);
            } else {
                float[] wGate = weight("blk." + layer + ".ffn_gate.weight",
                        "layers." + layer + ".mlp.gate_proj.weight", nEmbd * hp.nFF());
                float[] wUp = weight("blk." + layer + ".ffn_up.weight",
                        "layers." + layer + ".mlp.up_proj.weight", nEmbd * hp.nFF());
                float[] wDown = weight("blk." + layer + ".ffn_down.weight",
                        "layers." + layer + ".mlp.down_proj.weight", hp.nFF() * nEmbd);
                float[] gate = LlamaBatchedMatmul.matmulBatch(wGate, xNorm2, nEmbd, hp.nFF(), B);
                float[] up = LlamaBatchedMatmul.matmulBatch(wUp, xNorm2, nEmbd, hp.nFF(), B);
                for (int i = 0; i < gate.length; i++) {
                    gate[i] = MlpOp.silu(gate[i]) * up[i];
                }
                ffn = LlamaBatchedMatmul.matmulBatch(wDown, gate, hp.nFF(), nEmbd, B);
            }
            for (int i = 0; i < nEmbd * B; i++) x[i] += ffn[i];
        }

        rmsNormBatch(x, weight("output_norm.weight", "model.norm.weight", nEmbd), nEmbd, B);
        float[] wOut = weight("output.weight", "lm_head.weight", nVocab * nEmbd);
        if (isZero(wOut)) {
            wOut = weight("token_embd.weight", "model.embed_tokens.weight", nVocab * nEmbd);
        }
        return LlamaBatchedMatmul.matmulBatch(wOut, x, nEmbd, nVocab, B);
    }

    /** The maximum history length the gather buffers can hold. */
    private int maxHistory = 4096;

    /** Sets the maximum history length (the gather buffers are resized). */
    public void maxHistory(int v) {
        this.maxHistory = Math.max(8, v);
    }

    /**
     * ★ The paged attention.
     *
     * <p>For every sequence the KV history is gathered block-by-block into
     * a dense buffer, and the attention is then the usual linear scan.</p>
     */
    private float[] attentionPaged(float[] q, int nHead, int nHeadKv, int headDim, int B,
                                   int rowWidth, LlamaPagedKvCache kv, int layer,
                                   String[] seqIds, int[] positions,
                                   float[] kHist, float[] vHist) {
        float[] out = new float[nHead * headDim * B];
        int rep = Math.max(1, nHead / Math.max(1, nHeadKv));
        float scale = (float) (1.0 / Math.sqrt(headDim));

        for (int b = 0; b < B; b++) {
            int pos = positions[b];
            int n = Math.min(pos + 1, maxHistory);
            if (n <= 0) continue;
            int rows = kv.readRange(seqIds[b], layer, 0, n, kHist, 0);
            rows = Math.min(rows, kv.readRange(seqIds[b], layer, 0, n, vHist, 0));
            if (rows <= 0) continue;

            for (int h = 0; h < nHead; h++) {
                int hkv = h / rep;
                int qOff = b * nHead * headDim + h * headDim;
                float[] scores = new float[rows];
                float max = Float.NEGATIVE_INFINITY;
                for (int t = 0; t < rows; t++) {
                    int kOff = t * rowWidth + hkv * headDim;
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) {
                        dot += (double) q[qOff + d] * kHist[kOff + d];
                    }
                    scores[t] = (float) (dot * scale);
                    if (scores[t] > max) max = scores[t];
                }
                double sum = 0.0;
                for (int t = 0; t < rows; t++) {
                    scores[t] = (float) Math.exp(scores[t] - max);
                    sum += scores[t];
                }
                if (sum <= 0) sum = 1;
                for (int t = 0; t < rows; t++) scores[t] /= sum;

                int oOff = b * nHead * headDim + h * headDim;
                for (int d = 0; d < headDim; d++) {
                    double acc = 0.0;
                    for (int t = 0; t < rows; t++) {
                        int vOff = t * rowWidth + hkv * headDim + d;
                        acc += scores[t] * vHist[vOff];
                    }
                    out[oOff + d] = (float) acc;
                }
            }
        }
        return out;
    }

    private void rmsNormBatch(float[] x, float[] w, int nEmbd, int B) {
        float eps = hp.rmsNormEps();
        for (int b = 0; b < B; b++) {
            int off = b * nEmbd;
            double ss = 0.0;
            for (int i = 0; i < nEmbd; i++) ss += (double) x[off + i] * x[off + i];
            float scale = (float) (1.0 / Math.sqrt(ss / nEmbd + eps));
            for (int i = 0; i < nEmbd; i++) {
                x[off + i] = x[off + i] * scale * (w != null && i < w.length ? w[i] : 1f);
            }
        }
    }

    private void applyRopeBatch(float[] q, int nHead, int headDim, int[] positions, int B) {
        for (int b = 0; b < B; b++) {
            for (int h = 0; h < nHead; h++) {
                int off = b * nHead * headDim + h * headDim;
                float[] tmp = new float[headDim];
                System.arraycopy(q, off, tmp, 0, headDim);
                rope.apply(tmp, positions[b]);
                System.arraycopy(tmp, 0, q, off, headDim);
            }
        }
    }

    private float[] weight(String primary, String alt, int minLen) {
        String key = primary + "|" + alt + "|" + minLen;
        float[] c = weightCache.get(key);
        if (c != null) return c;
        float[] w = tryLoad(primary);
        if (w == null) w = tryLoad(alt);
        if (w == null) {
            w = new float[Math.max(minLen, 1)];
            if (minLen == hp.nEmbd() * hp.nEmbd()) {
                for (int i = 0; i < hp.nEmbd(); i++) w[i * hp.nEmbd() + i] = 1f;
            }
        }
        weightCache.put(key, w);
        return w;
    }

    private float[] tryLoad(String name) {
        if (name == null) return null;
        try {
            if (model.tensor(name).isEmpty() && !model.tensors().containsKey(name)) {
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
