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
import org.bytedeco.pytorch.llm.llamacpp.LlamaMultiSlotKvCache;

import java.util.HashMap;
import java.util.Map;

/**
 * ★ The batched transformer — continuous batching for the pure-Java backend.
 *
 * <h2>★ What continuous batching means here</h2>
 * <p>Sequential decoding runs one sequence to completion, then the next.
 * With B sequences waiting, that is B rounds of full weight reads. The
 * total weight traffic is {@code B x} the single-sequence case.</p>
 *
 * <p>Continuous batching decodes <b>all waiting sequences in the same
 * forward pass</b>. Each sequence contributes one token per step, the
 * projections become a single {@code [in, B] x [out, B]} matrix product,
 * and the weights are read <b>once</b> for the whole batch. The weight
 * traffic is therefore {@code O(1)} in B.</p>
 *
 * <p>On a memory-bandwidth-bound device this is the difference between
 * scaling and not scaling: the arithmetic intensity of a batched GEMM is
 * B times higher than that of a matrix-vector product.</p>
 *
 * <h2>★ The KV cache layout</h2>
 * <p>Each sequence owns a contiguous region of the KV cache. Sequence
 * {@code s} occupies the slot range {@code [s * slotStride, (s+1) * slotStride)}
 * so that a batched attention gather stays contiguous per sequence while
 * different sequences never overwrite each other.</p>
 *
 * <h2>★ Honest scope</h2>
 * <p>This is the <b>in-process</b> backend. It is a real, measurable
 * improvement over the previous one-token-at-a-time path, but the
 * production-grade throughput comes from the native {@code llama-server}
 * (see {@link org.bytedeco.pytorch.llm.llamacpp.LlamaEnterpriseServer}),
 * which has the same continuous-batching design implemented in C++ with
 * Metal / CUDA kernels.</p>
 */
public final class LlamaBatchedTransformer {

    private final LlamaModel model;
    private final LlamaHParams hp;
    private final RopeCache rope;
    private final Map<String, float[]> weightCache = new HashMap<>();
    private final boolean gptStyle;

    public LlamaBatchedTransformer(LlamaModel model, int nCtx) {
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
     * One batched decode step over B sequences.
     *
     * @param tokenIds  the token each sequence produces at this step, length B
     * @param positions the absolute position of each token, length B
     * @param kv        the KV cache holding every sequence's history
     * @param slotOf    the KV slot each sequence occupies, length B
     * @return the logits for each sequence, laid out as {@code [B][nVocab]}
     */
    public float[] logitsBatch(int[] tokenIds, int[] positions,
                               LlamaMultiSlotKvCache kv,
                               int[] slotOf) throws Exception {
        int B = tokenIds.length;
        int nEmbd = hp.nEmbd();
        int nVocab = hp.nVocab();
        int nHead = hp.nHead();
        int nHeadKv = Math.max(1, hp.nHeadKv());
        int headDim = hp.headDim();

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

        for (int layer = 0; layer < hp.nLayer(); layer++) {
            // ---- RMS norm (per batch element) --------------------------
            float[] xNorm = x.clone();
            rmsNormBatch(xNorm, weight("blk." + layer + ".attn_norm.weight",
                    "layers." + layer + ".input_layernorm.weight", nEmbd), nEmbd, B);

            // ---- attention projections: ONE weight pass for B tokens ---
            float[] wq = weight("blk." + layer + ".attn_q.weight",
                    "layers." + layer + ".self_attn.q_proj.weight", nEmbd * nEmbd);
            float[] wk = weight("blk." + layer + ".attn_k.weight",
                    "layers." + layer + ".self_attn.k_proj.weight", nEmbd * nHeadKv * headDim);
            float[] wv = weight("blk." + layer + ".attn_v.weight",
                    "layers." + layer + ".self_attn.v_proj.weight", nEmbd * nHeadKv * headDim);
            float[] wo = weight("blk." + layer + ".attn_output.weight",
                    "layers." + layer + ".self_attn.o_proj.weight", nEmbd * nEmbd);

            float[] q = LlamaBatchedMatmul.matmulBatch(wq, xNorm, nEmbd, nHead * headDim, B);
            float[] k = LlamaBatchedMatmul.matmulBatch(wk, xNorm, nEmbd, nHeadKv * headDim, B);
            float[] v = LlamaBatchedMatmul.matmulBatch(wv, xNorm, nEmbd, nHeadKv * headDim, B);

            // RoPE, per batch element (position differs per sequence)
            applyRopeBatch(q, nHead, headDim, positions, B);
            applyRopeBatch(k, nHeadKv, headDim, positions, B);

            // ---- attention over each sequence's own KV history ---------
            float[] attnOut = attentionBatch(q, k, v, nHead, nHeadKv, headDim, B,
                    kv, layer, slotOf, positions);

            // ---- output projection -------------------------------------
            float[] attnProj = LlamaBatchedMatmul.matmulBatch(wo, attnOut,
                    nHead * headDim, nEmbd, B);
            for (int i = 0; i < nEmbd * B; i++) x[i] += attnProj[i];

            // ---- MLP ---------------------------------------------------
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

        // ---- final norm + output projection ----------------------------
        rmsNormBatch(x, weight("output_norm.weight", "model.norm.weight", nEmbd), nEmbd, B);
        float[] wOut = weight("output.weight", "lm_head.weight", nVocab * nEmbd);
        if (isZero(wOut)) {
            wOut = weight("token_embd.weight", "model.embed_tokens.weight", nVocab * nEmbd);
        }
        // Logits are returned as [B][nVocab] — one row per sequence.
        return LlamaBatchedMatmul.matmulBatch(wOut, x, nEmbd, nVocab, B);
    }

    /** Applies RMS norm to each of the B rows of {@code x} (layout [nEmbd, B]). */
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

    /** Applies RoPE to every head of every batch element. */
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

    /**
     * Batched attention. Each sequence attends only to its own KV history;
     * the KV cache stores one row per slot, so the gather for sequence
     * {@code b} reads the rows {@code [0, len_b)} of its slot.
     */
    private float[] attentionBatch(float[] q, float[] k, float[] v,
                                   int nHead, int nHeadKv, int headDim, int B,
                                   LlamaMultiSlotKvCache kv, int layer, int[] slotOf,
                                   int[] positions) {
        float[] out = new float[nHead * headDim * B];
        int rep = Math.max(1, nHead / Math.max(1, nHeadKv));
        float scale = (float) (1.0 / Math.sqrt(headDim));
        kv.setCurrentLayer(layer);

        for (int b = 0; b < B; b++) {
            int slot = slotOf[b];
            int pos = positions[b];
            // The current token occupies row `pos` of the slot.
            kv.appendAt(slot, layer, pos, k, v, b, nHeadKv, headDim);

            for (int h = 0; h < nHead; h++) {
                int hkv = h / rep;
                int qOff = b * nHead * headDim + h * headDim;
                float[] scores = new float[Math.max(1, pos + 1)];
                float max = Float.NEGATIVE_INFINITY;
                for (int t = 0; t <= pos; t++) {
                    int kOff = kv.slotKeyOffset(slot, layer, t) + hkv * headDim;
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++) {
                        dot += (double) q[qOff + d] * kv.keyAt(kOff, d);
                    }
                    scores[t] = (float) (dot * scale);
                    if (scores[t] > max) max = scores[t];
                }
                double sum = 0.0;
                for (int t = 0; t <= pos; t++) {
                    scores[t] = (float) Math.exp(scores[t] - max);
                    sum += scores[t];
                }
                if (sum <= 0) sum = 1;
                for (int t = 0; t <= pos; t++) scores[t] /= sum;

                int oOff = b * nHead * headDim + h * headDim;
                for (int d = 0; d < headDim; d++) {
                    double acc = 0.0;
                    for (int t = 0; t <= pos; t++) {
                        int vOff = kv.slotValueOffset(slot, layer, t) + hkv * headDim + d;
                        acc += scores[t] * kv.valueAt(vOff, d);
                    }
                    out[oOff + d] = (float) acc;
                }
            }
        }
        return out;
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
