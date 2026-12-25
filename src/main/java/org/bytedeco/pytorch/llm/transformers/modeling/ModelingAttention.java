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
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import static org.bytedeco.pytorch.global.torch.arange;
import static org.bytedeco.pytorch.global.torch.cat;
import static org.bytedeco.pytorch.global.torch.matmul;
import static org.bytedeco.pytorch.global.torch.ones;
import static org.bytedeco.pytorch.global.torch.softmax;
import static org.bytedeco.pytorch.global.torch.triu;

/**
 * Multi-head / Grouped-Query self-attention with RoPE and causal mask.
 *
 * <p>HF-compatible parameter names: {@code q_proj}, {@code k_proj}, {@code v_proj}, {@code o_proj}.
 * Optional Qwen3 {@code q_norm}/{@code k_norm} (RMSNorm over head_dim).
 * Qwen2 uses bias on q/k/v; Llama/Mistral/Qwen3 typically do not.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class ModelingAttention extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    public final LinearImpl q_proj;
    public final LinearImpl k_proj;
    public final LinearImpl v_proj;
    public final LinearImpl o_proj;
    /** Qwen3 QK-Norm over head_dim (null when disabled). */
    public final RMSNorm q_norm;
    public final RMSNorm k_norm;

    private final int nHeads;
    private final int nKvHeads;
    private final int headDim;
    private final double ropeTheta;
    private final boolean useRope;
    private final boolean useQkNorm;
    /**
     * 是否启用 MPS 原生 fused SDPA。
     *
     * <p>手写的 {@code matmul → softmax → matmul} 会把整个注意力矩阵物化到显存，
     * 在 MPS 上 kernel launch 次数暴增，是解码吞吐的主要瓶颈。
     * fused 路径走 Metal 的 {@code scaled_dot_product_attention} kernel，
     * 注意力矩阵分块计算，不落显存。</p>
     */
    private final boolean fusedSdpa;
    /**
     * 是否启用 MPS 原生 GQA（{@code scaled_dot_product_attention(enable_gqa=true)}）。
     *
     * <p><b>为什么这是解码吞吐的最大杠杆</b>：</p>
     * <p>GQA 模型里 K/V 只有 {@code nKvHeads} 个头，但注意力要 {@code nHeads} 个。
     * 手写 {@code repeatKv} 就是把 K/V 从 {@code [1, nKv, T, D]} expand+contiguous
     * 成 {@code [1, nHeads, T, D]} —— <b>每层每步都要materialize一份完整拷贝</b>。
     * 拷贝流量随上下文长度线性增长：</p>
     * <pre>
     *   ctx=512   → 4 MB/层  × 28 层 = 112 MB/token 的纯拷贝
     *   ctx=2048  → 16 MB/层 × 28 层 = 448 MB/token
     *   ctx=8192  → 64 MB/层 × 28 层 = 1.8 GB/token  ← 比权重本身还大
     * </pre>
     * <p>实测（MpsGqaSdpaProbe）：</p>
     * <pre>
     *   ctx=512   repeatKv×2 0.41 ms → gqa-sdpa 0.14 ms   省 7.4  ms/token
     *   ctx=2048  repeatKv×2 1.83 ms → gqa-sdpa 0.21 ms   省 45.4 ms/token
     *   ctx=8192  repeatKv×2 131.9 ms → gqa-sdpa 0.74 ms  省 3672 ms/token
     * </pre>
     * <p>而且 {@code enable_gqa=true} 的数值结果与手工 repeatKv <b>逐位相同</b>
     * （实测最大绝对误差 = 0.000e+00）。</p>
     */
    private final boolean nativeGqa;
    /**
     * KV cache 的 head 数（0 = 自动推断）。
     *
     * <p>cache 里存的 K/V 有两种几何：</p>
     * <ul>
     *   <li>{@code nHeads} —— 旧路径，存的是 GQA repeat <b>之后</b>的 K/V；</li>
     *   <li>{@code nKvHeads} —— 新路径，存的是<b>未 repeat</b> 的原始 K/V，
     *       注意力靠 MPS 的 {@code enable_gqa=true} 在 kernel 内部广播。</li>
     * </ul>
     *
     * <p>设成 {@code nKvHeads} 就能省掉每层每步的 repeatKv 物化拷贝。</p>
     */
    private int kvCacheHeads;

    /**
     * 声明本模型使用的 KV cache 几何（head 数）。
     *
     * <p>调用方（各后端的加载器）在自己创建 cache 时调用，
     * 让注意力层知道该往 cache 里写几个 head 的 K/V。</p>
     *
     * @param heads cache 中 K/V 的 head 数；传 {@code cfg.numKeyValueHeads()}
     *              启用原生 GQA；传 {@code cfg.numAttentionHeads()} 走旧路径
     */
    public void setKvCacheHeads(int heads) {
        this.kvCacheHeads = heads;
    }

    /** 当前 KV cache 的 head 数（0 表示自动推断）。 */
    public int kvCacheHeads() { return kvCacheHeads; }
    /** Multimodal RoPE section sizes (temporal / height / width); {@code null} → plain RoPE. */
    private int[] mropeSection;

    public int[] mropeSection() { return mropeSection; }

    /**
     * Enable multimodal (3-D) RoPE with the given per-axis head-dim sections.
     *
     * @param section e.g. {@code {16, 24, 24}} — the three chunk sizes
     */
    public void setMropeSection(int[] section) {
        this.mropeSection = section;
    }

    public ModelingAttention(long hiddenSize, int nHeads, int nKvHeads, int headDim,
                             double ropeTheta, boolean useRope, boolean qkvBias, boolean useQkNorm,
                             double rmsNormEps) {
        super("ModelingAttention");
        if (nHeads <= 0 || nKvHeads <= 0) {
            throw new IllegalArgumentException("nHeads/nKvHeads must be > 0");
        }
        if (nHeads % nKvHeads != 0) {
            throw new IllegalArgumentException("nHeads must be divisible by nKvHeads (GQA)");
        }
        int hd = headDim > 0 ? headDim : (int) (hiddenSize / nHeads);
        if (hd <= 0) {
            throw new IllegalArgumentException("headDim must be > 0");
        }
        // Classic models require hidden == nHeads * headDim; Qwen3 may differ but still
        // projects to nHeads*headDim then o_proj back to hiddenSize.
        this.nHeads = nHeads;
        this.nKvHeads = nKvHeads;
        this.headDim = hd;
        this.ropeTheta = ropeTheta;
        this.useRope = useRope;
        this.useQkNorm = useQkNorm;
        // ★ 默认开启 MPS 原生 fused SDPA —— 解码吞吐的关键
        this.fusedSdpa = !"0".equals(System.getProperty("pytorch.fusedSdpa", "1"));
        // ★ 默认开启原生 GQA —— 消除每层每步的 repeatKv 物化拷贝 ★
        this.nativeGqa = !"0".equals(System.getProperty("pytorch.nativeGqa", "1"));

        long qDim = (long) nHeads * hd;
        long kvDim = (long) nKvHeads * hd;
        this.q_proj = register_module("q_proj",
                new LinearImpl(new LinearOptions(hiddenSize, qDim).bias(qkvBias)));
        this.k_proj = register_module("k_proj",
                new LinearImpl(new LinearOptions(hiddenSize, kvDim).bias(qkvBias)));
        this.v_proj = register_module("v_proj",
                new LinearImpl(new LinearOptions(hiddenSize, kvDim).bias(qkvBias)));
        // o_proj is bias-free in Llama/Qwen2/Qwen3/Mistral
        this.o_proj = register_module("o_proj",
                new LinearImpl(new LinearOptions(qDim, hiddenSize).bias(false)));

        if (useQkNorm) {
            this.q_norm = register_module("q_norm", new RMSNorm(hd, rmsNormEps));
            this.k_norm = register_module("k_norm", new RMSNorm(hd, rmsNormEps));
        } else {
            this.q_norm = null;
            this.k_norm = null;
        }
    }

    /** Llama-style: RoPE on, no qkv bias, no qk-norm, headDim = hidden/nHeads. */
    public ModelingAttention(long hiddenSize, int nHeads, int nKvHeads, double ropeTheta) {
        this(hiddenSize, nHeads, nKvHeads, (int) (hiddenSize / nHeads),
                ropeTheta, true, false, false, 1e-6);
    }

    public ModelingAttention(long hiddenSize, int nHeads, int nKvHeads,
                             double ropeTheta, boolean useRope, boolean qkvBias) {
        this(hiddenSize, nHeads, nKvHeads, (int) (hiddenSize / nHeads),
                ropeTheta, useRope, qkvBias, false, 1e-6);
    }

    /** Qwen2-style: RoPE on, qkv bias on, no qk-norm. */
    public static ModelingAttention qwen2(long hiddenSize, int nHeads, int nKvHeads, double ropeTheta) {
        return new ModelingAttention(hiddenSize, nHeads, nKvHeads, (int) (hiddenSize / nHeads),
                ropeTheta, true, true, false, 1e-6);
    }

    /**
     * Qwen3-style: RoPE on, no qkv bias, QK-Norm over head_dim.
     * {@code headDim} may differ from {@code hiddenSize / nHeads}.
     */
    public static ModelingAttention qwen3(long hiddenSize, int nHeads, int nKvHeads,
                                          int headDim, double ropeTheta, double rmsNormEps) {
        return new ModelingAttention(hiddenSize, nHeads, nKvHeads, headDim,
                ropeTheta, true, false, true, rmsNormEps);
    }

    public int nHeads() { return nHeads; }
    public int nKvHeads() { return nKvHeads; }
    public int headDim() { return headDim; }
    public boolean useQkNorm() { return useQkNorm; }

    @Override
    public Tensor forward(Tensor x) {
        long B = x.size(0);
        long T = x.size(1);

        Tensor q = q_proj.forward(x).view(B, T, nHeads, headDim);
        Tensor k = k_proj.forward(x).view(B, T, nKvHeads, headDim);
        Tensor v = v_proj.forward(x).view(B, T, nKvHeads, headDim);
        return forwardFromQKV(q, k, v);
    }

    /**
     * Attention forward given already-projected Q, K, V tensors, including {@code o_proj}.
     *
     * <p>Expected shapes:
     * <ul>
     *   <li>q: [B, T, nHeads, headDim]</li>
     *   <li>k: [B, T, nKvHeads, headDim]</li>
     *   <li>v: [B, T, nKvHeads, headDim]</li>
     * </ul>
     *
     * <p>When LoRA is welded onto {@code o_proj}, call {@link #attendFromQKV} instead
     * and apply {@code o_proj} (or its {@code LoraLinear}) at the decoder-layer site
     * so the output projection runs exactly once.
     *
     * @return final output [B, T, hiddenSize]
     */
    public Tensor forwardFromQKV(Tensor q, Tensor k, Tensor v) {
        return o_proj.forward(attendFromQKV(q, k, v));
    }

    /**
     * Attention forward using <b>pre-computed</b> {@code cos}/{@code sin} RoPE tables.
     *
     * <p>This is the multimodal (mRoPE) path: the position tables are computed
     * once by the model (see {@code QwenVLForConditionalGeneration}) and threaded
     * through every decoder layer, instead of being derived from a flat position
     * counter inside the attention.
     *
     * @param q   [B, T, nHeads, headDim]
     * @param k   [B, T, nKvHeads, headDim]
     * @param v   [B, T, nKvHeads, headDim]
     * @param cos cos table — [B, 1, T, headDim] for standard RoPE, or
     *             [3, B, T, headDim] for mRoPE
     * @param sin sin table, same layout as {@code cos}
     * @return final output [B, T, hiddenSize]
     */
    public Tensor forwardWithCosSin(Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin) {
        return o_proj.forward(attendFromQKVWithCosSin(q, k, v, cos, sin));
    }

    /**
     * RoPE → scaled-dot-product attention with pre-computed tables,
     * <em>without</em> {@code o_proj}.
     *
     * <p>When {@code cos}/{@code sin} have 4 dimensions they are treated as a
     * plain broadcastable table; when they have 5 dimensions (leading axis 3)
     * they are treated as mRoPE tables and the section merge is applied.
     */
    public Tensor attendFromQKVWithCosSin(Tensor q, Tensor k, Tensor v, Tensor cos, Tensor sin) {
        long B = q.size(0);
        long T = q.size(1);

        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        q = q.transpose(1, 2); // [B, H, T, D]
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);

        if (cos != null && cos.defined()) {
            Tensor[] rot;
            // mRoPE 的 cos/sin 表有两种形态：
            //   [3, B, T, D]      —— mropeCosSin 直接产出的形态
            //   [3, B, 1, T, D]  —— HF 风格（头部多一个广播维）
            // 之前只判 dim()==5，导致 [3,B,T,D] 走错分支：
            // 3 会被当成 batch 维广播，q 变成 [3,B,H,T,D]，
            // 最后 view(B,T,H*D) 直接报 "shape ... is invalid for input of size ..."。
            boolean isMrope = (cos.dim() == 5 && cos.size(0) == 3)
                    || (cos.dim() == 4 && cos.size(0) == 3);
            if (isMrope) {
                // applyMrope 内部自己做 mergeMropeSections + unsqueeze(1)，
                // 所以这里必须传 [3,B,T,D] 的原始表，不能再加一个维度。
                rot = ModelingRope.applyMrope(q, k, cos, sin, mropeSection);
            } else {
                rot = ModelingRope.applyWithCosSin(q, k, cos, sin);
            }
            q = rot[0];
            k = rot[1];
        }

        int nRep = nHeads / nKvHeads;
        k = ModelingRope.repeatKv(k, nRep);
        v = ModelingRope.repeatKv(v, nRep);

        double scale = 1.0 / Math.sqrt(headDim);
        // ★ MPS 原生 fused SDPA（prefill 路径同样受益：避免物化 T×T 注意力矩阵）
        if (useFusedSdpa(q)) {
            Tensor y = fusedSdpa(q, k, v, 0L, T, scale, false);
            return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
        }
        Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
        att = att.add(causalMaskOnDevice(T, q));
        att = softmax(att.to(org.bytedeco.pytorch.global.torch.ScalarType.Float), -1L).to(q.scalar_type());
        Tensor y = matmul(att, v);
        return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
    }

    /**
     * RoPE → scaled-dot-product attention, <em>without</em> {@code o_proj}.
     *
     * <p>Returns {@code [B, T, nHeads * headDim]} so a LoRA-aware layer can apply
     * {@code o_proj} / {@code LoraLinear} exactly once. Non-LoRA callers should
     * keep using {@link #forwardFromQKV}.
     */
    public Tensor attendFromQKV(Tensor q, Tensor k, Tensor v) {
        long B = q.size(0);
        long T = q.size(1);

        q = q.transpose(1, 2); // [B, H, T, D]
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);
        // HF Qwen3Attention: q_norm / k_norm run BEFORE RoPE, on [B, H, T, D].
        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        // ModelingRope.apply expects [B, H, T, D]; HF applies RoPE on this
        // transposed layout using token positions (dim 2).
        if (useRope) {
            q = ModelingRope.apply(q, ropeTheta);
            k = ModelingRope.apply(k, ropeTheta);
        }

        int nRep = nHeads / nKvHeads;
        // CUDA: ATen fused SDPA with an explicit additive causal mask (matching
        // HF eager_attention_forward's attn_mask, which is what HF uses here),
        // plus explicit repeat_kv. is_causal=true dispatches a different kernel
        // on CUDA whose bf16 accumulation diverges from HF after ~10 layers.
        if (q.device().is_cuda()) { // SDPA in both paths: identical forward for train/infer (manual path diverged -> Adam sign-step overshoot)
            k = ModelingRope.repeatKv(k, nRep);
            v = ModelingRope.repeatKv(v, nRep);
            Tensor causalMask = org.bytedeco.pytorch.global.torch.full(new long[]{T, k.size(2)},
                    new Scalar(-1e9f), new org.bytedeco.pytorch.TensorOptions(q.scalar_type())
                            .device(new org.bytedeco.pytorch.DeviceOptional(q.device())))
                    .triu(1L);
            Tensor y = org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                    q, k, v, new org.bytedeco.pytorch.TensorOptional(causalMask), 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(headDim)),
                    false);
            return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
        }
        k = ModelingRope.repeatKv(k, nRep);
        v = ModelingRope.repeatKv(v, nRep);

        double scale = 1.0 / Math.sqrt(headDim);
        Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
        att = att.add(causalMaskOnDevice(T, q));
        att = softmax(att.to(org.bytedeco.pytorch.global.torch.ScalarType.Float), -1L).to(q.scalar_type());
        Tensor y = matmul(att, v);
        return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
    }

    /**
     * Packed-sequence attention (HF {@code position_ids} + document mask).
     *
     * <p>RoPE angles come from explicit per-token {@code positionIds} ([B,T])
     * instead of a flat 0..T-1 counter — this is what TRL BFD packing /
     * FlashAttention varlen produces, where positions reset at every
     * document boundary. When {@code docIds} ([B,T], document index per
     * token) is given, attention is block-diagonal: a token may only attend
     * to tokens of its own document at positions &lt;= its own (causal).
     * Pass {@code docIds == null} for plain causal attention with reset
     * positions only.
     *
     * @param q [B,T,nHeads,hd]  @param k [B,T,nKv,hd]  @param v [B,T,nKv,hd]
     * @return [B,T,nHeads*hd] (o_proj NOT applied)
     */
    public Tensor attendFromQKVPacked(Tensor q, Tensor k, Tensor v,
                                      Tensor positionIds, Tensor docIds) {
        long B = q.size(0);
        long T = q.size(1);
        q = q.transpose(1, 2); // [B,H,T,D]
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);
        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        if (useRope && positionIds != null && positionIds.defined()) {
            Tensor[] cs = ModelingRope.cosSinForPositions(positionIds, ropeTheta, headDim, q.scalar_type());
            // HF duplicate-freq layout: cos/sin [B,1,T,D] = cat(freq, freq)
            Tensor cosFull = cat(new org.bytedeco.pytorch.TensorVector(cs[0], cs[0]), 3);
            Tensor sinFull = cat(new org.bytedeco.pytorch.TensorVector(cs[1], cs[1]), 3);
            Tensor[] rot = ModelingRope.applyWithCosSin(q, k, cosFull, sinFull);
            q = rot[0]; k = rot[1];
        } else if (useRope) {
            q = ModelingRope.apply(q, ropeTheta);
            k = ModelingRope.apply(k, ropeTheta);
        }
        int nRep = nHeads / nKvHeads;
        k = ModelingRope.repeatKv(k, nRep);
        v = ModelingRope.repeatKv(v, nRep);
        double scale = 1.0 / Math.sqrt(headDim);
        if (docIds != null && docIds.defined()) {
            // Block-diagonal causal mask: allowed[i,j] = doc[i]==doc[j] && j<=i
            org.bytedeco.pytorch.Device dev = q.device();
            Tensor idx = org.bytedeco.pytorch.global.torch.arange(new Scalar(0L), new Scalar(T), new Scalar(1L),
                    new org.bytedeco.pytorch.TensorOptions(org.bytedeco.pytorch.global.torch.ScalarType.Long)
                            .device(new org.bytedeco.pytorch.DeviceOptional(dev)));
            Tensor doc = docIds.to(org.bytedeco.pytorch.global.torch.ScalarType.Long);
            Tensor causalOk = idx.unsqueeze(0).le(idx.unsqueeze(1));            // [T,T] j<=i
            Tensor sameDoc = doc.unsqueeze(2).eq(doc.unsqueeze(1));              // [B,T,T]
            Tensor allowed = causalOk.unsqueeze(0).logical_and(sameDoc);         // [B,T,T]
            Tensor mask = org.bytedeco.pytorch.global.torch.zeros(new long[]{B, 1, T, T},
                    new org.bytedeco.pytorch.TensorOptions(q.scalar_type())
                            .device(new org.bytedeco.pytorch.DeviceOptional(dev)));
            mask = mask.masked_fill(allowed.unsqueeze(1).logical_not(), new Scalar(-1e9f));
            Tensor y = org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                    q, k, v, new org.bytedeco.pytorch.TensorOptional(mask), 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(scale), false);
            return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
        }
        if (q.device().is_cuda()) {
            Tensor causalMask = org.bytedeco.pytorch.global.torch.full(new long[]{T, k.size(2)},
                    new Scalar(-1e9f), new org.bytedeco.pytorch.TensorOptions(q.scalar_type())
                            .device(new org.bytedeco.pytorch.DeviceOptional(q.device())))
                    .triu(1L);
            Tensor y = org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                    q, k, v, new org.bytedeco.pytorch.TensorOptional(causalMask), 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(scale), false);
            return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
        }
        Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
        att = att.add(causalMaskOnDevice(T, q));
        att = softmax(att.to(org.bytedeco.pytorch.global.torch.ScalarType.Float), -1L).to(q.scalar_type());
        Tensor y = matmul(att, v);
        return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
    }

    /** Attention with a prepended virtual prefix K/V (PrefixTuning). */
    public Tensor attendFromQKVWithPrefix(Tensor q, Tensor k, Tensor v, Tensor prefixK, Tensor prefixV) {
        long B = q.size(0);
        long T = q.size(1);
        q = q.transpose(1, 2); // [B, H, T, D]
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);
        // HF Qwen3Attention: q_norm/k_norm BEFORE RoPE; prefix virtual keys
        // are concatenated afterwards and stay unrotated.
        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        long P0 = prefixK.size(2);
        if (useRope) {
            // HF: with P prefix tokens in cache, cache_position for real tokens
            // starts at P (position_ids = P..P+T-1); prefix K/V stay unrotated.
            q = ModelingRope.apply(q, ropeTheta, P0);
            k = ModelingRope.apply(k, ropeTheta, P0);
        }
        double scale = 1.0 / Math.sqrt(headDim);
        // HF DynamicCache: prefix K/V (already GQA-expanded or nKvHeads) are
        // concatenated with the RoPE'd K/V BEFORE repeat_kv, then repeat_kv
        // expands both prefix and real tokens together.
        k = cat(new TensorVector(prefixK, k), 2);
        v = cat(new TensorVector(prefixV, v), 2);
        int nRep = nHeads / nKvHeads;
        k = ModelingRope.repeatKv(k, nRep);
        v = ModelingRope.repeatKv(v, nRep);
        long P = prefixK.size(2);
        Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
        // HF create_causal_mask for a cache with P prefix tokens: all prefix
        // keys are always visible to real tokens, only future real tokens are masked.
        Tensor mask = ones(new long[]{T, T}, new org.bytedeco.pytorch.TensorOptions(q.device())).triu(1L);
        Tensor causal = org.bytedeco.pytorch.global.torch.cat(new TensorVector(
                org.bytedeco.pytorch.global.torch.zeros(new long[]{T, P}, new org.bytedeco.pytorch.TensorOptions(q.device())), mask), 1);
        att = att.add(causal.mul(new Scalar(-1e9f)).to(att.scalar_type()));
        att = softmax(att.to(org.bytedeco.pytorch.global.torch.ScalarType.Float), -1L).to(q.scalar_type());
        Tensor y = matmul(att, v);
        return y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
    }

    /**
     * Causal mask created on the same device as the query tensor.
     *
     * <p>The mask must live on the accelerator (MPS / CUDA): mixing a CPU
     * tensor with a device tensor in a binary op is not supported by the
     * MPS backend.
     */
    private static Tensor causalMaskOnDevice(long T, Tensor like) {
        // 掩码必须和 q 一样是 bfloat16 —— 否则
        //   att(bf16) + mask(fp32) -> fp32
        // 之后 matmul(att(fp32), v(bf16)) 会在 MPS 后端报
        //   "Expected arguments of same type but got Float and BFloat16"。
        Tensor onesT = ones(new long[]{T, T},
                new org.bytedeco.pytorch.TensorOptions(like.device()));
        Tensor tri = triu(onesT, 1L);
        Tensor mask = tri.mul(new Scalar(-1e9f));
        if (like.scalar_type() != null) {
            mask = mask.to(like.scalar_type());
        }
        return mask;
    }

    /**
     * Causal mask for decode with past: shape [1,1,T_cur,totalLen].
     * Positions attending into the future (j > pastLen + i) are masked.
     *
     * <p>The mask must live on the same device as the query tensor — mixing a
     * CPU mask with a device tensor makes the MPS backend throw
     * "Expected all tensors to be on the same device".
     */
    private static Tensor causalMaskCached(long pastLen, long T, Tensor like) {
        long total = pastLen + T;
        // ★★★ 关键优化：不再重建 [total × total] 掩码 ★★★
        //
        // 原实现：
        //     Tensor full = causalMaskOnDevice(total, like);  // [total × total]！
        //     return full.narrow(0, pastLen, T);
        //
        // 解码第 n 个 token 时 pastLen = n，于是<b>每一步</b>都要：
        //   1) 分配一个 [n × n] 的 ones 张量
        //   2) 对 [n × n] 做 triu
        //   3) 对 [n × n] 乘 -1e9
        //   4) 对 [n × n] 做 bf16 转换
        // 这是 O(n²) 的无用功，而真正需要的掩码只有 [T × total]（T=1 时就是一行）。
        //
        // 实测（OpProfile）：pastLen=2048 时单次 5.26 ms —— 比整个 matmul 还慢！
        //
        // 新实现：直接用 arange 构造 [1, total] 的判断式，O(total) 且无矩阵。
        //
        // 掩码语义与原实现完全一致：
        //   位置 j 被屏蔽 ⟺ j > pastLen + row
        // 解码时 T=1 → 只有最后一个位置（j = total-1）可见，其余全屏蔽。
        Tensor row = arange(new Scalar(0L), new Scalar(T), new Scalar(1L),
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Long)
                        .device(new org.bytedeco.pytorch.DeviceOptional(like.device())));
        Tensor col = arange(new Scalar(0L), new Scalar(total), new Scalar(1L),
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Long)
                        .device(new org.bytedeco.pytorch.DeviceOptional(like.device())));
        // mask[row, col] = (col > pastLen + row) ? -1e9 : 0
        Tensor allowed = col.unsqueeze(0).le(row.unsqueeze(1).add(new Scalar(pastLen)));
        Tensor mask = org.bytedeco.pytorch.global.torch.zeros(new long[]{T, total},
                new org.bytedeco.pytorch.TensorOptions(like.device())
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float)));
        mask.masked_fill_(allowed.logical_not(), new org.bytedeco.pytorch.Scalar(-1e9f));
        if (like.scalar_type() != null) {
            mask = mask.to(like.scalar_type());
        }
        return mask;
    }

    /**
     * <b>批量分页注意力</b> —— 连续批处理下的核心路径。
     *
     * <p>与 {@link #forwardCached} 的区别：</p>
     * <ul>
     *   <li>支持批内各序列<b>不同的历史长度</b>（变长 batch）；</li>
     *   <li>RoPE 位置偏移<b>逐行</b>给定（每行起始位置不同）；</li>
     *   <li>一次调用处理整个 batch（而非每序列一次）。</li>
     * </ul>
     *
     * @param x         [B, T, C] 输入 hidden states
     * @param rowOffsets 每个序列的起始位置（= 已缓存的 token 数），长度 B
     * @param pastK     [B, H, P, D] 历史 K（已 gather 的连续张量），可为 null
     * @param pastV     [B, H, P, D] 历史 V，可为 null
     * @return {output [B,T,C], newK [B,H,T,D], newV [B,H,T,D]}
     */
    public Tensor[] forwardBatched(Tensor x, long[] rowOffsets,
                                    Tensor pastK, Tensor pastV) {
        long B = x.size(0);
        long T = x.size(1);

        Tensor q = q_proj.forward(x).view(B, T, nHeads, headDim);
        Tensor k = k_proj.forward(x).view(B, T, nKvHeads, headDim);
        Tensor v = v_proj.forward(x).view(B, T, nKvHeads, headDim);

        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        q = q.transpose(1, 2); // [B, H, T, D]
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);

        if (useRope) {
            q = ModelingRope.applyBatched(q, ropeTheta, rowOffsets);
            k = ModelingRope.applyBatched(k, ropeTheta, rowOffsets);
        }

        // GQA repeat：past 与 new 的 head 数必须一致
        int nRep = nHeads / nKvHeads;
        k = ModelingRope.repeatKv(k, nRep);
        v = ModelingRope.repeatKv(v, nRep);

        // 交给分页注意力算子处理变长 mask
        Tensor out = pagedAttention().forward(q, k, v, pastK, pastV, rowOffsets);
        // out: [B, H, T, D] → [B, T, H*D]
        Tensor y = out.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
        return new Tensor[]{o_proj.forward(y), k, v};
    }

    /** 分页注意力算子（按 head 数惰性创建）。 */
    private org.bytedeco.pytorch.llm.attention.PagedAttention pagedAttention() {
        if (pagedAttn == null || pagedAttn.numHeads() != nHeads || pagedAttn.headDim() != headDim) {
            pagedAttn = new org.bytedeco.pytorch.llm.attention.PagedAttention(nHeads, headDim);
        }
        return pagedAttn;
    }

    private org.bytedeco.pytorch.llm.attention.PagedAttention pagedAttn;

    // ---- cache-aware incremental decode (named method, no native vtable touch) ----

    /**
     * Cache-aware forward for inference serving.
     *
     * @param x             input hidden states, shape [B, T, C]  (T=1 for decode, T≥1 for prefill)
     * @param positionOffset starting position index for RoPE (total tokens already processed)
     * @param pastK          cached K from previous steps, shape [B, nHeads, pastLen, headDim]
     *                       (already GQA-repeated), or null / empty
     * @param pastV          cached V from previous steps, same layout, or null / empty
     * @return array of 3 tensors: {output [B,T,C], newK [B,nHeads,T,headDim], newV [B,nHeads,T,headDim]}
     *         where newK/newV are GQA-repeated (nHeads, not nKvHeads) for cache storage consistency
     */
    public Tensor[] forwardCached(Tensor x, long positionOffset, Tensor pastK, Tensor pastV) {
        long B = x.size(0);
        long T = x.size(1);

        Tensor q = q_proj.forward(x).view(B, T, nHeads, headDim);
        Tensor k = k_proj.forward(x).view(B, T, nKvHeads, headDim);
        Tensor v = v_proj.forward(x).view(B, T, nKvHeads, headDim);

        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        q = q.transpose(1, 2);
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);

        if (useRope) {
            q = ModelingRope.apply(q, ropeTheta, positionOffset);
            k = ModelingRope.apply(k, ropeTheta, positionOffset);
        }

        // ★★★ GQA 处理：两条路 ★★★
        //
        // (a) 原生 GQA（MPS enable_gqa=true）：K/V 保持 nKvHeads 个头，
        //     由 kernel 内部广播到 nHeads 个头。**不物化任何拷贝**。
        // (b) 旧路径：手工 repeatKv —— 把 K/V expand+contiguous 成 nHeads 个头。
        //     拷贝流量 = nHeads × T × D × 2B × 2(K,V)，随上下文线性增长。
        //
        // 选哪条取决于 KV cache 的几何：
        //   cache 存 nKvHeads 个头 → 必须走 (a)（否则 cache 与 attention 头数不匹配）
        //   cache 存 nHeads 个头 → 走 (b)（保持与既有 cache 兼容）
        int nRep = nHeads / nKvHeads;
        boolean useNativeGqa = nativeGqa && nRep > 1 && kvCacheHeads > 0
                && kvCacheHeads == nKvHeads
                && pastK != null && pastK.defined() && pastK.dim() == 4
                && pastK.size(1) == nKvHeads;

        if (!useNativeGqa) {
            // GQA repeat BEFORE cache concat so past/new share the same head count
            k = ModelingRope.repeatKv(k, nRep);
            v = ModelingRope.repeatKv(v, nRep);
        }

        long pastLen = 0L;
        boolean preallocated = false;
        if (pastK != null && pastK.defined() && pastK.dim() >= 3) {
            // Accept [B,H,past,D] or [past,H,D] (from PagedKvCache.gather)
            if (pastK.dim() == 3) {
                // [T, H, D] → [1, H, T, D] then expand batch
                pastK = pastK.permute(1, 0, 2).unsqueeze(0); // [1, H, T, D]
                pastV = pastV.permute(1, 0, 2).unsqueeze(0);
                if (B > 1) {
                    pastK = pastK.expand(new long[]{B, pastK.size(1), pastK.size(2), pastK.size(3)});
                    pastV = pastV.expand(new long[]{B, pastV.size(1), pastV.size(2), pastV.size(3)});
                }
            }
            // ★★ 预分配 buffer 的判定 ★★
            //
            // 调用方可能传两种东西：
            //   (a) 老路径：长度**恰好等于**历史长度的张量 —— size(2) == pastLen
            //   (b) 新路径：预分配的长 buffer —— size(2) == maxLen > pastLen
            //
            // 判定依据：历史长度 == positionOffset（调用方传的 RoPE 位置
            // 就是「已缓存的 token 数」）。
            //   老路径：size(2) == pastLen == positionOffset ⇒ size(2) > positionOffset 为假
            //   新路径：size(2) == maxLen > positionOffset     ⇒ 为真
            //
            // ★ 注意 positionOffset == 0 的情况（prefill / 第一步）★
            //   老路径此时传的是空张量（size(2) == 0）⇒ 0 > 0 为假 ⇒ 走老路径 ✓
            //   新路径此时传的是整块 buffer（size(2) == maxLen > 0）⇒ 为真 ⇒ 走新路径 ✓
            long capacity = pastK.size(2);
            preallocated = (capacity > positionOffset);
            pastLen = preallocated ? positionOffset : capacity;
        }

        Tensor newK = k; // [B, H, T, D] — what callers store into cache
        Tensor newV = v;

        // ★★★ 预分配 KV cache 快路径：原地写，不 cat ★★★
        //
        // 若调用方提供的是预分配的长 buffer，就把新 token 直接写进
        // buffer 的 [pastLen, pastLen+T) 位置，然后用 narrow 取出有效前缀。
        //
        // 这样避免了 `cat(pastK, k)` —— 后者每次都要在 MPS 上分配一个新
        // buffer 并把整个历史拷一遍（O(n) 流量 + 一次分配）。
        // 实测（MpsAllocBench）：单次 cat 0.16~0.83 ms，×56 = 9~46 ms/token。
        //
        // ★ 注意 pastLen == 0 时也要写！★
        //   prefill（第一轮）pastLen = 0，但新 token 仍然要落到 buffer 的
        //   [0, T) 位置 —— 否则 buffer 里全是 0，注意力看不到任何内容。
        if (preallocated && pastK != null && pastK.defined() && pastK.dim() == 4
                && pastV != null && pastV.defined() && pastV.dim() == 4
                && pastK.size(2) >= pastLen + T
                && pastV.size(2) >= pastLen + T
                // ★ head 数必须与新算出来的 k/v 一致，否则 copy_ 会形状报错 ★
                && pastK.size(1) == k.size(1)) {
            // 把新 token 写进 buffer 的 [pastLen, pastLen+T)
            Tensor kBuf = pastK.narrow(2, pastLen, T);
            Tensor vBuf = pastV.narrow(2, pastLen, T);
            kBuf.copy_(k);
            vBuf.copy_(v);
            // 有效前缀视图（零拷贝）
            k = pastK.narrow(2, 0, pastLen + T);
            v = pastV.narrow(2, 0, pastLen + T);
            // 返回给调用方的「新 K/V」= 已经写进 buffer 的那一段（view）
            newK = kBuf;
            newV = vBuf;
        } else if (pastLen > 0) {
            k = cat(new org.bytedeco.pytorch.TensorVector(pastK, k), 2);
            v = cat(new org.bytedeco.pytorch.TensorVector(pastV, v), 2);
        }

        long totalLen = pastLen + T;
        double scale = 1.0 / Math.sqrt(headDim);

        // ★★ MPS 原生 fused SDPA 路径 ★★
        // 手写 matmul+softmax+matmul 会把注意力矩阵完整物化到显存，
        // 在 MPS 上 kernel launch 次数暴增，是解码吞吐的主要瓶颈。
        // scaled_dot_product_attention 会走 Metal 的 fused kernel，
        // 注意力矩阵留在片上/分块计算，解码吞吐可提升数倍。
        if (useFusedSdpa(q)) {
            Tensor y = fusedSdpa(q, k, v, pastLen, T, scale, useNativeGqa);
            y = y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
            return new Tensor[]{o_proj.forward(y), newK, newV};
        }

        Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
        if (pastLen == 0) {
            att = att.add(causalMaskOnDevice(T, q));
        } else if (T == 1) {
            // ★ 解码（T=1）：新 token 可见全部历史 + 自己 ⇒ 无需任何掩码 ★
            //
            // 解码时 q 只有 1 行，历史 K/V 全部可见，最后一列就是自己。
            // 所以「前 pastLen 列全可见 + 最后一列可见」= 全部可见，
            // 掩码是恒等的 —— 直接跳过，省掉一整次 [1 × total] 掩码构造 + 加法。
            //
            // 这在 T=1 时语义完全等价（非因果方向上没有未来位置）。
        } else {
            att = att.add(causalMaskCached(pastLen, T, q));
        }
        att = softmax(att, -1L);
        Tensor y = matmul(att, v);
        y = y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);

        return new Tensor[]{o_proj.forward(y), newK, newV};
    }

    /**
     * 判断是否可以用 MPS 原生 fused SDPA。
     *
     * <p>要求：Q/K/V 同设备（都在 MPS 上）、dtype 一致、且后端支持 fused kernel。</p>
     */
    private boolean useFusedSdpa(Tensor q) {
        if (!fusedSdpa) return false;
        try {
            if (q == null) return false;
            try {
                // CUDA FlashAttention-via-SDPA 与 MPS fused 同开关：vLLM/TensorRT-LLM 均走 fused kernel，
                // 不再物化 [T,total] 注意力矩阵。CPU 保留手写路径（fused 无收益且兼容性更差）。
                return q.device().is_mps() || q.device().is_cuda();
            } catch (Exception e) { return false; }
        } catch (Exception e) {
            return false;
        }
    }

    // =====================================================================
    // mRoPE + KV cache —— 多模态推理的核心路径
    // =====================================================================

    /**
     * <b>mRoPE + KV cache</b> 的注意力前向。
     *
     * <p>这是把多模态推理接进连续批处理流水线的关键方法。它与
     * {@link #forwardCached} 的区别是：RoPE 不是用一维位置偏移，而是用
     * 3 轴（t/h/w）的位置表 —— 因为视觉 token 在空间网格上有自己的坐标。</p>
     *
     * <h2>为什么不能简单地把 mRoPE 表切片</h2>
     * <p>解码时新算的只有 1 个（或几个）token，但它的 mRoPE 位置可能落在
     * 网格的任意 (h, w) 上（生成阶段就是纯文本位置）。因此 cos/sin 表必须
     * <b>只取当前步的那几行</b>，而不是整表复用。</p>
     *
     * <h2>KV cache 里的历史 K 已经带过 RoPE</h2>
     * <p>历史 K 在写入 cache 时就已经旋转过了，所以这里只旋转新的 K，
     * 不重复旋转历史。这与 {@link #forwardCached} 的语义一致。</p>
     *
     * @param x        [B, T, C] 输入 hidden
     * @param cos      [3, B, T, headDim] 当前步的 mRoPE cos 表
     * @param sin      [3, B, T, headDim] 当前步的 mRoPE sin 表
     * @param pastK    [B, H, P, D] 已缓存（已旋转）的 K，可为 null
     * @param pastV    [B, H, P, D] 已缓存的 V，可为 null
     * @return {output [B,T,C], newK [B,H,T,D], newV [B,H,T,D]}
     */
    public Tensor[] forwardCachedWithMrope(Tensor x, Tensor cos, Tensor sin,
                                           Tensor pastK, Tensor pastV) {
        return forwardCachedWithMrope(x, cos, sin, pastK, pastV, null);
    }

    /**
     * mRoPE + KV cache 的注意力前向，支持<b>批内变长历史</b>。
     *
     * <p>这是连续批处理路径：批内每个请求的历史长度不同，mask 必须逐行
     * 构建。{@code pastLens[i]} 是第 i 行的历史长度；传 {@code null}
     * 表示所有行等长（退化为普通单序列语义）。</p>
     *
     * @param pastLens 每行的历史长度，可为 null
     */
    public Tensor[] forwardCachedWithMrope(Tensor x, Tensor cos, Tensor sin,
                                           Tensor pastK, Tensor pastV,
                                           long[] pastLens) {
        return forwardCachedWithMrope(x, cos, sin, pastK, pastV, pastLens, null);
    }

    /**
     * mRoPE + KV cache 的注意力前向，支持批内变长历史<b>且每行 token 数不同</b>。
     *
     * @param pastLens 每行的历史长度，可为 null
     * @param rowLens  每行的有效 token 数（右 padding 必须屏蔽），可为 null
     */
    public Tensor[] forwardCachedWithMrope(Tensor x, Tensor cos, Tensor sin,
                                           Tensor pastK, Tensor pastV,
                                           long[] pastLens, int[] rowLens) {
        long B = x.size(0);
        long T = x.size(1);

        Tensor q = q_proj.forward(x).view(B, T, nHeads, headDim);
        Tensor k = k_proj.forward(x).view(B, T, nKvHeads, headDim);
        Tensor v = v_proj.forward(x).view(B, T, nKvHeads, headDim);

        if (useQkNorm) {
            q = q_norm.forward(q);
            k = k_norm.forward(k);
        }
        q = q.transpose(1, 2);   // [B, H, T, D]
        k = k.transpose(1, 2);
        v = v.transpose(1, 2);

        // ---- mRoPE rotation on the new tokens only ----
        if (cos != null && cos.defined()) {
            Tensor[] rot = ModelingRope.applyMrope(q, k, cos, sin, mropeSection);
            q = rot[0];
            k = rot[1];
        }

        // ---- GQA repeat ----
        int nRep = nHeads / nKvHeads;
        k = ModelingRope.repeatKv(k, nRep);
        v = ModelingRope.repeatKv(v, nRep);

        Tensor newK = k;   // [B, H, T, D] — what callers store into the cache
        Tensor newV = v;

        long pastLen = 0L;
        boolean variableLen = pastLens != null;
        if (pastK != null && pastK.defined() && pastK.dim() >= 3) {
            if (pastK.dim() == 3) {
                // [T, H, D] → [1, H, T, D], then expand the batch
                pastK = pastK.permute(1, 0, 2).unsqueeze(0);
                pastV = pastV.permute(1, 0, 2).unsqueeze(0);
                if (B > 1) {
                    pastK = pastK.expand(new long[]{B, pastK.size(1), pastK.size(2), pastK.size(3)});
                    pastV = pastV.expand(new long[]{B, pastV.size(1), pastV.size(2), pastV.size(3)});
                }
            }
            pastLen = pastK.size(2);
        }

        long totalLen = pastLen + T;
        double scale = 1.0 / Math.sqrt(headDim);

        Tensor y = null;
        // ★ mRoPE 预分配快路径：pastLens 全部等长且 pastK 是整块 buffer（容量>历史长）时，
        //   新 K/V 原地写入 [L,L+T)，narrow 零拷贝视图走 fused SDPA，免 cat 物化。
        //   变长（不等长）仍走 pagedAttention；无 pastLens 时保持原 cat 语义（历史长不可知，杜绝错位）。
        boolean mropeUniformPrealloc = false;
        long mropeUniformLen = -1;
        if (variableLen && pastK != null && pastK.defined() && pastK.dim() == 4
                && pastK.size(1) == k.size(1) && pastLens.length == B && B > 0) {
            long u = pastLens[0]; boolean uniform = u >= 0;
            for (long pl : pastLens) if (pl != u) { uniform = false; break; }
            if (uniform && pastK.size(2) > u && pastK.size(2) >= u + T
                    && pastV != null && pastV.defined() && pastV.dim() == 4 && pastV.size(2) >= u + T) {
                mropeUniformPrealloc = true; mropeUniformLen = u;
            }
        }
        if (mropeUniformPrealloc) {
            Tensor kSlot = pastK.narrow(2, mropeUniformLen, T);
            Tensor vSlot = pastV.narrow(2, mropeUniformLen, T);
            try { kSlot.copy_(k); vSlot.copy_(v); } finally { kSlot.close(); vSlot.close(); }
            Tensor fullK = pastK.narrow(2, 0, mropeUniformLen + T);
            Tensor fullV = pastV.narrow(2, 0, mropeUniformLen + T);
            try {
                if (useFusedSdpa(q)) {
                    y = fusedSdpa(q, fullK, fullV, mropeUniformLen, T, scale, false);
                } else {
                    Tensor att = matmul(q, fullK.transpose(-2, -1)).mul(new Scalar(scale));
                    if (mropeUniformLen == 0) att = att.add(causalMaskOnDevice(T, q));
                    else if (T > 1) att = att.add(causalMaskCached(mropeUniformLen, T, q));
                    att = softmax(att, -1L);
                    y = matmul(att, fullV);
                }
            } finally { fullK.close(); fullV.close(); }
            y = y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
            return new Tensor[]{o_proj.forward(y), newK, newV};
        }
        if (variableLen) {
            // ★ 变长历史：交给分页注意力算子逐行构建因果 mask。
            //
            // The paged attention operator takes the past and the new columns
            // SEPARATELY (it concatenates them itself and builds the
            // per-row mask), so the caller must NOT pre-concatenate.
            y = pagedAttention().forward(q, k, v, pastK, pastV, pastLens, rowLens);
        }
        if (!variableLen) {
            if (pastLen > 0) {
                k = cat(new org.bytedeco.pytorch.TensorVector(pastK, k), 2);
                v = cat(new org.bytedeco.pytorch.TensorVector(pastV, v), 2);
            }
            if (useFusedSdpa(q)) {
                y = fusedSdpa(q, k, v, pastLen, T, scale, false);
            } else {
                Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));
                if (pastLen == 0) {
                    att = att.add(causalMaskOnDevice(T, q));
                } else {
                    att = att.add(causalMaskCached(pastLen, T, q));
                }
                att = softmax(att, -1L);
                y = matmul(att, v);
            }
        }
        y = y.transpose(1, 2).contiguous().view(B, T, (long) nHeads * headDim);
        return new Tensor[]{o_proj.forward(y), newK, newV};
    }

    /**
     * MPS 原生 fused scaled-dot-product attention。
     *
     * @param q       [B, H, T, D]
     * @param k       [B, Hkv, totalLen, D]（enableGqa 时）或 [B, H, totalLen, D]
     * @param v       同 k
     * @param pastLen 历史长度
     * @param T       当前步长度
     * @param scale   缩放系数
     * @param enableGqa 是否用 MPS 原生 GQA 广播（K/V 只有 Hkv 个头）
     * @return [B, H, T, D]
     */
    private Tensor fusedSdpa(Tensor q, Tensor k, Tensor v,
                             long pastLen, long T, double scale, boolean enableGqa) {
        boolean causal = true;
        if (pastLen == 0) {
            // 全因果：标准 causal SDPA
            // 参数顺序：q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa
            // ★ MPS 的 fused SDPA 不支持 dropout（必须为 0），否则报
            //   "scaled_dot_product_attention for MPS does not support dropout"
            return org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                    q, k, v, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, causal,
                    new org.bytedeco.pytorch.DoubleOptional(scale), enableGqa);
        }
        // 带历史：需要非对称掩码（只看前 pastLen + i 列）。
        // fused SDPA 的 is_causal=True 会把「最后 totalLen 个」当作因果对齐，
        // 与我们「前 pastLen 列全部可见」的需求不一致，
        // 所以这里用一个显式的 attn_mask。
        long total = pastLen + T;

        // ★★★ 解码快路径：T=1 时掩码是恒等的，直接不传掩码 ★★★
        //
        // 解码时 q 只有 1 行（new token），历史 K/V 全部可见，
        // 最后一列（自己）也可见 ⇒ 没有需要屏蔽的位置 ⇒ 掩码 ≡ 0。
        //
        // 原实现每步都要构造 [1 × total] 的掩码（arange × 2 + 比较 +
        // masked_fill + dtype 转换 ≈ 6 个算子 + 3 次 MPS buffer 分配），
        // 28 层 × 2 = 56 次/token。跳过它可省下约 2~4 ms/token。
        //
        // 语义等价性：T=1 时 causal mask 的定义是「屏蔽 j > pastLen + 0」，
        // 而 j 的取值范围是 [0, pastLen]（最后一列 pastLen 就是自己），
        // 因此没有任何 j 被屏蔽 —— 掩码恒为 0。
        if (T == 1) {
            return org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                    q, k, v, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(scale), enableGqa);
        }

        Tensor mask = causalMaskCached(pastLen, T, q); // [T, total]
        Tensor mask4 = mask.view(new long[]{1L, 1L, T, total});
        Tensor out = org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                q, k, v, new org.bytedeco.pytorch.TensorOptional(mask4), 0.0d, false,
                new org.bytedeco.pytorch.DoubleOptional(scale), enableGqa);
        return out;
    }
}
