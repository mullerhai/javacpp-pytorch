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
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.TensorOptionalList;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptional;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.LoraLinear;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.configuration.Qwen3_5Config;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionTower;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * HuggingFace {@code Qwen3_5ForConditionalGeneration} (transformers 5.27.1) —
 * hybrid GatedDeltaNet (linear attention) / full attention language model with
 * vision tower, matching the local Qwen3.5-0.8B checkpoint key-for-key.
 *
 * <p>Module layout (mirrors the safetensors keys exactly):
 * <pre>
 *   model.language_model.embed_tokens.weight
 *   model.language_model.layers.{i}.{input_layernorm,post_attention_layernorm,mlp,
 *       linear_attn | self_attn}.*
 *   model.language_model.norm.weight
 *   model.visual.{patch_embed,pos_embed,blocks.{i},merger}.*
 *   lm_head.weight
 * </pre>
 *
 * <p>Linear-attention layers use {@link Qwen3_5GatedDeltaNet} (reference chunked
 * gated delta rule from HF {@code modeling_qwen3_5.py}). Full-attention layers
 * use gated Q projection ({@code num_heads * head_dim * 2}), QK-norm and RoPE.
 * Qwen3.5 RMSNorm is zero-centered: {@code (x * rsqrt(mean(x²)+eps)) * (1 + weight)}.
 *
 * <p>MTP head weights ({@code mtp.*}) are unmaterialised inference-only extras;
 * they are ignored with {@code strict(false)} just as Python's
 * {@code Qwen3_5ForConditionalGeneration} does (HF prints MISSING lm_head only).
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class Qwen3_5ForConditionalGeneration extends Module {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    public final org.bytedeco.pytorch.llm.transformers.PretrainedConfig baseCfg;
    public final Qwen3_5Model model;
    public final LinearImpl lm_head;
    private final Qwen3_5Config cfg;
    private final int imageTokenId;
    private final LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();

    public Qwen3_5ForConditionalGeneration(PretrainedConfig base) {
        super("Qwen3_5ForConditionalGeneration");
        this.baseCfg = base;
        this.cfg = new Qwen3_5Config(base);
        this.model = register_module("model", new Qwen3_5Model(this.cfg));
        this.lm_head = register_module("lm_head",
                new LinearImpl(new LinearOptions(cfg.hiddenSize(), cfg.vocabSize()).bias(false)));
        // HF Qwen3.5-0.8B has tie_word_embeddings=false but omits lm_head.weight
        // from the checkpoint (tied in practice); mirror HF by sharing storage.
        try { lm_head.weight().requires_grad_(false); } catch (Throwable ignored) {}
        lm_head.weight().set_data(model.language_model.embed_tokens.weight());
        this.imageTokenId = cfg.imageTokenId();
    }

    public static Qwen3_5ForConditionalGeneration fromConfig(PretrainedConfig cfg) {
        return new Qwen3_5ForConditionalGeneration(cfg);
    }

    public void retieWordEmbeddings() {
        Tensor emb = model.language_model.embed_tokens.weight();
        try { lm_head.weight().requires_grad_(false); } catch (Throwable ignored) {}
        Tensor local = lm_head.weight();
        local.set_data(emb);
    }

    public PretrainedConfig config() { return baseCfg; }
    public Qwen3_5Model model() { return model; }
    public int imageTokenId() { return imageTokenId; }

    @Override
    public Tensor forward(Tensor inputIds) {
        return forward(inputIds, null, null, null);
    }

    /** Full multimodal forward. */
    public Tensor forward(Tensor inputIds, Tensor attentionMask, Tensor pixelValues, Tensor gridTHW) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        Tensor emb = model.language_model.embed_tokens.forward(ids);
        if (pixelValues != null && pixelValues.defined()) {
            emb = mergeVisionFeatures(emb, ids, pixelValues, gridTHW);
        }
        Tensor hidden = model.language_model.forwardEmbeddings(emb, cfg.ropeTheta(),
                cfg.partialRotaryFactor(), cfg.mropeSection());
        return lm_head.forward(hidden);
    }

    /** Merge vision features into image-pad placeholder slots. */
    public Tensor mergeVisionFeatures(Tensor emb, Tensor ids, Tensor pixelValues, Tensor gridTHW) {
        Tensor vision = model.visual.forward(pixelValues, gridTHW);
        long B = emb.size(0), T = emb.size(1), H = emb.size(2);
        Tensor mask = eq(ids, new Scalar(imageTokenId));
        long slots = mask.sum().item_long();
        if (slots == 0) return emb;
        if (slots != vision.size(0)) {
            throw new IllegalStateException("Image placeholder token count (" + slots
                    + ") != vision token count (" + vision.size(0) + ")");
        }
        Tensor idx = nonzero(mask.reshape(-1)).reshape(-1);
        TensorOptionalList indices = new TensorOptionalList();
        indices.push_back(new TensorOptional(idx));
        return emb.reshape(B * T, H)
                .index_put(indices, vision.to(emb.scalar_type()), false)
                .reshape(B, T, H);
    }

    // ---------------------------------------------------------------------
    // PEFT / LoRA integration
    // ---------------------------------------------------------------------

    public Map<String, LoraLinear> loraAdapters() { return Collections.unmodifiableMap(loraAdapters); }
    public boolean hasLora() { return !loraAdapters.isEmpty(); }

    public LinkedHashMap<String, LinearImpl> namedLinears() {
        LinkedHashMap<String, LinearImpl> out = new LinkedHashMap<>();
        for (int i = 0; i < model.language_model.layers.size(); i++) {
            Qwen3_5DecoderLayer layer = model.language_model.layers.get(i);
            String p = "model.language_model.layers." + i;
            if (layer.self_attn != null) {
                out.put(p + ".self_attn.q_proj", layer.self_attn.q_proj);
                out.put(p + ".self_attn.k_proj", layer.self_attn.k_proj);
                out.put(p + ".self_attn.v_proj", layer.self_attn.v_proj);
                out.put(p + ".self_attn.o_proj", layer.self_attn.o_proj);
            }
            out.put(p + ".mlp.gate_proj", layer.mlp.gate_proj);
            out.put(p + ".mlp.up_proj", layer.mlp.up_proj);
            out.put(p + ".mlp.down_proj", layer.mlp.down_proj);
        }
        return out;
    }

    public List<LoraLinear> attachLora(LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        List<LoraLinear> adapters = new ArrayList<>();
        for (int i = 0; i < model.language_model.layers.size(); i++) {
            Qwen3_5DecoderLayer layer = model.language_model.layers.get(i);
            if (layer.self_attn != null) {
                for (String leaf : new String[]{"q_proj", "k_proj", "v_proj", "o_proj"}) {
                    String full = "model.language_model.layers." + i + ".self_attn." + leaf;
                    if (!matchesTarget(full, leaf, config)) continue;
                    LinearImpl base = leaf.equals("q_proj") ? layer.self_attn.q_proj
                            : leaf.equals("k_proj") ? layer.self_attn.k_proj
                            : leaf.equals("v_proj") ? layer.self_attn.v_proj : layer.self_attn.o_proj;
                    LoraLinear a = layer.attachLora(leaf, base, config);
                    if (a != null) { loraAdapters.put(full, a); adapters.add(a); }
                }
            }
        }
        return adapters;
    }

    private static boolean matchesTarget(String full, String leaf, LoraConfig cfg) {
        if (cfg.isExcluded(full) || cfg.isExcluded(leaf)) return false;
        if (!cfg.shouldTransformLayer(full, -1)) return false;
        return cfg.isAllLinear() || org.bytedeco.pytorch.llm.peft.PeftModelHelper.matchesTarget(full, cfg);
    }

    public void freezeBaseModelParameters() {
        TensorVector params = parameters();
        for (long i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            if (p != null && p.defined()) p.set_requires_grad(false);
        }
    }

    // =====================================================================
    // Inner modules
    // =====================================================================

    public static class Qwen3_5Model extends Module {
        public final Qwen3_5TextModel language_model;
        public final QwenVisionTower visual;

        public Qwen3_5Model(Qwen3_5Config cfg) {
            super("Qwen3_5Model");
            this.language_model = register_module("language_model", new Qwen3_5TextModel(cfg));
            int hidden = cfg.visionHiddenSize() > 0 ? cfg.visionHiddenSize() : 1024;
            int outHidden = cfg.visionOutHiddenSize() > 0 ? cfg.visionOutHiddenSize() : 1024;
            int heads = cfg.visionNumHeads() > 0 ? cfg.visionNumHeads() : 16;
            int depth = cfg.visionDepth() > 0 ? cfg.visionDepth() : 12;
            int patch = 16, tPatch = 2, merge = 2;
            int inter = cfg.visionIntermediateSize() > 0 ? cfg.visionIntermediateSize() : hidden * 4;
            int numPos = cfg.visionNumPositionEmbeddings() > 0 ? cfg.visionNumPositionEmbeddings() : 2304;
            double eps = cfg.layerNormEps() > 0 ? cfg.layerNormEps() : 1e-6;
            this.visual = register_module("visual", new QwenVisionTower(
                    QwenVisionTower.PatchEmbed.CONV3D_PROJ,
                    QwenVisionTower.Merger.QWEN3,
                    QwenVisionTower.BlockMlp.GELU_FC,
                    hidden, heads, depth, patch, tPatch, merge, outHidden, inter, numPos, eps,
                    0, new int[0], 10000.0));
        }

        @Override
        public Tensor forward(Tensor inputIds) {
            return language_model.forward(inputIds);
        }
    }

    public static class Qwen3_5TextModel extends Module {
        public final EmbeddingImpl embed_tokens;
        public final List<Qwen3_5DecoderLayer> layers = new ArrayList<>();
        public final Qwen3_5RMSNorm norm;
        private final Qwen3_5Config cfg;

        public Qwen3_5TextModel(Qwen3_5Config cfg) {
            super("Qwen3_5TextModel");
            this.cfg = cfg;
            this.embed_tokens = register_module("embed_tokens",
                    new EmbeddingImpl(cfg.vocabSize(), cfg.hiddenSize()));
            List<String> types = cfg.layerTypes();
            for (int i = 0; i < cfg.numHiddenLayers(); i++) {
                String t = i < types.size() ? types.get(i) : "linear_attention";
                layers.add(register_module("layers/" + i, new Qwen3_5DecoderLayer(cfg, i, t)));
            }
            this.norm = register_module("norm", new Qwen3_5RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
        }

        @Override
        public Tensor forward(Tensor inputIds) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            Tensor emb = embed_tokens.forward(ids);
            return forwardEmbeddings(emb, cfg.ropeTheta(), cfg.partialRotaryFactor(), cfg.mropeSection());
        }

        /**
         * Forward from precomputed token embeddings (with vision features spliced in).
         * RoPE matches HF Qwen3_5TextRotaryEmbedding (partial rotation + mrope recomposition).
         */
        public Tensor forwardEmbeddings(Tensor emb, double ropeTheta, double partialFactor, int[] mropeSection) {
            long B = emb.size(0), T = emb.size(1), D = emb.size(2);
            Tensor x = emb;
            long headDim = (cfg.base().extra().get("head_dim") instanceof Number n)
                    ? n.longValue() : D / Math.max(1, cfg.numAttentionHeads());
            Tensor[] cosSin = partialRopeCosSin(T, headDim,
                    ropeTheta, partialFactor, mropeSection, x.device(), x.scalar_type());
            for (Qwen3_5DecoderLayer layer : layers) {
                x = layer.forward(x, cosSin[0], cosSin[1]);
            }
            return norm.forward(x);
        }
    }

    /** Qwen3.5 zero-centered RMSNorm: output = (x * rsqrt(var+eps)) * (1 + weight). */
    public static class Qwen3_5RMSNorm extends Module {
        private final long hidden;
        private final double eps;
        private final Tensor weight;

        public Qwen3_5RMSNorm(long hidden, double eps) {
            super("RMSNorm");
            this.hidden = hidden;
            this.eps = eps > 0 ? eps : 1e-6;
            Tensor w = zeros(hidden);
            register_parameter("weight", w, true);
            this.weight = w;
        }

        public Tensor weight() { return weight; }

        @Override
        public Tensor forward(Tensor x) {
            Tensor xf = x.to(ScalarType.Float);
            Tensor var = pow(xf, new Scalar(2.0))
                    .mean(new long[]{xf.dim() - 1}, true, new ScalarTypeOptional());
            Tensor normed = xf.mul(rsqrt(var.add(new Scalar(eps))));
            Tensor w = weight.to(ScalarType.Float).add(new Scalar(1.0));
            return normed.mul(w).to(x.scalar_type());
        }
    }

    /** Gated RMSNorm for the linear-attention output: norm(x) * silu(gate). */
    public static class Qwen3_5RMSNormGated extends Module {
        private final long dim;
        private final double eps;
        private final Tensor weight;

        public Qwen3_5RMSNormGated(long dim, double eps) {
            super("RMSNormGated");
            this.dim = dim;
            this.eps = eps > 0 ? eps : 1e-6;
            Tensor w = ones(dim);
            register_parameter("weight", w, true);
            this.weight = w;
        }

        public Tensor weight() { return weight; }

        @Override
        public Tensor forward(Tensor x, Tensor gate) {
            Tensor xf = x.to(ScalarType.Float);
            Tensor var = pow(xf, new Scalar(2.0))
                    .mean(new long[]{xf.dim() - 1}, true, new ScalarTypeOptional());
            Tensor normed = xf.mul(rsqrt(var.add(new Scalar(eps)))).to(x.scalar_type());
            return weight.mul(normed).mul(silu(gate.to(ScalarType.Float)).to(x.scalar_type()));
        }
    }

    public static class Qwen3_5MLP extends Module {
        public final LinearImpl gate_proj, up_proj, down_proj;
        private final boolean zeroCentered;

        public Qwen3_5MLP(Qwen3_5Config cfg, boolean zeroCentered) {
            super("MLP");
            this.zeroCentered = zeroCentered;
            gate_proj = register_module("gate_proj",
                    new LinearImpl(new LinearOptions(cfg.hiddenSize(), cfg.intermediateSize()).bias(false)));
            up_proj = register_module("up_proj",
                    new LinearImpl(new LinearOptions(cfg.hiddenSize(), cfg.intermediateSize()).bias(false)));
            down_proj = register_module("down_proj",
                    new LinearImpl(new LinearOptions(cfg.intermediateSize(), cfg.hiddenSize()).bias(false)));
        }

        @Override
        public Tensor forward(Tensor x) {
            return down_proj.forward(silu(gate_proj.forward(x)).mul(up_proj.forward(x)));
        }
    }

    public static class Qwen3_5Attention extends Module {
        public final LinearImpl q_proj, k_proj, v_proj, o_proj;
        public final Qwen3_5RMSNorm q_norm, k_norm;
        private final int nHeads, nKvHeads, headDim;
        private final LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();

        public Qwen3_5Attention(Qwen3_5Config cfg) {
            super("Attention");
            this.nHeads = cfg.numAttentionHeads();
            this.nKvHeads = cfg.numKeyValueHeads();
            // Qwen3Config.headDim() returns default 128 for qwen3_5_text; HF Qwen3_5 uses head_dim=256.
            this.headDim = (cfg.base().extra().get("head_dim") instanceof Number n)
                    ? n.intValue() : cfg.hiddenSize() / nHeads;
            boolean bias = cfg.attentionBias();
            q_proj = register_module("q_proj", new LinearImpl(
                    new LinearOptions(cfg.hiddenSize(), (long) nHeads * headDim * 2).bias(bias)));
            k_proj = register_module("k_proj", new LinearImpl(
                    new LinearOptions(cfg.hiddenSize(), (long) nKvHeads * headDim).bias(bias)));
            v_proj = register_module("v_proj", new LinearImpl(
                    new LinearOptions(cfg.hiddenSize(), (long) nKvHeads * headDim).bias(bias)));
            o_proj = register_module("o_proj", new LinearImpl(
                    new LinearOptions((long) nHeads * headDim, cfg.hiddenSize()).bias(bias)));
            q_norm = register_module("q_norm", new Qwen3_5RMSNorm(headDim, cfg.rmsNormEps()));
            k_norm = register_module("k_norm", new Qwen3_5RMSNorm(headDim, cfg.rmsNormEps()));
        }

        public LoraLinear attachLora(String leaf, LinearImpl base, LoraConfig cfg) {
            LoraLinear lora = LoraLinear.borrowBase(base, cfg);
            loraAdapters.put(leaf, lora);
            return lora;
        }

        private Tensor apply(String leaf, LinearImpl base, Tensor x) {
            LoraLinear lora = loraAdapters.get(leaf);
            return (lora != null) ? lora.forward(x) : base.forward(x);
        }

        @Override
        public Tensor forward(Tensor x, Tensor cos, Tensor sin) {
            long B = x.size(0), T = x.size(1);
            Tensor qProj = apply("q_proj", q_proj, x);
            Tensor qg = qProj.view(B, T, 2, nHeads, headDim);
            TensorVector cv = chunk(qg, 2, 2);
            Tensor q = cv.get(0).squeeze(2);
            Tensor gate = cv.get(1).squeeze(2).reshape(B, T, nHeads * headDim);
            q = q_norm.forward(q).transpose(1, 2); // [B, H, T, D]
            Tensor k = k_norm.forward(apply("k_proj", k_proj, x).view(B, T, nKvHeads, headDim)).transpose(1, 2);
            Tensor v = apply("v_proj", v_proj, x).view(B, T, nKvHeads, headDim).transpose(1, 2);

            Tensor[] rot = ModelingRope.applyWithCosSin(q, k, cos, sin);
            q = rot[0]; k = rot[1];

            // GQA repeat
            int group = nHeads / nKvHeads;
            if (group > 1) {
                k = repeat_interleave(k, group, new LongOptional(1L), new LongOptional());
                v = repeat_interleave(v, group, new LongOptional(1L), new LongOptional());
            }
            Tensor logits = matmul(q, k.transpose(-1, -2)).mul(new Scalar(1.0 / Math.sqrt(headDim)));
            Tensor mask = trilones(T, T, logits.device()).to(logits.scalar_type());
            logits = logits.mul(mask).masked_fill(mask.eq(new Scalar(0)), new Scalar(-1e9));
            Tensor attn = softmax(logits, -1).matmul(v);
            attn = attn.transpose(1, 2).reshape(B, T, nHeads * headDim);
            return apply("o_proj", o_proj, attn.mul(sigmoid(gate)));
        }
    }

    /** Gated DeltaNet linear attention layer (HF reference PyTorch implementation). */
    public static class Qwen3_5GatedDeltaNet extends Module {
        public final LinearImpl in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj;
        public final Tensor conv1d_weight, dt_bias, A_log;
        public final Qwen3_5RMSNormGated norm;
        private final int numKHeads, numVHeads, headKDim, headVDim, convKernel;
        private final String activation;

        public Qwen3_5GatedDeltaNet(Qwen3_5Config cfg) {
            super("GatedDeltaNet");
            this.numKHeads = cfg.linearNumKeyHeads();
            this.numVHeads = cfg.linearNumValueHeads();
            this.headKDim = cfg.linearKeyHeadDim();
            this.headVDim = cfg.linearValueHeadDim();
            this.convKernel = cfg.linearConvKernelDim();
            this.activation = cfg.base().hiddenActivation() == null ? "silu" : cfg.base().hiddenActivation();
            int keyDim = headKDim * numKHeads, valueDim = headVDim * numVHeads;
            int convDim = keyDim * 2 + valueDim;
            int H = cfg.hiddenSize();

            in_proj_qkv = register_module("in_proj_qkv",
                    new LinearImpl(new LinearOptions(H, convDim).bias(false)));
            in_proj_z = register_module("in_proj_z",
                    new LinearImpl(new LinearOptions(H, valueDim).bias(false)));
            in_proj_b = register_module("in_proj_b",
                    new LinearImpl(new LinearOptions(H, numVHeads).bias(false)));
            in_proj_a = register_module("in_proj_a",
                    new LinearImpl(new LinearOptions(H, numVHeads).bias(false)));
            out_proj = register_module("out_proj",
                    new LinearImpl(new LinearOptions(valueDim, H).bias(false)));
            norm = register_module("norm", new Qwen3_5RMSNormGated(headVDim, cfg.rmsNormEps()));

            Tensor cw = zeros(new long[]{convDim, 1, convKernel});
            register_parameter("conv1d_weight", cw, true);
            this.conv1d_weight = cw;
            Tensor dt = ones(numVHeads);
            register_parameter("dt_bias", dt, true);
            this.dt_bias = dt;
            Tensor al = zeros(numVHeads);
            register_parameter("A_log", al, true);
            this.A_log = al;
        }

        @Override
        public Tensor forward(Tensor hiddenStates) {
            long B = hiddenStates.size(0), T = hiddenStates.size(1);
            int keyDim = headKDim * numKHeads, valueDim = headVDim * numVHeads;
            int convDim = keyDim * 2 + valueDim;

            Tensor mixed = in_proj_qkv.forward(hiddenStates).transpose(1, 2); // [B, convDim, T]
            Tensor z = in_proj_z.forward(hiddenStates).reshape(B, T, numVHeads, headVDim);
            Tensor b = in_proj_b.forward(hiddenStates);
            Tensor a = in_proj_a.forward(hiddenStates);

            // Causal depthwise conv1d (kernel=convKernel, padding=convKernel-1), then silu
            long[] padWidth = new long[]{convKernel - 1, convKernel - 1};
            Tensor padded = pad(mixed, padWidth);
            Tensor acc = null;
            for (int k = 0; k < convKernel; k++) {
                Tensor tap = padded.slice(2, new LongOptional(k), new LongOptional(k + T), 1)
                        .mul(conv1d_weight.slice(2, new LongOptional(k), new LongOptional(k + 1), 1)
                                .reshape(1, convDim, 1));
                acc = (acc == null) ? tap : acc.add(tap);
            }
            Tensor activated = silu(acc);
            Tensor qkv = activated.transpose(1, 2).contiguous(); // [B, T, convDim]
            int qkDim = numKHeads * headKDim, vDim = numVHeads * headVDim;
            Tensor q = qkv.slice(-1, new LongOptional(0), new LongOptional(qkDim), 1)
                    .reshape(B, T, numKHeads, headKDim);
            Tensor k = qkv.slice(-1, new LongOptional(qkDim), new LongOptional(2 * qkDim), 1)
                    .reshape(B, T, numKHeads, headKDim);
            Tensor v = qkv.slice(-1, new LongOptional(2 * qkDim), new LongOptional(2 * qkDim + vDim), 1)
                    .reshape(B, T, numVHeads, headVDim);

            Tensor beta = sigmoid(b);
            Tensor g = exp(A_log.to(ScalarType.Float)).neg()
                    .mul(softplus(a.to(ScalarType.Float).add(dt_bias.to(ScalarType.Float))));

            Tensor out = torchChunkGatedDeltaRule(q, k, v, g, beta, headKDim, headVDim);
            Tensor normed = zeros(new long[]{B, T, numVHeads, headVDim}, out.options());
            for (int h = 0; h < numVHeads; h++) {
                Tensor oh = out.select(2, h); // [B,T,Dv]
                Tensor zh = z.select(2, h);   // [B,T,Dv]
                normed.select(2, h).copy_(norm.forward(oh, zh));
            }
            normed = normed.reshape(B, T, numVHeads * headVDim);
            return out_proj.forward(normed);
        }
    }

    /**
     * Exact PyTorch reference of {@code torch_chunk_gated_delta_rule} from HF 5.27.1
     * (chunk_size=64, fp32 state, l2norm(q,k), unitriangular UT solve).
     */
    private static String shape(Tensor t) {
        long[] d = new long[(int) t.dim()];
        for (int i = 0; i < d.length; i++) d[i] = t.size(i);
        return java.util.Arrays.toString(d);
    }

    private static Tensor torchChunkGatedDeltaRule(Tensor query, Tensor key, Tensor value,
                                                    Tensor g, Tensor beta,
                                                    int headKDim, int headVDim) {
        // Faithful 1:1 port of transformers 5.27.1 torch_chunk_gated_delta_rule
        // (use_qk_l2norm_in_kernel=True, chunk_size=64, fp32 state, unitriangular solve).
        // The tiny [B,H,C,64,64] recursion runs on CPU to avoid retaining ~7 GiB of
        // temporary CUDA autograd tensors across 24 layers on an 8 GB GPU.
        Tensor initial = query;
        Tensor q = query.transpose(1, 2).contiguous().to(ScalarType.Float); // [B,H,T,Dk]
        Tensor k = key.transpose(1, 2).contiguous().to(ScalarType.Float);
        Tensor v = value.transpose(1, 2).contiguous().to(ScalarType.Float); // [B,H,T,Dv]
        Tensor b = beta.transpose(1, 2).contiguous().to(ScalarType.Float);  // [B,H,T]
        Tensor gDecay = g.transpose(1, 2).contiguous().to(ScalarType.Float);
        long B = k.size(0), H = k.size(1), T = k.size(2);

        // FLA l2norm(q,k, dim=-1, eps=1e-6) + query head-dim scaling
        q = q.mul(rsqrt(q.mul(q).sum(new long[]{-1}, true, new ScalarTypeOptional()).add(new Scalar(1e-6))));
        k = k.mul(rsqrt(k.mul(k).sum(new long[]{-1}, true, new ScalarTypeOptional()).add(new Scalar(1e-6))));
        q = q.mul(new Scalar(1.0 / Math.sqrt(headKDim)));

        final int chunk = 64;
        int pad = (chunk - (int) (T % chunk)) % chunk;
        if (pad > 0) {
            long[] padSeq = new long[]{0, pad};
            long[] padLast = new long[]{0, 0, 0, pad, 0, 0};
            q = constant_pad_nd(q, padLast, new Scalar(0));
            k = constant_pad_nd(k, padLast, new Scalar(0));
            v = constant_pad_nd(v, padLast, new Scalar(0));
            b = pad(b, padSeq);
            gDecay = pad(gDecay, padSeq);
        }
        long total = T + pad;
        int numChunks = (int) (total / chunk);

        Tensor vBeta = v.mul(b.unsqueeze(-1)); // [B,H,total,Dv]
        Tensor kBeta = k.mul(b.unsqueeze(-1)); // [B,H,total,Dk]

        q = q.reshape(B, H, numChunks, chunk, headKDim);
        k = k.reshape(B, H, numChunks, chunk, headKDim);
        kBeta = kBeta.reshape(B, H, numChunks, chunk, headKDim);
        vBeta = vBeta.reshape(B, H, numChunks, chunk, headVDim);
        gDecay = gDecay.reshape(B, H, numChunks, chunk);

        Device dev = q.device();
        Device cpu = new Device(org.bytedeco.pytorch.global.torch.DeviceType.CPU);
        Tensor qD = q.cpu(), kD = k.cpu(), kBetaD = kBeta.cpu(), vBetaD = vBeta.cpu(), gDecayD = gDecay.cpu();
        org.bytedeco.pytorch.DeviceOptional devOptCpu = new org.bytedeco.pytorch.DeviceOptional(cpu);
        TensorOptions f32 = new TensorOptions(ScalarType.Float).device(devOptCpu);

        Tensor strictlyUpper = triu(ones(new long[]{chunk, chunk}, f32), 1).to(ScalarType.Bool);
        Tensor cumDecay = gDecayD.cumsum(-1); // [B,H,C,chunk]
        Tensor pairwiseDecay = cumDecay.unsqueeze(-1).sub(cumDecay.unsqueeze(-2))
                .masked_fill(strictlyUpper, new Scalar(Double.NEGATIVE_INFINITY)).exp();

        // Forward substitution for the unit-lower-triangular UT system.
        Tensor ut = kBetaD.matmul(kD.transpose(-1, -2)).mul(pairwiseDecay)
                .masked_fill(strictlyUpper, new Scalar(0));
        for (int i = 1; i < chunk; i++) {
            Tensor row = ut.select(-2, i).narrow(-1, 0, i);
            Tensor sub = ut.narrow(-2, 0, i).narrow(-1, 0, i);
            Tensor delta = zeros_like(ut);
            delta.select(-2, i).narrow(-1, 0, i).copy_(row.add(row.unsqueeze(-1).mul(sub).sum(-2)));
            ut = ut.sub(delta); // ut_system = -(strictly lower part) for forward substitution
        }
        ut = ut.add(eye(chunk, chunk, f32));
        // new_values = solve_triangular(ut, v_beta, upper=False, unitriangular=True)
        Tensor newValues = linalg_solve_triangular(ut, vBetaD, false, true, true);
        Tensor decayedKBeta = kBetaD.mul(cumDecay.exp().unsqueeze(-1));
        Tensor kCumDecay = linalg_solve_triangular(ut, decayedKBeta, false, true, true);

        Tensor intraAttn = qD.matmul(kD.transpose(-1, -2)).mul(pairwiseDecay);
        // Apply decay once rather than in each chunk
        qD = qD.mul(cumDecay.exp().unsqueeze(-1));
        kD = kD.mul(cumDecay.select(-1, chunk - 1).unsqueeze(-1).sub(cumDecay).exp().unsqueeze(-1));
        Tensor chunkDecay = cumDecay.select(-1, chunk - 1).exp();

        Tensor state = zeros(new long[]{B, H, headKDim, headVDim}, f32);
        Tensor coreOut = zeros_like(newValues);
        for (int i = 0; i < numChunks; i++) {
            Tensor vNew = newValues.select(2, i).sub(kCumDecay.select(2, i).matmul(state));
            Tensor inter = qD.select(2, i).mul(cumDecay.select(2, i).exp().unsqueeze(-1)).matmul(state);
            coreOut.select(2, i).copy_(inter.add(intraAttn.select(2, i).matmul(vNew)));
            state = state.mul(chunkDecay.select(2, i).unsqueeze(-1).unsqueeze(-1))
                    .add(kD.select(2, i).transpose(-1, -2).matmul(vNew));
        }
        return coreOut.reshape(B, H, total, headVDim)
                .slice(2, new LongOptional(0), new LongOptional(T), 1)
                .transpose(1, 2).contiguous().to(dev, initial.scalar_type());
    }

    public static class Qwen3_5DecoderLayer extends Module {
        public final Qwen3_5RMSNorm input_layernorm, post_attention_layernorm;
        public final Qwen3_5MLP mlp;
        public final Qwen3_5Attention self_attn;    // full_attention layers only
        public final Qwen3_5GatedDeltaNet linear_attn; // linear_attention layers only
        private final LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();
        private final boolean adaptersEnabled = true;

        public Qwen3_5DecoderLayer(Qwen3_5Config cfg, int idx, String blockType) {
            super("DecoderLayer" + idx);
            boolean zeroCentered = false;
            input_layernorm = register_module("input_layernorm",
                    new Qwen3_5RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            post_attention_layernorm = register_module("post_attention_layernorm",
                    new Qwen3_5RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            mlp = register_module("mlp", new Qwen3_5MLP(cfg, zeroCentered));
            if ("full_attention".equals(blockType)) {
                self_attn = register_module("self_attn", new Qwen3_5Attention(cfg));
                linear_attn = null;
            } else {
                self_attn = null;
                linear_attn = register_module("linear_attn", new Qwen3_5GatedDeltaNet(cfg));
            }
        }

        public LoraLinear attachLora(String leaf, LinearImpl base, LoraConfig cfg) {
            if (self_attn == null) return null;
            LoraLinear a = self_attn.attachLora(leaf, base, cfg);
            loraAdapters.put(leaf, a);
            return a;
        }

        @Override
        public Tensor forward(Tensor x) {
            return forward(x, (Tensor) null, (Tensor) null);
        }

        public Tensor forward(Tensor x, Tensor cos, Tensor sin) {
            Tensor h = input_layernorm.forward(x);
            Tensor attnOut;
            if (self_attn != null) {
                attnOut = self_attn.forward(h, cos, sin);
            } else {
                attnOut = linear_attn.forward(h);
            }
            x = x.add(attnOut);
            return x.add(mlp.forward(post_attention_layernorm.forward(x)));
        }
    }

    /** Partial-rotation mRoPE cos/sin matching HF Qwen3_5TextRotaryEmbedding. */
    private static Tensor[] partialRopeCosSin(long T, long headDim, double theta,
                                               double partialFactor, int[] mropeSection,
                                               Device dev, ScalarType dtype) {
        // HF computes inv_freq over head_dim*partial_rotary_factor = 64 => emb after cat(freqs,freqs) = 128 dims;
        // Qwen3_5Attention applies partial rotation ONLY on the first 128 dims, leaving the last 128 unrotated.
        long rotDim = Math.max(2, (long) (headDim * partialFactor));
        if (rotDim % 2 != 0) rotDim--;
        long half = rotDim / 2;
        Tensor idx = arange(new Scalar(0L), new Scalar(half), new Scalar(1L),
                new TensorOptions(ScalarType.Float));
        TensorOptions f32Dev = new TensorOptions(ScalarType.Float).device(new org.bytedeco.pytorch.DeviceOptional(dev));
        Tensor invFreq = exp(idx.mul(new Scalar(2.0)).div(new Scalar((double) rotDim))
                .neg().mul(new Scalar(Math.log(theta)))).to(dev, ScalarType.Float);
        Tensor pos = arange(new Scalar(0L), new Scalar(T), new Scalar(1L), f32Dev);
        Tensor freqs = pos.unsqueeze(1).mul(invFreq.unsqueeze(0)); // [T, half]
        int[] sec = (mropeSection != null && mropeSection.length == 3) ? mropeSection : new int[]{11, 11, 10};
        int totalSec = sec[0] + sec[1] + sec[2];
        int base = (int) half / Math.max(1, totalSec);
        int[] axisSizes = {sec[0] * base, sec[1] * base, sec[2] * base};
        Tensor freqThw = freqs.clone();
        int off = axisSizes[0];
        for (int axis = 1; axis <= 2; axis++) {
            int len = axisSizes[axis];
            for (int j = 0; j < len; j++) {
                if (off + j < half) freqThw.slice(1, new LongOptional(off + j), new LongOptional(off + j + 1), 1)
                        .copy_(freqs.slice(1, new LongOptional(off + j), new LongOptional(off + j + 1), 1));
            }
            off += len;
        }
        Tensor emb = cat(new TensorVector(freqThw, freqThw), 1); // [T, rotDim] duplicated
        // pad to full headDim: cos=1, sin=0 on the non-rotated tail (matches unrotated q/k dims)
        if (headDim > emb.size(1)) {
            emb = pad(emb, new long[]{0, headDim - emb.size(1)});
        }
        Tensor cosMask = cat(new TensorVector(
                ones(new long[]{1, emb.size(1)}, f32Dev),
                zeros(new long[]{1, headDim - emb.size(1)}, f32Dev)), 1);
        Tensor sinMask = cat(new TensorVector(
                zeros(new long[]{1, emb.size(1)}, f32Dev),
                zeros(new long[]{1, headDim - emb.size(1)}, f32Dev)), 1);
        Tensor cos = emb.cos().mul(cosMask).to(dtype).unsqueeze(0).unsqueeze(0);
        Tensor sin = emb.sin().mul(sinMask).to(dtype).unsqueeze(0).unsqueeze(0);

        return new Tensor[]{cos, sin};
    }

    private static Tensor trilones(long n, long m, Device dev) {
        return tril(ones(new long[]{n, m}, new TensorOptions(ScalarType.Float)
                .device(new org.bytedeco.pytorch.DeviceOptional(dev))), 0);
    }

    private static Tensor l2norm(Tensor x, int dim, double eps) {
        return x.mul(rsqrt(x.pow(new Scalar(2.0)).mean(new long[]{dim}, true, new ScalarTypeOptional())
                .add(new Scalar(eps))));
    }
}
