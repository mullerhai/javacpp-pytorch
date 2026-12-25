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
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.LoraLinear;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.generation.Generator;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.cross_entropy;
import static org.bytedeco.pytorch.global.torch.silu;

/**
 * Llama / Mistral-style causal LM with HF-identical parameter names
 * (same layout as Qwen2 but q/k/v without bias).
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class LlamaForCausalLM extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final PretrainedConfig config;
    private final LlamaModel model;
    private final LinearImpl lm_head;
    /** LoRA adapters attached via {@link #attachLora(String, LoraConfig)}. */
    private final java.util.LinkedHashMap<String, LoraLinear> loraAdapters =
            new java.util.LinkedHashMap<>();

    public LlamaForCausalLM(PretrainedConfig config) {
        super("LlamaForCausalLM");
        this.config = Objects.requireNonNull(config, "config");
        this.model = register_module("model", new LlamaModel(config));
        this.lm_head = register_module("lm_head",
                new LinearImpl(new LinearOptions(config.hiddenSize(), config.vocabSize()).bias(false)));
        if (config.tieWordEmbeddings()) {
            try {
                Tensor dest = lm_head.weight();
                Tensor src = model.embed_tokens.weight();
                if (dest.scalar_type().intern() == src.scalar_type().intern()) {
                    lm_head.weight().set_(model.embed_tokens.weight());
                } else {
                    // dtype mismatch: copy data instead of sharing storage
                    lm_head.weight().copy_(model.embed_tokens.weight());
                }
            } catch (Throwable ignored) {}
        }
    }

    public static LlamaForCausalLM fromConfig(PretrainedConfig config) {
        return new LlamaForCausalLM(config);
    }

    public PretrainedConfig config() {
        return config;
    }

    @Override
    public Tensor forward(Tensor inputIds) {
        return lm_head.forward(model.forward(inputIds));
    }

    /**
     * Cache-aware causal LM forward for incremental decode serving.
     *
     * <p><b>Note:</b> This path does <b>not</b> apply LoRA adapters. It is intended
     * for production inference where the LoRA weights have been merged
     * ({@link LoraLinear#merge()}) or where no LoRA is active. Do not call this
     * method when unmerged LoRA adapters are attached — the result will be incorrect.
     *
     * @param inputIds       [B,T] token ids
     * @param positionOffset RoPE start position
     * @param pastKs         [numLayers] past K
     * @param pastVs         [numLayers] past V
     * @return logits + per-layer new K/V
     */
    public CachedForwardResult forwardCached(Tensor inputIds, long positionOffset,
                                              Tensor[] pastKs, Tensor[] pastVs) {
        if (!loraAdapters.isEmpty()) {
            throw new IllegalStateException(
                    "forwardCached() cannot be used when unmerged LoRA adapters are active. "
                    + "Call LoraLinear.merge() on all adapters before using this path, "
                    + "or use forward(Tensor) instead.");
        }
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        long T = ids.size(1);
        if (positionOffset + T > config.maxPositionEmbeddings()) {
            throw new IllegalArgumentException("Sequence length " + (positionOffset + T)
                    + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
        }
        Tensor x = model.embed_tokens.forward(ids);
        CachedForwardResult result = model.forwardCached(x, positionOffset, pastKs, pastVs);
        Tensor logits = lm_head.forward(result.hidden());
        return new CachedForwardResult(logits, result.newKs, result.newVs);
    }

    /**
     * Batched forward for multi-sequence serving.
     *
     * <p>Implemented by running the single-sequence {@link #forwardCached} path
     * once per row and re-assembling the results (see
     * {@link BatchedForwardSupport}). Numerically identical to the sequential
     * runner; the batched path is purely a serving-throughput optimisation.</p>
     *
     * @param inputIds   [B,T] token ids
     * @param rowOffsets per-sequence cached-token counts, length B
     * @param pastKs     [numLayers] past K, may be null
     * @param pastVs     [numLayers] past V, may be null
     * @return logits + per-layer new K/V
     */
    public CachedForwardResult forwardBatched(Tensor inputIds, long[] rowOffsets,
                                              Tensor[] pastKs, Tensor[] pastVs) {
        if (!loraAdapters.isEmpty()) {
            throw new IllegalStateException(
                    "forwardBatched() cannot be used when unmerged LoRA adapters are active. "
                    + "Call LoraLinear.merge() on all adapters before using this path, "
                    + "or use forward(Tensor) instead.");
        }
        final long[] offsets = rowOffsets;
        return BatchedForwardSupport.run(inputIds, offsets, pastKs, pastVs,
                (rowIds, positionOffset, rowPastKs, rowPastVs) ->
                        forwardCached(rowIds, positionOffset, rowPastKs, rowPastVs));
    }

    public Tensor loss(Tensor inputIds) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        Tensor logits = forward(ids);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(logits.size(1) - 1), 1)
                .contiguous();
        Tensor shiftLabels = ids.slice(1, new LongOptional(1), new LongOptional(ids.size(1)), 1)
                .contiguous();
        long V = logits.size(2);
        return cross_entropy(shiftLogits.reshape(-1, V), shiftLabels.reshape(-1));
    }

    /** View of all LoRA adapters attached to this model. */
    public java.util.Map<String, LoraLinear> loraAdapters() {
        return java.util.Collections.unmodifiableMap(loraAdapters);
    }

    /** True if any LoRA adapters have been attached. */
    public boolean hasLoraAdapters() {
        return !loraAdapters.isEmpty();
    }

    public int[] generate(int[] promptIds, int maxNewTokens) {
        return generate(promptIds, GenerationConfig.builder().maxNewTokens(maxNewTokens).build());
    }

    public int[] generate(int[] promptIds, GenerationConfig gen) {
        GenerationConfig g = gen == null ? GenerationConfig.greedy() : gen;
        if (g.eosTokenIds.isEmpty()) {
            g = g.toBuilder().eosTokenId(config.eosTokenId()).build();
        }
        return Generator.generate(this, promptIds, g, config.maxPositionEmbeddings());
    }

    public LlamaModel model() { return model; }
    public LinearImpl lmHead() { return lm_head; }

    /**
     * 声明本模型使用的 KV cache 几何（K/V 的 head 数）。
     *
     * <p>传 {@code cfg.numKeyValueHeads()} 可启用 MPS 原生 GQA，
     * 消除每层每步的 {@code repeatKv} 物化拷贝（数值逐位相同）。</p>
     *
     * @param heads KV cache 中 K/V 的 head 数
     */
    public void setKvCacheHeads(int heads) {
        for (LlamaDecoderLayer layer : model.layers) {
            layer.self_attn.setKvCacheHeads(heads);
        }
    }

    /** Re-tie lm_head ← embed_tokens after weight load (dtype-aware). */
    public boolean retieWordEmbeddings() {
        if (!config.tieWordEmbeddings() || lm_head == null || model == null) return false;
        try {
            Tensor dest = lm_head.weight();
            Tensor src = model.embed_tokens.weight();
            if (dest == null || src == null || !dest.defined() || !src.defined()) return false;
            try { dest.requires_grad_(false); } catch (Throwable ignored) {}
            try { src.requires_grad_(false); } catch (Throwable ignored) {}
            if (dest.scalar_type().intern() == src.scalar_type().intern()) {
                dest.set_(src);
            } else {
                dest.copy_(src);
            }
            return true;
        } catch (Throwable t) {
            try {
                lm_head.weight().copy_(model.embed_tokens.weight());
                return true;
            } catch (Throwable t2) {
                return false;
            }
        }
    }

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class LlamaModel extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final EmbeddingImpl embed_tokens;
        public final List<LlamaDecoderLayer> layers = new ArrayList<>();
        public final RMSNorm norm;
        private final PretrainedConfig config;

        public LlamaModel(PretrainedConfig config) {
            super("LlamaModel");
            this.config = config;
            this.embed_tokens = register_module("embed_tokens",
                    new EmbeddingImpl(config.vocabSize(), config.hiddenSize()));
            for (int i = 0; i < config.numHiddenLayers(); i++) {
                layers.add(register_module("layers/" + i, new LlamaDecoderLayer(config, i)));
            }
            this.norm = register_module("norm", new RMSNorm(config.hiddenSize(), config.rmsNormEps()));
        }

        @Override
        public Tensor forward(Tensor inputIds) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            long T = ids.size(1);
            if (T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + T
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
            Tensor x = embed_tokens.forward(ids);
            for (LlamaDecoderLayer layer : layers) {
                x = layer.forward(x);
            }
            return norm.forward(x);
        }

        /** Cache-aware model forward. All layers share the same positionOffset. */
        public CachedForwardResult forwardCached(Tensor x, long positionOffset,
                                                  Tensor[] pastKs, Tensor[] pastVs) {
            Tensor[] newKs = new Tensor[config.numHiddenLayers()];
            Tensor[] newVs = new Tensor[config.numHiddenLayers()];
            for (int i = 0; i < layers.size(); i++) {
                Tensor[] out = layers.get(i).forwardCached(x, positionOffset,
                        pastKs != null ? pastKs[i] : null,
                        pastVs != null ? pastVs[i] : null);
                x = out[0];
                newKs[i] = out[1];
                newVs[i] = out[2];
            }
            x = norm.forward(x);
            return new CachedForwardResult(x, newKs, newVs);
        }
    }

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class LlamaDecoderLayer extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final RMSNorm input_layernorm;
        public final ModelingAttention self_attn;
        public final RMSNorm post_attention_layernorm;
        public final ModelingMlp.SwiGLU mlp;
        /** Per-name LoRA adapters for this layer. Updated by LlamaForCausalLM.attachLora. */
        private final java.util.LinkedHashMap<String, LoraLinear> loraAdapters =
                new java.util.LinkedHashMap<>();

        public LlamaDecoderLayer(PretrainedConfig cfg, int layerIdx) {
            super("LlamaDecoderLayer" + layerIdx);
            this.input_layernorm = register_module("input_layernorm",
                    new RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            // Llama: no qkv bias
            this.self_attn = register_module("self_attn",
                    new ModelingAttention(cfg.hiddenSize(), cfg.numAttentionHeads(),
                            cfg.numKeyValueHeads(), cfg.headDim(), cfg.ropeTheta(), true, false, false, cfg.rmsNormEps()));
            this.post_attention_layernorm = register_module("post_attention_layernorm",
                    new RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            this.mlp = register_module("mlp",
                    new ModelingMlp.SwiGLU(cfg.hiddenSize(), cfg.intermediateSize()));
        }

        @Override
        public Tensor forward(Tensor x) {
            Tensor h = input_layernorm.forward(x);
            long B = h.size(0);
            long T = h.size(1);
            int nHeads = self_attn.nHeads();
            int nKv = self_attn.nKvHeads();
            int hd = self_attn.headDim();
            // LoRA-aware Q/K/V: LoraLinear.forward already does base(x)+Δ; view to 4-D
            // so attendFromQKV matches ModelingAttention's [B,T,H,D] contract.
            Tensor q = applyProj(self_attn.q_proj, "q_proj", h).view(B, T, nHeads, hd);
            Tensor k = applyProj(self_attn.k_proj, "k_proj", h).view(B, T, nKv, hd);
            Tensor v = applyProj(self_attn.v_proj, "v_proj", h).view(B, T, nKv, hd);
            Tensor attnInner = self_attn.attendFromQKV(q, k, v); // [B,T,nHeads*headDim], no o_proj
            Tensor o = applyProj(self_attn.o_proj, "o_proj", attnInner);
            x = x.add(o);
            Tensor mh = post_attention_layernorm.forward(x);
            Tensor gate = applyProj(mlp.gate_proj, "gate_proj", mh);
            Tensor up   = applyProj(mlp.up_proj,   "up_proj",   mh);
            Tensor hidden = silu(gate).mul(up);
            Tensor down = applyProj(mlp.down_proj, "down_proj", hidden);
            return x.add(down);
        }

        /**
         * Apply a projection with optional LoRA overlay.
         *
         * <p>{@link LoraLinear#forward} is {@code base(x)+scale·(x Aᵀ Bᵀ)} (or just
         * {@code base(x)} when merged). Call it <em>instead of</em> {@code base.forward},
         * never add the two — that would double-count W.
         */
        private Tensor applyProj(LinearImpl base, String targetKey, Tensor input) {
            LoraLinear lora = loraAdapters.get(targetKey);
            if (lora != null) {
                return lora.forward(input);
            }
            return base.forward(input);
        }

        /**
         * Attach a LoRA adapter to this layer. {@code name} should be one of
         * {@code q_proj}, {@code k_proj}, {@code v_proj}, {@code o_proj},
         * {@code gate_proj}, {@code up_proj}, or {@code down_proj}.
         * Returns the adapter, or {@code null} if {@code name} is not a known target.
         */
        public LoraLinear attachLora(String name, LoraConfig cfg) {
            if (name == null || cfg == null) return null;
            LinearImpl base = null;
            switch (name) {
                case "q_proj":  base = self_attn.q_proj; break;
                case "k_proj":  base = self_attn.k_proj; break;
                case "v_proj":  base = self_attn.v_proj; break;
                case "o_proj":  base = self_attn.o_proj; break;
                case "gate_proj": base = mlp.gate_proj; break;
                case "up_proj":  base = mlp.up_proj; break;
                case "down_proj": base = mlp.down_proj; break;
                default: return null;
            }
            LoraLinear adapter = LoraLinear.borrowBase(base, cfg);
            loraAdapters.put(name, adapter);
            return adapter;
        }

        public java.util.Map<String, LoraLinear> loraAdapters() {
            return java.util.Collections.unmodifiableMap(loraAdapters);
        }

        /**
         * Cache-aware layer forward for inference serving.
         *
         * <p>Note: this method does <b>not</b> apply LoRA adapters. It is used
         * exclusively for KV-cache decode paths where LoRA overhead is undesirable.
         * For training (and for correct LoRA inference) use {@link #forward(Tensor)}.
         */
        public Tensor[] forwardCached(Tensor x, long positionOffset, Tensor pastK, Tensor pastV) {
            Tensor h = input_layernorm.forward(x);
            Tensor[] attOut = self_attn.forwardCached(h, positionOffset, pastK, pastV);
            Tensor out = x.add(attOut[0]);
            out = out.add(mlp.forward(post_attention_layernorm.forward(out)));
            return new Tensor[]{out, attOut[1], attOut[2]};
        }
    }

    // ---------------------------------------------------------------------
    // PEFT integration: attachLora, quantizableLinears, namedLinears
    // ---------------------------------------------------------------------

    /** Returns all named Linear children matching the HF prefix structure. */
    public java.util.LinkedHashMap<String, LinearImpl> namedLinears() {
        java.util.LinkedHashMap<String, LinearImpl> m = new java.util.LinkedHashMap<>();
        for (int i = 0; i < model.layers.size(); i++) {
            LlamaDecoderLayer layer = model.layers.get(i);
            String p = "model.layers." + i;
            m.put(p + ".self_attn.q_proj", layer.self_attn.q_proj);
            m.put(p + ".self_attn.k_proj", layer.self_attn.k_proj);
            m.put(p + ".self_attn.v_proj", layer.self_attn.v_proj);
            m.put(p + ".self_attn.o_proj", layer.self_attn.o_proj);
            m.put(p + ".mlp.gate_proj", layer.mlp.gate_proj);
            m.put(p + ".mlp.up_proj", layer.mlp.up_proj);
            m.put(p + ".mlp.down_proj", layer.mlp.down_proj);
        }
        return m;
    }

    /** Returns all named Linear children excluding lm_head (for QLoRA). */
    public java.util.LinkedHashMap<String, LinearImpl> quantizableLinears() {
        return namedLinears();
    }

    /**
     * Attach a LoRA adapter to every Q/K/V/O projection and every MLP projection
     * in every decoder layer. After calling this method, the LoRA ΔW contributions
     * are applied during forward passes via the layer-level adapter dispatch.
     *
     * <p>The adapters are attached to the following targets per layer:
     * {@code q_proj}, {@code k_proj}, {@code v_proj}, {@code o_proj},
     * {@code gate_proj}, {@code up_proj}, {@code down_proj}.
     *
     * <p>After attaching, call {@link #freezeBaseModelParameters()} to freeze all
     * base-model weights so that only the LoRA A/B matrices remain trainable.
     *
     * @param config the LoRA configuration (rank, alpha, dropout, target modules)
     * @return the list of adapters created, one per (layer, target) pair
     */
    public java.util.List<LoraLinear> attachLora(LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        java.util.List<LoraLinear> adapters = new java.util.ArrayList<>();
        java.util.Map<String, LinearImpl> named = namedLinears();
        int layerIndex = 0;
        for (int i = 0; i < model.layers.size(); i++) {
            layerIndex = i;
            LlamaDecoderLayer layer = model.layers.get(i);
            for (java.util.Map.Entry<String, LinearImpl> e : named.entrySet()) {
                String fullName = e.getKey();
                if (org.bytedeco.pytorch.llm.peft.PeftModelHelper.parseLayerIndex(fullName) != i) continue;
                if (config.isExcluded(fullName) || config.isExcluded(org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName))) {
                    continue;
                }
                if (!config.shouldTransformLayer(fullName, layerIndex)) continue;
                boolean hit = config.isAllLinear()
                        || org.bytedeco.pytorch.llm.peft.PeftModelHelper.matchesTarget(fullName, config);
                if (!hit) continue;
                String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName);
                LoraLinear adapter = layer.attachLora(leaf, config);
                if (adapter != null) {
                    loraAdapters.put(fullName, adapter);
                    adapters.add(adapter);
                }
            }
        }
        return adapters;
    }

    /**
     * Attach a single LoRA adapter to a named linear layer. Returns null if
     * {@code name} is not found.
     *
     * <p>The same {@link LoraLinear} instance is stored on the decoder layer
     * (so {@code forward} sees it) and in {@link #loraAdapters()} (so PEFT
     * save/load tracks the live tensors). Do not construct a second wrapper.
     */
    public LoraLinear attachLora(String name, LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        Objects.requireNonNull(name, "name");
        LinearImpl lin = namedLinears().get(name);
        if (lin == null) return null;
        ParsedLayerName parsed = parseLayerLinearName(name);
        if (parsed != null && parsed.layerIdx >= 0 && parsed.layerIdx < model.layers.size()) {
            LoraLinear adapter = model.layers.get(parsed.layerIdx).attachLora(parsed.leaf, config);
            if (adapter != null) {
                loraAdapters.put(name, adapter);
            }
            return adapter;
        }
        LoraLinear adapter = LoraLinear.borrowBase(lin, config);
        loraAdapters.put(name, adapter);
        return adapter;
    }

    /**
     * {@code model.layers.{i}.self_attn.{q|k|v|o}_proj} or
     * {@code model.layers.{i}.mlp.{gate|up|down}_proj}.
     */
    static ParsedLayerName parseLayerLinearName(String name) {
        if (name == null || !name.startsWith("model.layers.")) return null;
        String after = name.substring("model.layers.".length());
        int dot = after.indexOf('.');
        if (dot <= 0) return null;
        int layerIdx;
        try {
            layerIdx = Integer.parseInt(after.substring(0, dot));
        } catch (NumberFormatException e) {
            return null;
        }
        String rest = after.substring(dot + 1);
        String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(rest);
        return new ParsedLayerName(layerIdx, leaf);
    }

    static final class ParsedLayerName {
        final int layerIdx;
        final String leaf;
        ParsedLayerName(int layerIdx, String leaf) {
            this.layerIdx = layerIdx;
            this.leaf = leaf;
        }
    }

    /**
     * Freeze all base-model parameters so that only LoRA adapter parameters
     * remain trainable.
     *
     * <p>This is the standard QLoRA preparation step: after attaching LoRA adapters
     * via {@link #attachLora(LoraConfig)}, call this to freeze every base-model
     * parameter returned by {@link #parameters()}. Because LoRA adapters created with
     * {@link LoraLinear#borrowBase} are not registered as children of this module,
     * their A/B weight matrices are <b>not</b> traversed by {@link #parameters()}
     * and therefore remain trainable.
     *
     * <p>Calling this method is equivalent to the Python idiom:
     * <pre>
     *   for name, param in model.named_parameters():
     *       if 'lora_' not in name:
     *           param.requires_grad = False
     * </pre>
     *
     * @see #attachLora(LoraConfig)
     * @see #attachLora(String, LoraConfig)
     */
    public void freezeBaseModelParameters() {
        TensorVector params = parameters();
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            if (p != null && p.defined()) p.set_requires_grad(false);
        }
    }

    /**
     * @deprecated Use {@link #freezeBaseModelParameters()} instead.
     *             This method name is misleading: it does not enable PyTorch
     *             activation checkpointing (which requires
     *             {@code torch.utils.checkpoint}) but freezes base-model parameters.
     */
    @Deprecated
    public void enable_gradient_checkpointing() {
        freezeBaseModelParameters();
    }

    /**
     * Override ugly Module#toString for cleaner logging.
     */
    @Override
    public String toString() {
        return "LlamaForCausalLM(config=" + config
                + ", layers=" + model.layers.size()
                + ", hidden=" + config.hiddenSize() + ")";
    }
}
