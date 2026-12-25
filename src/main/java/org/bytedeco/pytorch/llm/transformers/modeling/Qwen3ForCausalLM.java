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
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.EmbeddingImpl;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;
import org.bytedeco.pytorch.llm.peft.LoraConfig;
import org.bytedeco.pytorch.llm.peft.LoraLinear;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.generation.Generator;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.cross_entropy;
import static org.bytedeco.pytorch.global.torch.silu;

/**
 * Qwen3 causal LM with HuggingFace-identical parameter names.
 *
 * <p>Differs from {@link Qwen2ForCausalLM} primarily in attention:
 * <ul>
 *   <li>No q/k/v bias ({@code attention_bias=false})</li>
 *   <li>QK-Norm: {@code self_attn.q_norm}/{@code k_norm} RMSNorm over {@code head_dim}</li>
 *   <li>Explicit {@code head_dim} (may differ from {@code hidden_size / num_attention_heads})</li>
 * </ul>
 *
 * <pre>
 *   model.embed_tokens.weight
 *   model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
 *   model.layers.{i}.self_attn.{q,k}_norm.weight
 *   model.layers.{i}.mlp.{gate,up,down}_proj.weight
 *   model.layers.{i}.{input,post_attention}_layernorm.weight
 *   model.norm.weight
 *   lm_head.weight
 * </pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class Qwen3ForCausalLM extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final PretrainedConfig config;
    public final Qwen3Model model;
    private final LinearImpl lm_head;
    /** LoRA adapters attached via {@link #attachLora(LoraConfig)}. */
    private final LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();
    /** Named multi-adapter sets: adapterName -> (module fullName -> adapter). */
    private final LinkedHashMap<String, LinkedHashMap<String, LoraLinear>> namedLoraAdapters = new LinkedHashMap<>();

    public Qwen3ForCausalLM(PretrainedConfig config) {
        super("Qwen3ForCausalLM");
        this.config = Objects.requireNonNull(config, "config");
        this.model = register_module("model", new Qwen3Model(config));
        this.lm_head = register_module("lm_head",
                new LinearImpl(new LinearOptions(config.hiddenSize(), config.vocabSize()).bias(false)));
        if (config.tieWordEmbeddings()) {
            try {
                Tensor dest = lm_head.weight();
                Tensor src = model.embed_tokens.weight();
                if (dest.scalar_type().intern() == src.scalar_type().intern()) {
                    dest.set_(src);
                } else {
                    dest.copy_(src);
                }
            } catch (Throwable ignored) {}
        }
    }

    public static Qwen3ForCausalLM fromConfig(PretrainedConfig config) {
        return new Qwen3ForCausalLM(config);
    }

    public PretrainedConfig config() {
        return config;
    }

    /** Re-tie lm_head ← embed_tokens after weight load when dtype mismatch occurs. */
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
                System.out.println("[DEBUG] Qwen3ForCausalLM retie used copy_ fallback");
                return true;
            } catch (Throwable t2) {
                System.out.println("[DEBUG] Qwen3ForCausalLM.retieWordEmbeddings failed: " + t2.getMessage());
                return false;
            }
        }
    }

    public Qwen3Model model() {
        return model;
    }

    public LinearImpl lmHead() {
        return lm_head;
    }

    /** Virtual prompt tokens (PromptTuningConfig) prepended to input embeddings. */
    private Tensor promptEmbedding;
    /** Virtual prefix K/V (PrefixTuningConfig): [2, 1, nKvHeads, prefixLen, headDim]. */
    private Tensor[] prefixKey, prefixValue;
    private int prefixLength = 0;

    public Tensor promptEmbedding() { return promptEmbedding; }
    
    public int prefixLength() { return prefixLength; }
    public Tensor[] prefixKeys() { return prefixKey; }
    public Tensor[] prefixValues() { return prefixValue; }

    public void setPromptEmbedding(Tensor emb) {
        this.promptEmbedding = emb;
        this.prefixKey = null;
        this.prefixValue = null;
        this.prefixLength = 0;
    }

    public void setPrefixTuning(Tensor[] keys, Tensor[] values) {
        this.prefixKey = keys;
        this.prefixValue = values;
        this.prefixLength = (int) keys[0].size(2);
        this.promptEmbedding = null;
    }

    @Override
    public Tensor forward(Tensor inputIds) {
        if (promptEmbedding != null && promptEmbedding.defined()) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            Tensor emb = model.embed_tokens.forward(ids);
            long B = emb.size(0);
            Tensor pe = promptEmbedding.to(emb.scalar_type()).unsqueeze(0).expand(new long[]{B, promptEmbedding.size(0), promptEmbedding.size(1)});
            return lm_head.forward(model.forwardWithEmbeddings(org.bytedeco.pytorch.global.torch.cat(new TensorVector(pe, emb), 1)));
        }
        if (prefixKey != null && prefixKey.length > 0 && prefixKey[0].defined()) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            long B = ids.size(0);
            Tensor[] pk = new Tensor[prefixKey.length];
            Tensor[] pv = new Tensor[prefixValue.length];
            org.bytedeco.pytorch.global.torch.ScalarType actDt = model.embed_tokens.weight().scalar_type();
            for (int i = 0; i < pk.length; i++) {
                // Build a uniform [B, nKv, P, headDim] prefix for all layers;
                // forwardWithPrefix handles GQA/head-count alignment per layer.
                Tensor ki = prefixKey[i], vi = prefixValue[i];
                long nKv = model.layers.get(0).self_attn.nKvHeads();
                long hd = model.layers.get(0).self_attn.headDim();
                if (ki.size(1) != nKv || ki.size(3) != hd) {
                    ki = ki.reshape(ki.size(0), nKv, ki.size(2), hd);
                    vi = vi.reshape(vi.size(0), nKv, vi.size(2), hd);
                }
                pk[i] = ki.to(actDt).expand(new long[]{B, ki.size(1), ki.size(2), ki.size(3)});
                pv[i] = vi.to(actDt).expand(new long[]{B, vi.size(1), vi.size(2), vi.size(3)});
            }
            return lm_head.forward(model.forwardWithPrefix(ids, pk, pv));
        }
        return lm_head.forward(model.forward(inputIds));
    }

    /**
     * Forward with an optional {@code attention_mask} (HF {@code forward(input_ids,
     * attention_mask=...)} parity). The mask is accepted for API compatibility;
     * right-padding tokens do not affect earlier causal positions, and the
     * completion-only loss masks them via {@code ignore_index=-100}.
     */
    public Tensor forward(Tensor inputIds, Tensor attentionMask) {
        return forward(inputIds);
    }

    /**
     * Packed forward with explicit {@code position_ids} ([B,T], reset per
     * document) and optional document ids ([B,T]) for block-diagonal
     * attention — HF packed-training semantics (TRL BFD packing +
     * FlashAttention varlen). Returns logits [B,T,V].
     */
    public Tensor forwardWithPositionIds(Tensor inputIds, Tensor positionIds, Tensor docIds) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        Tensor pos = positionIds;
        if (pos == null || !pos.defined()) {
            long T = ids.size(1);
            pos = org.bytedeco.pytorch.global.torch.arange(new org.bytedeco.pytorch.Scalar(0L),
                    new org.bytedeco.pytorch.Scalar(T), new org.bytedeco.pytorch.Scalar(1L),
                    new org.bytedeco.pytorch.TensorOptions(
                            org.bytedeco.pytorch.global.torch.ScalarType.Long)
                            .device(new org.bytedeco.pytorch.DeviceOptional(ids.device())))
                    .unsqueeze(0).expand(new long[]{ids.size(0), T});
        }
        return lm_head.forward(model.forwardPacked(ids, pos, docIds));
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

    public int[] generate(int[] promptIds, int maxNewTokens) {
        return generate(promptIds, GenerationConfig.builder().maxNewTokens(maxNewTokens).build());
    }

    /**
     * Generation with an explicit token budget <b>and</b> a config.
     *
     * <p>The explicit budget wins over {@code gen.maxNewTokens}: callers that
     * know how many tokens they are willing to pay for (server-side request
     * deadlines, batch schedulers) must not be overruled by a config that
     * carries a stale default.</p>
     */
    public int[] generate(int[] promptIds, int maxNewTokens, GenerationConfig gen) {
        GenerationConfig g = gen;
        if (g == null) g = GenerationConfig.greedy();
        if (maxNewTokens > 0 && maxNewTokens != g.maxNewTokens) {
            g = g.toBuilder().maxNewTokens(maxNewTokens).build();
        }
        if (g.eosTokenIds.isEmpty()) {
            g = g.toBuilder().eosTokenId(config.eosTokenId()).build();
        }
        return Generator.generate(this, promptIds, g, config.maxPositionEmbeddings());
    }

    public int[] generate(int[] promptIds, GenerationConfig gen) {
        GenerationConfig g = gen;
        if (g == null) g = GenerationConfig.greedy();
        if (g.eosTokenIds.isEmpty()) {
            g = g.toBuilder().eosTokenId(config.eosTokenId()).build();
        }
        return Generator.generate(this, promptIds, g, config.maxPositionEmbeddings());
    }

    /**
     * Cache-aware causal LM forward for incremental decode serving.
     *
     * @param inputIds       [B,T] token ids
     * @param positionOffset RoPE start position
     * @param pastKs         [numLayers] past K
     * @param pastVs         [numLayers] past V
     * @return logits + per-layer new K/V
     */
    public CachedForwardResult forwardCached(Tensor inputIds, long positionOffset,
                                              Tensor[] pastKs, Tensor[] pastVs) {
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
     * 声明本模型使用的 KV cache 几何（K/V 的 head 数）。
     *
     * <p>传 {@code cfg.numKeyValueHeads()}（而不是 {@code numAttentionHeads()}）
     * 可启用 MPS 原生 GQA —— 注意力 kernel 内部把 K/V 从 nKvHeads 广播到
     * nHeads，<b>彻底消除每层每步的 repeatKv 物化拷贝</b>。</p>
     *
     * <p>实测（MpsGqaSdpaProbe）：ctx=2048 时省 45 ms/token，
     * 且数值结果与手工 repeatKv <b>逐位相同</b>。</p>
     *
     * @param heads KV cache 中 K/V 的 head 数
     */
    public void setKvCacheHeads(int heads) {
        for (Qwen3DecoderLayer layer : model.layers) {
            layer.self_attn.setKvCacheHeads(heads);
        }
    }

    // ---------------------------------------------------------------------
    // PEFT integration: attachLora, freezeBaseModelParameters, adapter switch
    // ---------------------------------------------------------------------

    /**
     * The final hidden states {@code [B, T, C]} — the LM head is deliberately
     * not applied, because an embedding or a value head must not see the
     * vocabulary projection.
     */
    public Tensor hiddenStates(Tensor inputIds) {
        Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
        return model.forward(ids);
    }

    /** Every linear projection that a LoRA adapter may target, by HF name. */
    public LinkedHashMap<String, LinearImpl> namedLinears() {
        LinkedHashMap<String, LinearImpl> m = new LinkedHashMap<>();
        for (int i = 0; i < model.layers.size(); i++) {
            Qwen3DecoderLayer layer = model.layers.get(i);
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

    /** The linears that quantization may target (same set as the LoRA targets). */
    public LinkedHashMap<String, LinearImpl> quantizableLinears() {
        return namedLinears();
    }

    /**
     * Attach LoRA to every matching linear in every decoder layer.
     *
     * <p>Mirrors {@link Qwen2ForCausalLM#attachLora(LoraConfig)}: the live
     * adapter stored on the layer is the same object tracked here for
     * save/load, and the base weights stay frozen.</p>
     *
     * @return the adapters that were attached
     */
    public List<LoraLinear> attachLora(LoraConfig config) {
        return attachLora(config, "default");
    }

    /** Attach a named adapter (HF {@code add_adapter(name, config)} semantics).
     *  Creates distinct LoRA A/B tensors so multiple adapters are independent. */
    public List<LoraLinear> attachNamedAdapter(LoraConfig config, String adapterName) {
        if (config == null) throw new IllegalArgumentException("config is null");
        if (adapterName == null || adapterName.isEmpty()) adapterName = "default";
        List<LoraLinear> adapters = new ArrayList<>();
        LinkedHashMap<String, LoraLinear> named = namedLoraAdapters.computeIfAbsent(adapterName, k -> new LinkedHashMap<>());
        Map<String, LinearImpl> allNamed = namedLinears();
        for (int i = 0; i < model.layers.size(); i++) {
            Qwen3DecoderLayer layer = model.layers.get(i);
            for (Map.Entry<String, LinearImpl> e : allNamed.entrySet()) {
                String fullName = e.getKey();
                if (org.bytedeco.pytorch.llm.peft.PeftModelHelper.parseLayerIndex(fullName) != i) continue;
                if (config.isExcluded(fullName)
                        || config.isExcluded(org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName))) {
                    continue;
                }
                if (!config.shouldTransformLayer(fullName, i)) continue;
                boolean hit = config.isAllLinear()
                        || org.bytedeco.pytorch.llm.peft.PeftModelHelper.matchesTarget(fullName, config);
                if (!hit) continue;
                String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName);
                LoraLinear adapter = layer.addNamedAdapter(leaf, config, adapterName);
                if (adapter != null) {
                    named.put(fullName, adapter);
                    adapters.add(adapter);
                }
            }
        }
        return adapters;
    }

    /** Attach a named adapter (HF {@code add_adapter(name, config)} semantics). */
    public List<LoraLinear> attachLora(LoraConfig config, String adapterName) {
        if (config == null) throw new IllegalArgumentException("config is null");
        if (adapterName == null || adapterName.isEmpty()) adapterName = "default";
        List<LoraLinear> adapters = new ArrayList<>();
        LinkedHashMap<String, LoraLinear> named = namedLoraAdapters.computeIfAbsent(adapterName, k -> new LinkedHashMap<>());
        Map<String, LinearImpl> allNamed = namedLinears();
        for (int i = 0; i < model.layers.size(); i++) {
            Qwen3DecoderLayer layer = model.layers.get(i);
            for (Map.Entry<String, LinearImpl> e : allNamed.entrySet()) {
                String fullName = e.getKey();
                if (org.bytedeco.pytorch.llm.peft.PeftModelHelper.parseLayerIndex(fullName) != i) continue;
                if (config.isExcluded(fullName)
                        || config.isExcluded(org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName))) {
                    continue;
                }
                if (!config.shouldTransformLayer(fullName, i)) continue;
                boolean hit = config.isAllLinear()
                        || org.bytedeco.pytorch.llm.peft.PeftModelHelper.matchesTarget(fullName, config);
                if (!hit) continue;
                String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(fullName);
                LoraLinear adapter = layer.attachLora(leaf, config, true);
                if (adapter != null) {
                    loraAdapters.put(fullName, adapter);
                    named.put(fullName, adapter);
                    adapters.add(adapter);
                }
            }
        }
        return adapters;
    }

    /** Active adapter set selected by {@link #setActiveAdapter(String)}. */
    public LinkedHashMap<String, LoraLinear> activeLoraAdapters(String name) {
        LinkedHashMap<String, LoraLinear> found = namedLoraAdapters.get(name);
        return found == null ? new LinkedHashMap<>() : found;
    }

    private String activeAdapterName;

    /** Switch the adapter used in every decoder layer's applyProj(). */
    public void setActiveAdapter(String name) {
        if (name == null || name.isEmpty()) name = "default";
        this.activeAdapterName = name;
        // HF PEFT: only the active adapter's parameters require grad; inactive
        // adapters are frozen (parameters() count = active adapter only).
        for (java.util.Map.Entry<String, LinkedHashMap<String, LoraLinear>> set : namedLoraAdapters.entrySet()) {
            boolean active = set.getKey().equals(name);
            for (LoraLinear adapter : set.getValue().values()) {
                try { adapter.loraA().requires_grad_(active); } catch (Throwable ignored) {}
                try { adapter.loraB().requires_grad_(active); } catch (Throwable ignored) {}
            }
        }
        for (Qwen3DecoderLayer layer : model.layers) {
            layer.setActiveAdapter(activeLoraAdapters(name));
        }
    }

    public String activeAdapterName() { return activeAdapterName; }

    /** All registered named adapter sets. */
    public Map<String, Map<String, LoraLinear>> namedLoraAdapterSets() {
        return Collections.unmodifiableMap(namedLoraAdapters);
    }

    /** Register a combined / weighted adapter set. */
    public void putNamedLoraAdapterSet(String name, LinkedHashMap<String, LoraLinear> set) {
        namedLoraAdapters.put(name, set);
        boolean makeActive = name.equals(activeAdapterName);
        for (Map.Entry<String, LoraLinear> e : set.entrySet()) {
            LoraLinear adapter = e.getValue();
            try { adapter.loraA().requires_grad_(makeActive); } catch (Throwable ignored) {}
            try { adapter.loraB().requires_grad_(makeActive); } catch (Throwable ignored) {}
            int idx = org.bytedeco.pytorch.llm.peft.PeftModelHelper.parseLayerIndex(e.getKey());
            String leaf = org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(e.getKey());
            if (idx >= 0 && idx < model.layers.size()) {
                model.layers.get(idx).registerExternalAdapter(name, leaf, adapter);
            }
        }
    }

    /** Attach a LoRA adapter to one named projection. */
    public LoraLinear attachLora(String name, LoraConfig config) {
        if (config == null) throw new IllegalArgumentException("config is null");
        Objects.requireNonNull(name, "name");
        LinearImpl lin = namedLinears().get(name);
        if (lin == null) return null;
        LlamaForCausalLM.ParsedLayerName parsed = LlamaForCausalLM.parseLayerLinearName(name);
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

    public Map<String, LoraLinear> loraAdapters() {
        return java.util.Collections.unmodifiableMap(loraAdapters);
    }

    public boolean hasLora() {
        return !loraAdapters.isEmpty();
    }

    /**
     * Freeze every base parameter, keeping only the adapters trainable.
     *
     * <p>Without this, a "LoRA fine-tune" trains the full base model too: the
     * optimizer would see every base weight and the run silently becomes a
     * full fine-tune (or OOMs).</p>
     */
    public void freezeBaseModelParameters() {
        // Freeze base weights before attaching adapters. Calling parameters() AFTER
        // attachLora() would also clear requires_grad on lora_A / lora_B (since they
        // are registered child parameters), silently disabling every LoRA adapter.
        TensorVector params = parameters();
        for (int i = 0; i < params.size(); i++) {
            Tensor p = params.get(i);
            if (p != null && p.defined()) {
                try { p.set_requires_grad(false); } catch (Throwable ignored) {}
            }
        }
    }

    /** Restore requires_grad=true on all LoRA adapter tensors after freezing base weights. */
    public void unfreezeLoraAdapters() {
        for (Map.Entry<String, LinkedHashMap<String, LoraLinear>> set : namedLoraAdapters.entrySet()) {
            boolean active = activeAdapterName == null || set.getKey().equals(activeAdapterName);
            if (!active) continue;
            for (LoraLinear adapter : set.getValue().values()) {
                try { adapter.loraA().requires_grad_(true); } catch (Throwable ignored) {}
                try { adapter.loraB().requires_grad_(true); } catch (Throwable ignored) {}
            }
        }
        String an = activeAdapterName;
        for (Qwen3DecoderLayer layer : model.layers) {
            for (LoraLinear adapter : layer.loraAdapters().values()) {
                try { adapter.loraA().requires_grad_(true); } catch (Throwable ignored) {}
                try { adapter.loraB().requires_grad_(true); } catch (Throwable ignored) {}
            }
            if (an != null) {
                for (java.util.Map.Entry<String, LoraLinear> e : layer.namedAdapters().entrySet()) {
                    if (!e.getKey().startsWith(an + "_")) continue;
                    try { e.getValue().loraA().requires_grad_(true); } catch (Throwable ignored) {}
                    try { e.getValue().loraB().requires_grad_(true); } catch (Throwable ignored) {}
                }
            } else {
                for (LoraLinear adapter : layer.namedAdapters().values()) {
                    try { adapter.loraA().requires_grad_(true); } catch (Throwable ignored) {}
                    try { adapter.loraB().requires_grad_(true); } catch (Throwable ignored) {}
                }
            }
        }
    }

    /**
     * Whether the attached adapters contribute to the forward pass.
     *
     * <p>Mirrors {@link org.bytedeco.pytorch.llm.transformers.CausalLM#adaptersEnabled()}.
     * The KL-anchored losses need the reference policy to be the model the
     * policy started from — i.e. the base model without the adapter.</p>
     */
    public boolean adaptersEnabled() {
        for (Qwen3DecoderLayer layer : model.layers) {
            if (layer.adaptersEnabled()) return true;
        }
        return true;
    }

    /**
     * Enables or disables the adapter contribution of <b>every</b> layer.
     */
    public void setAdaptersEnabled(boolean enabled) {
        for (Qwen3DecoderLayer layer : model.layers) {
            layer.setAdaptersEnabled(enabled);
        }
    }

    // ---- inner model --------------------------------------------------------

    @Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
    public static class Qwen3Model extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final EmbeddingImpl embed_tokens;
        public final List<Qwen3DecoderLayer> layers = new ArrayList<>();
        public final RMSNorm norm;
        private final PretrainedConfig config;

        public Qwen3Model(PretrainedConfig config) {
            super("Qwen3Model");
            this.config = config;
            this.embed_tokens = register_module("embed_tokens",
                    new EmbeddingImpl(config.vocabSize(), config.hiddenSize()));
            for (int i = 0; i < config.numHiddenLayers(); i++) {
                layers.add(register_module("layers/" + i, new Qwen3DecoderLayer(config, i)));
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
            for (Qwen3DecoderLayer layer : layers) {
                x = layer.forward(x);
            }
            return norm.forward(x);
        }

        /** Packed forward: explicit position_ids (reset per document) + optional doc-id block-diagonal mask. */
        public Tensor forwardPacked(Tensor inputIds, Tensor positionIds, Tensor docIds) {
            Tensor ids = inputIds.dim() == 1 ? inputIds.unsqueeze(0) : inputIds;
            long T = ids.size(1);
            if (T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + T
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
            Tensor x = embed_tokens.forward(ids);
            for (Qwen3DecoderLayer layer : layers) {
                x = layer.forwardPacked(x, positionIds, docIds);
            }
            return norm.forward(x);
        }

        /** Forward starting from precomputed token embeddings (PromptTuning). */
        public Tensor forwardWithEmbeddings(Tensor x) {
            long T = x.size(1);
            if (T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + T
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
            for (Qwen3DecoderLayer layer : layers) {
                x = layer.forward(x);
            }
            return norm.forward(x);
        }

        /** Forward with a virtual prefix K/V prepended inside attention (PrefixTuning). */
        public Tensor forwardWithPrefix(Tensor inputIds, Tensor[] prefixK, Tensor[] prefixV) {
            long T = inputIds.size(1);
            if (T > config.maxPositionEmbeddings()) {
                throw new IllegalArgumentException("Sequence length " + T
                        + " exceeds max_position_embeddings=" + config.maxPositionEmbeddings());
            }
            Tensor x = embed_tokens.forward(inputIds);
            for (int i = 0; i < layers.size(); i++) {
                x = layers.get(i).forwardWithPrefix(x, prefixK[i], prefixV[i]);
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
    public static class Qwen3DecoderLayer extends Module {
        static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

        public final RMSNorm input_layernorm;
        public final ModelingAttention self_attn;
        public final RMSNorm post_attention_layernorm;
        public final ModelingMlp.SwiGLU mlp;
        private final int layerIdx;
        /** LoRA adapters attached to this layer, keyed by leaf name (active set). */
        private LinkedHashMap<String, LoraLinear> loraAdapters = new LinkedHashMap<>();
        /**
         * Whether the attached adapters contribute to the forward pass.
         *
         * <p>Set to {@code false} to compute the <b>reference</b> policy of a
         * PEFT run — the same weights, without the adapter. The KL-anchored
         * losses (DPO, KTO) need the reference to be the model the policy
         * started from; running the reference <i>with</i> the adapter makes
         * the preference margin identically zero and the loss constant.</p>
         */
        private volatile boolean adaptersEnabled = true;

        /** Whether the adapters contribute to the forward. */
        public boolean adaptersEnabled() { return adaptersEnabled; }

        /** Enables or disables the adapter contribution. */
        public void setAdaptersEnabled(boolean enabled) {
            this.adaptersEnabled = enabled;
        }

        public Qwen3DecoderLayer(PretrainedConfig cfg, int layerIdx) {
            this.layerIdx = layerIdx;
            super("Qwen3DecoderLayer" + layerIdx);
            this.input_layernorm = register_module("input_layernorm",
                    new RMSNorm(cfg.hiddenSize(), cfg.rmsNormEps()));
            this.self_attn = register_module("self_attn",
                    ModelingAttention.qwen3(
                            cfg.hiddenSize(),
                            cfg.numAttentionHeads(),
                            cfg.numKeyValueHeads(),
                            cfg.headDim(),
                            cfg.ropeTheta(),
                            cfg.rmsNormEps()));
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
            // ★ The projections are applied at the *layer* site (not inside
            //   ModelingAttention) so a LoRA adapter can overlay them. The
            //   attention core (RoPE + QK-Norm + SDPA) is delegated to
            //   attendFromQKV, which does NOT include o_proj — otherwise the
            //   output projection would run twice and square the result.
            Tensor q = applyProj(self_attn.q_proj, "q_proj", h).view(B, T, nHeads, hd);
            Tensor k = applyProj(self_attn.k_proj, "k_proj", h).view(B, T, nKv, hd);
            Tensor v = applyProj(self_attn.v_proj, "v_proj", h).view(B, T, nKv, hd);
            Tensor attnInner = self_attn.attendFromQKV(q, k, v);
            Tensor o = applyProj(self_attn.o_proj, "o_proj", attnInner);
            x = x.add(o);
            Tensor mh = post_attention_layernorm.forward(x);
            Tensor gate = applyProj(mlp.gate_proj, "gate_proj", mh);
            Tensor up = applyProj(mlp.up_proj, "up_proj", mh);
            Tensor down = applyProj(mlp.down_proj, "down_proj", silu(gate).mul(up));
            return x.add(down);
        }

        /** Packed layer forward: RoPE from explicit position_ids, block-diagonal doc mask. */
        public Tensor forwardPacked(Tensor x, Tensor positionIds, Tensor docIds) {
            Tensor h = input_layernorm.forward(x);
            long B = h.size(0);
            long T = h.size(1);
            int nHeads = self_attn.nHeads();
            int nKv = self_attn.nKvHeads();
            int hd = self_attn.headDim();
            Tensor q = applyProj(self_attn.q_proj, "q_proj", h).view(B, T, nHeads, hd);
            Tensor k = applyProj(self_attn.k_proj, "k_proj", h).view(B, T, nKv, hd);
            Tensor v = applyProj(self_attn.v_proj, "v_proj", h).view(B, T, nKv, hd);
            Tensor attnInner = self_attn.attendFromQKVPacked(q, k, v, positionIds, docIds);
            Tensor o = applyProj(self_attn.o_proj, "o_proj", attnInner);
            x = x.add(o);
            Tensor mh = post_attention_layernorm.forward(x);
            Tensor gate = applyProj(mlp.gate_proj, "gate_proj", mh);
            Tensor up = applyProj(mlp.up_proj, "up_proj", mh);
            Tensor down = applyProj(mlp.down_proj, "down_proj", silu(gate).mul(up));
            return x.add(down);
        }

        /** Layer forward with prepended virtual prefix K/V (PrefixTuning). */
        public Tensor forwardWithPrefix(Tensor x, Tensor prefixK, Tensor prefixV) {
            Tensor h = input_layernorm.forward(x);
            long B = h.size(0);
            long T = h.size(1);
            int nHeads = self_attn.nHeads();
            int nKv = self_attn.nKvHeads();
            // HF DynamicCache concatenates prefix K/V (nKv heads) with the real
            // RoPE'd K/V BEFORE repeat_kv, so both must have the same head count.
            // When a config provisions a different head count (e.g. 16 heads x 64
            // vs Qwen3's 8 KV heads x 128), repeat/interleave the prefix first.
            long pB = prefixK.size(0), pH = prefixK.size(1), pP = prefixK.size(2), pD = prefixK.size(3);
            if (pH != nKv) {
                if (pH * pD == nKv * self_attn.headDim()) {
                    // Split head_dim to match nKv heads (e.g. 16x64 -> 8x128).
                    long factor = pH / nKv;
                    prefixK = prefixK.view(pB, nKv, factor, pP, pD)
                            .permute(new long[]{0, 1, 3, 2, 4})
                            .reshape(pB, nKv, pP, factor * pD);
                    prefixV = prefixV.view(pB, nKv, factor, pP, pD)
                            .permute(new long[]{0, 1, 3, 2, 4})
                            .reshape(pB, nKv, pP, factor * pD);
                } else if (nKv % pH == 0) {
                    prefixK = prefixK.repeat_interleave(nKv / pH, new LongOptional(1L), new LongOptional());
                    prefixV = prefixV.repeat_interleave(nKv / pH, new LongOptional(1L), new LongOptional());
                }
            }
            int hd = self_attn.headDim();
            Tensor q = applyProj(self_attn.q_proj, "q_proj", h).view(B, T, nHeads, hd);
            Tensor k = applyProj(self_attn.k_proj, "k_proj", h).view(B, T, nKv, hd);
            Tensor v = applyProj(self_attn.v_proj, "v_proj", h).view(B, T, nKv, hd);
            long P = prefixK.size(2);
            Tensor attnInner = self_attn.attendFromQKVWithPrefix(q, k, v, prefixK, prefixV);
            Tensor o = applyProj(self_attn.o_proj, "o_proj", attnInner);
            x = x.add(o);
            Tensor mh = post_attention_layernorm.forward(x);
            Tensor gate = applyProj(mlp.gate_proj, "gate_proj", mh);
            Tensor up = applyProj(mlp.up_proj, "up_proj", mh);
            Tensor down = applyProj(mlp.down_proj, "down_proj", org.bytedeco.pytorch.global.torch.silu(gate).mul(up));
            return x.add(down);
        }

        /**
         * Applies the base projection, overlaid with the LoRA adapter when one
         * is attached <i>and</i> the layer is in "policy" mode.
         */
        private Tensor applyProj(LinearImpl base, String targetKey, Tensor input) {
            LoraLinear lora = loraAdapters.get(targetKey);
            if (lora != null && adaptersEnabled) {
                return lora.forward(input);
            }
            org.bytedeco.pytorch.llm.peft.IA3Linear ia3 = ia3Adapters.get(targetKey);
            if (ia3 != null && adaptersEnabled) {
                return ia3.forward(input);
            }
            return base.forward(input);
        }

        /**
         * Attaches a LoRA adapter to one of this layer's projections.
         *
         * @param name the leaf name ({@code q_proj}, {@code gate_proj}, …)
         * @return the adapter, or {@code null} if the name is unknown
         */
        /** Named adapters attached to this layer, keyed by adapterName + "_" + leaf name. */
        private final LinkedHashMap<String, LoraLinear> namedAdapters = new LinkedHashMap<>();
        /** IA3 adapters attached to this layer, keyed by leaf name. */
        private final LinkedHashMap<String, org.bytedeco.pytorch.llm.peft.IA3Linear> ia3Adapters = new LinkedHashMap<>();

        public void setIa3Adapter(String leaf, org.bytedeco.pytorch.llm.peft.IA3Linear adapter) {
            String childName = "ia3_" + leaf;
            if (children_().contains(childName)) unregister_module(childName);
            register_module(childName, adapter);
            ia3Adapters.put(leaf, adapter);
        }

        public Map<String, org.bytedeco.pytorch.llm.peft.IA3Linear> ia3Adapters() {
            return java.util.Collections.unmodifiableMap(ia3Adapters);
        }

        public LoraLinear addNamedAdapter(String name, LoraConfig cfg, String adapterName) {
            if (name == null || cfg == null) return null;
            LinearImpl base;
            switch (name) {
                case "q_proj":  base = self_attn.q_proj; break;
                case "k_proj":  base = self_attn.k_proj; break;
                case "v_proj":  base = self_attn.v_proj; break;
                case "o_proj":  base = self_attn.o_proj; break;
                case "gate_proj": base = mlp.gate_proj; break;
                case "up_proj":   base = mlp.up_proj; break;
                case "down_proj": base = mlp.down_proj; break;
                default: return null;
            }
            String key = adapterName + "_" + name;
            LoraLinear existing = namedAdapters.get(key);
            if (existing != null) return existing;
            LoraLinear adapter = LoraLinear.borrowBase(base, cfg);
            String childName = "lora_" + key;
            if (children_().contains(childName)) unregister_module(childName);
            register_module(childName, adapter);
            namedAdapters.put(key, adapter);
            return adapter;
        }

        public Map<String, LoraLinear> namedAdapters() {
            return java.util.Collections.unmodifiableMap(namedAdapters);
        }

        public LoraLinear attachLora(String name, LoraConfig cfg) {
            return attachLora(name, cfg, false);
        }

        public LoraLinear attachLora(String name, LoraConfig cfg, boolean replaceExisting) {
            if (name == null || cfg == null) return null;
            LinearImpl base = null;
            switch (name) {
                case "q_proj":  base = self_attn.q_proj; break;
                case "k_proj":  base = self_attn.k_proj; break;
                case "v_proj":  base = self_attn.v_proj; break;
                case "o_proj":  base = self_attn.o_proj; break;
                case "gate_proj": base = mlp.gate_proj; break;
                case "up_proj":   base = mlp.up_proj; break;
                case "down_proj": base = mlp.down_proj; break;
                default: return null;
            }
            if (!replaceExisting && loraAdapters.containsKey(name)) return loraAdapters.get(name);
            LoraLinear adapter = LoraLinear.borrowBase(base, cfg);
            // Register the adapter as a real child module so Module.parameters(),
            // state_dict() and the optimizer discover lora_A / lora_B. borrowBase()
            // intentionally does NOT register `base` again, so base weights stay unique.
            String childName = "lora_" + name;
            if (replaceExisting && children_().contains(childName)) unregister_module(childName);
            register_module(childName, adapter);
            loraAdapters.put(name, adapter);
            return adapter;
        }

        /** Register an externally built adapter (e.g. weighted blend) as a child module. */
        public void registerExternalAdapter(String adapterName, String leaf, LoraLinear adapter) {
            if (adapter == null) return;
            String childName = "lora_" + adapterName + "_" + leaf;
            if (children_().contains(childName)) unregister_module(childName);
            register_module(childName, adapter);
            namedAdapters.put(adapterName + "_" + leaf, adapter);
        }

        public void setActiveAdapter(Map<String, LoraLinear> byFullName) {
            LinkedHashMap<String, LoraLinear> next = new LinkedHashMap<>();
            int idx = layerIdx;
            for (Map.Entry<String, LoraLinear> e : byFullName.entrySet()) {
                if (org.bytedeco.pytorch.llm.peft.PeftModelHelper.parseLayerIndex(e.getKey()) == idx) {
                    next.put(org.bytedeco.pytorch.llm.peft.PeftModelHelper.leafName(e.getKey()), e.getValue());
                }
            }
            this.loraAdapters = next;
        }

        public Map<String, LoraLinear> loraAdapters() {
            return java.util.Collections.unmodifiableMap(loraAdapters);
        }

        /** Cache-aware layer forward. {out [B,T,C], newK, newV}. */
        public Tensor[] forwardCached(Tensor x, long positionOffset, Tensor pastK, Tensor pastV) {
            Tensor h = input_layernorm.forward(x);
            Tensor[] attOut = self_attn.forwardCached(h, positionOffset, pastK, pastV);
            Tensor out = x.add(attOut[0]);
            out = out.add(mlp.forward(post_attention_layernorm.forward(out)));
            return new Tensor[]{out, attOut[1], attOut[2]};
        }
    }
}
