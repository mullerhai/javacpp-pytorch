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
package org.bytedeco.pytorch.llm.transformers;

import org.bytedeco.pytorch.utils.json.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * HuggingFace-style model configuration (mirrors {@code PretrainedConfig}).
 *
 * <p>Carries architecture hyper-parameters for GPT-2 / Llama / Qwen / Mistral
 * style causal LMs used by {@link CausalLM}.
 */
public final class PretrainedConfig {

    public enum ModelType {
        GPT2, LLAMA, QWEN, QWEN3, MISTRAL, GLM, BERT,
        GEMMA, GEMMA2, GEMMA3,
        PHI, PHI3, STARCODER2, FALCON, BLOOM, MPT, DEEPSEEK, MIXTRAL,
        GENERIC
    }

    private final ModelType modelType;
    private final int vocabSize;
    private final int hiddenSize;
    private final int intermediateSize;
    private final int numHiddenLayers;
    private final int numAttentionHeads;
    private final int numKeyValueHeads;
    /** Explicit head dim (Qwen3 may use head_dim ≠ hidden/heads). 0 → derive. */
    private final int headDim;
    private final int maxPositionEmbeddings;
    private final double rmsNormEps;
    private final double layerNormEps;
    private final double ropeTheta;
    private final boolean tieWordEmbeddings;
    private final boolean attentionBias;
    private final int bosTokenId;
    private final int eosTokenId;
    private final int padTokenId;
    private final String torchDtype;
    private final Map<String, Object> extra;

    // ------------------------------------------------------------------------
    // Gemma-specific fields (also reused by other architectures when applicable)
    // ------------------------------------------------------------------------

    /** Hidden activation function (e.g. "gelu_pytorch_tanh" for Gemma). */
    private final String hiddenActivation;

    /** Attention dropout probability (Gemma / Phi3). */
    private final double attentionDropout;

    /** Logit softcap for attention scores (Gemma). 0 = disabled. */
    private final double attnLogitSoftcap;

    /** Logit softcap for the final output projection (Gemma). 0 = disabled. */
    private final double finalLogitSoftcap;

    /** Multiplier for the attention dimension (Gemma3). */
    private final int queryPreAttnScalar;

    /** Whether to use bidirectional attention (Gemma). */
    private final boolean useBidirectionalAttention;

    /** Sliding-window size (Gemma3 / Mistral). 0 = disabled. */
    private final int slidingWindow;

    /** Per-layer attention type pattern (e.g. ["sliding_attention", "full_attention"] for Gemma3). */
    private final List<String> layerTypes;

    /** RoPE scaling configuration (e.g. {"type": "linear", "factor": 8.0}). */
    private final Map<String, Object> ropeScaling;

    /** Initializer range for weight initialization (Gemma). */
    private final double initializerRange;

    /** Number of experts for MoE models (Mixtral, DeepSeek). 0 = dense. */
    private final int numLocalExperts;

    /** Number of experts to route to per token (MoE). */
    private final int numExpertsPerTok;

    /** Sliding-window pattern (Mistral). */
    private final boolean useSlidingWindow;

    /** Mamba intermediate size (for hybrid models like Jamba/Zephyr). */
    private final int mambaDConv;
    private final int mambaDState;
    private final int mambaExpand;

    private PretrainedConfig(Builder b) {
        this.modelType = b.modelType;
        this.vocabSize = b.vocabSize;
        this.hiddenSize = b.hiddenSize;
        this.intermediateSize = b.intermediateSize > 0 ? b.intermediateSize : 4 * b.hiddenSize;
        this.numHiddenLayers = b.numHiddenLayers;
        this.numAttentionHeads = b.numAttentionHeads;
        this.numKeyValueHeads = b.numKeyValueHeads > 0 ? b.numKeyValueHeads : b.numAttentionHeads;
        // Qwen3 publishes head_dim independently (e.g. 128 with hidden=1024, heads=16).
        // When unset, fall back to hidden/heads for Qwen2/Llama-style models.
        this.headDim = b.headDim > 0
                ? b.headDim
                : (b.numAttentionHeads > 0 ? b.hiddenSize / b.numAttentionHeads : 0);
        this.maxPositionEmbeddings = b.maxPositionEmbeddings;
        this.rmsNormEps = b.rmsNormEps;
        this.layerNormEps = b.layerNormEps;
        this.ropeTheta = b.ropeTheta;
        this.tieWordEmbeddings = b.tieWordEmbeddings;
        this.attentionBias = b.attentionBias;
        this.bosTokenId = b.bosTokenId;
        this.eosTokenId = b.eosTokenId;
        this.padTokenId = b.padTokenId;
        this.torchDtype = b.torchDtype;
        this.hiddenActivation = b.hiddenActivation;
        this.attentionDropout = b.attentionDropout;
        this.attnLogitSoftcap = b.attnLogitSoftcap;
        this.finalLogitSoftcap = b.finalLogitSoftcap;
        this.queryPreAttnScalar = b.queryPreAttnScalar;
        this.useBidirectionalAttention = b.useBidirectionalAttention;
        this.slidingWindow = b.slidingWindow;
        this.layerTypes = b.layerTypes == null ? null
                : Collections.unmodifiableList(new java.util.ArrayList<>(b.layerTypes));
        this.ropeScaling = b.ropeScaling == null ? null
                : Collections.unmodifiableMap(new LinkedHashMap<>(b.ropeScaling));
        this.initializerRange = b.initializerRange;
        this.numLocalExperts = b.numLocalExperts;
        this.numExpertsPerTok = b.numExpertsPerTok;
        this.useSlidingWindow = b.useSlidingWindow;
        this.mambaDConv = b.mambaDConv;
        this.mambaDState = b.mambaDState;
        this.mambaExpand = b.mambaExpand;
        this.extra = Collections.unmodifiableMap(new LinkedHashMap<>(b.extra));
        // Vision configs publish `num_heads` (not `num_attention_heads`), so the
        // generic fallback of 12 heads must not trip this check.
        // HF decouples head_dim from hidden_size / num_attention_heads in MLA / MoE
        // configs (e.g. glm4_moe: hidden=4096, heads=96, qk_nope_head_dim=128 +
        // qk_rope_head_dim=64 = 192), so only enforce divisibility for legacy
        // configs that do not publish any MLA / partial rotary head dimensions
        // or a partial_rotary_factor in rope_parameters. These come from extra().
        boolean decoupledHead = extra.containsKey("qk_head_dim")
                || extra.containsKey("qk_nope_head_dim")
                || extra.containsKey("qk_rope_head_dim")
                || extra.containsKey("kv_lora_rank")
                || extra.containsKey("partial_rotary_factor")
                || extra.containsKey("attention_head_dim") // diffusers DiT (Wan, MiniMax-H3)
                || extra.get("rope_parameters") instanceof Map<?, ?> rp
                    && rp.containsKey("partial_rotary_factor");
        if (b.headDim <= 0 && b.numAttentionHeadsExplicit && !decoupledHead
                && numAttentionHeads > 0 && hiddenSize % numAttentionHeads != 0) {
            throw new IllegalArgumentException("hiddenSize must be divisible by numAttentionHeads");
        }
    }

    public static Builder builder() {
        return new Builder();
    }

    /** Tiny GPT-2 style config for unit tests / benchmarks. */
    public static PretrainedConfig tinyGpt2() {
        return builder()
                .modelType(ModelType.GPT2)
                .vocabSize(256)
                .hiddenSize(64)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .maxPositionEmbeddings(128)
                .bosTokenId(0).eosTokenId(0).padTokenId(0)
                .build();
    }

    public static PretrainedConfig tinyLlama() {
        return builder()
                .modelType(ModelType.LLAMA)
                .vocabSize(320)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(2)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-5)
                .ropeTheta(10000.0)
                .bosTokenId(1).eosTokenId(2).padTokenId(0)
                .build();
    }

    public static PretrainedConfig tinyQwen() {
        return builder()
                .modelType(ModelType.QWEN)
                .vocabSize(512)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(2)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-6)
                .ropeTheta(1000000.0)
                .attentionBias(true)
                .bosTokenId(151643).eosTokenId(151645).padTokenId(151643)
                .build();
    }

    /** Tiny Qwen3 (explicit head_dim + qk-norm; no attention bias). */
    public static PretrainedConfig tinyQwen3() {
        return builder()
                .modelType(ModelType.QWEN)
                .vocabSize(512)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(2)
                .headDim(16)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-6)
                .ropeTheta(1000000.0)
                .attentionBias(false)
                .tieWordEmbeddings(false)
                .bosTokenId(151643).eosTokenId(151645).padTokenId(151643)
                .extra("model_type", "qwen3")
                .build();
    }

    public static PretrainedConfig tinyMistral() {
        return builder()
                .modelType(ModelType.MISTRAL)
                .vocabSize(320)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(2)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-5)
                .ropeTheta(10000.0)
                .bosTokenId(1).eosTokenId(2).padTokenId(0)
                .build();
    }

    /** Tiny Gemma (Gemma-2B family) — RMSNorm, SwiGLU MLP, qk-norm, logit softcap. */
    public static PretrainedConfig tinyGemma() {
        return builder()
                .modelType(ModelType.GEMMA)
                .vocabSize(256)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(1)
                .headDim(16)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-6)
                .ropeTheta(10000.0)
                .attentionBias(false)
                .tieWordEmbeddings(true)
                .hiddenActivation("gelu_pytorch_tanh")
                .attnLogitSoftcap(0.0)
                .finalLogitSoftcap(0.0)
                .attentionDropout(0.0)
                .initializerRange(0.02)
                .bosTokenId(2).eosTokenId(1).padTokenId(0)
                .build();
    }

    /** Tiny Gemma2 (Gemma-2 family) — sliding-window attention and stronger softcap. */
    public static PretrainedConfig tinyGemma2() {
        java.util.ArrayList<String> layerTypes = new java.util.ArrayList<>();
        layerTypes.add("sliding_attention");
        layerTypes.add("full_attention");
        return builder()
                .modelType(ModelType.GEMMA2)
                .vocabSize(256)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(1)
                .headDim(16)
                .maxPositionEmbeddings(512)
                .rmsNormEps(1e-6)
                .ropeTheta(10000.0)
                .attentionBias(false)
                .tieWordEmbeddings(true)
                .hiddenActivation("gelu_pytorch_tanh")
                .attnLogitSoftcap(50.0)
                .finalLogitSoftcap(30.0)
                .attentionDropout(0.0)
                .slidingWindow(256)
                .layerTypes(layerTypes)
                .bosTokenId(2).eosTokenId(1).padTokenId(0)
                .build();
    }

    /** Tiny Gemma3 (Gemma-3 family) — alternating sliding-window and full attention. */
    public static PretrainedConfig tinyGemma3() {
        java.util.ArrayList<String> layerTypes = new java.util.ArrayList<>();
        for (int i = 0; i < 2; i++) {
            layerTypes.add("sliding_attention");
            layerTypes.add("full_attention");
        }
        java.util.LinkedHashMap<String, Object> ropeScaling = new java.util.LinkedHashMap<>();
        ropeScaling.put("type", "linear");
        ropeScaling.put("factor", 8.0);
        return builder()
                .modelType(ModelType.GEMMA3)
                .vocabSize(256)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(4)
                .numAttentionHeads(4)
                .numKeyValueHeads(1)
                .headDim(256)
                .queryPreAttnScalar(256)
                .maxPositionEmbeddings(1024)
                .rmsNormEps(1e-6)
                .ropeTheta(1000000.0)
                .attentionBias(false)
                .tieWordEmbeddings(true)
                .hiddenActivation("gelu_pytorch_tanh")
                .attnLogitSoftcap(0.0)
                .finalLogitSoftcap(0.0)
                .slidingWindow(512)
                .layerTypes(layerTypes)
                .ropeScaling(ropeScaling)
                .bosTokenId(2).eosTokenId(1).padTokenId(0)
                .build();
    }

    /** Tiny Phi3 (Microsoft Phi-3 family) — fused QKV, qkv_proj linear. */
    public static PretrainedConfig tinyPhi3() {
        return builder()
                .modelType(ModelType.PHI3)
                .vocabSize(256)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(1)
                .headDim(16)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-5)
                .ropeTheta(10000.0)
                .attentionBias(true)
                .tieWordEmbeddings(false)
                .bosTokenId(1).eosTokenId(2).padTokenId(0)
                .build();
    }

    /** Tiny Mixtral (MoE) — 4 experts per layer, 2 active per token. */
    public static PretrainedConfig tinyMixtral() {
        return builder()
                .modelType(ModelType.MIXTRAL)
                .vocabSize(256)
                .hiddenSize(64)
                .intermediateSize(128)
                .numHiddenLayers(2)
                .numAttentionHeads(4)
                .numKeyValueHeads(2)
                .headDim(16)
                .maxPositionEmbeddings(256)
                .rmsNormEps(1e-5)
                .ropeTheta(10000.0)
                .numLocalExperts(4)
                .numExpertsPerTok(2)
                .bosTokenId(1).eosTokenId(2).padTokenId(0)
                .build();
    }

    public static PretrainedConfig fromMap(Map<String, Object> m) {
        Builder b = builder();
        if (m.containsKey("model_type")) {
            b.modelType(parseType(String.valueOf(m.get("model_type"))));
        }
        if (m.containsKey("vocab_size")) b.vocabSize(asInt(m.get("vocab_size")));
        if (m.containsKey("hidden_size") || m.containsKey("n_embd")) {
            b.hiddenSize(asInt(m.containsKey("hidden_size") ? m.get("hidden_size") : m.get("n_embd")));
        }
        if (m.containsKey("intermediate_size") || m.containsKey("n_inner")) {
            Object v = m.containsKey("intermediate_size") ? m.get("intermediate_size") : m.get("n_inner");
            if (v != null) b.intermediateSize(asInt(v));
        }
        if (m.containsKey("num_hidden_layers") || m.containsKey("n_layer")) {
            b.numHiddenLayers(asInt(m.containsKey("num_hidden_layers") ? m.get("num_hidden_layers") : m.get("n_layer")));
        }
        if (m.containsKey("num_attention_heads") || m.containsKey("n_head")) {
            b.numAttentionHeads(asInt(m.containsKey("num_attention_heads") ? m.get("num_attention_heads") : m.get("n_head")));
            b.numAttentionHeadsExplicit = true;
        }
        if (m.containsKey("num_key_value_heads")) b.numKeyValueHeads(asInt(m.get("num_key_value_heads")));
        if (m.containsKey("head_dim")) b.headDim(asInt(m.get("head_dim")));
        if (m.containsKey("max_position_embeddings") || m.containsKey("n_positions")) {
            b.maxPositionEmbeddings(asInt(m.containsKey("max_position_embeddings")
                    ? m.get("max_position_embeddings") : m.get("n_positions")));
        }
        if (m.containsKey("rms_norm_eps")) b.rmsNormEps(asDouble(m.get("rms_norm_eps")));
        if (m.containsKey("layer_norm_eps") || m.containsKey("layer_norm_epsilon")) {
            b.layerNormEps(asDouble(m.containsKey("layer_norm_eps") ? m.get("layer_norm_eps") : m.get("layer_norm_epsilon")));
        }
        if (m.containsKey("rope_theta")) b.ropeTheta(asDouble(m.get("rope_theta")));
        if (m.containsKey("tie_word_embeddings")) b.tieWordEmbeddings(asBool(m.get("tie_word_embeddings")));
        if (m.containsKey("attention_bias")) {
            b.attentionBias(asBool(m.get("attention_bias")));
        } else {
            // HF defaults: Qwen2 attention_bias=True; Qwen3/Llama=False.
            String mt = m.containsKey("model_type")
                    ? String.valueOf(m.get("model_type")).toLowerCase(Locale.ROOT) : "";
            if (mt.equals("qwen2") || mt.equals("qwen")) {
                b.attentionBias(true);
            }
        }
        if (m.containsKey("bos_token_id") && m.get("bos_token_id") != null) {
            b.bosTokenId(asInt(firstNumber(m.get("bos_token_id"))));
        }
        if (m.containsKey("eos_token_id") && m.get("eos_token_id") != null) {
            b.eosTokenId(asInt(firstNumber(m.get("eos_token_id"))));
        }
        if (m.containsKey("pad_token_id") && m.get("pad_token_id") != null) {
            b.padTokenId(asInt(firstNumber(m.get("pad_token_id"))));
        }
        if (m.containsKey("torch_dtype") && m.get("torch_dtype") != null) {
            b.torchDtype(String.valueOf(m.get("torch_dtype")));
        }
        // ----- Gemma / Gemma2 / Gemma3 specific fields -----
        if (m.containsKey("hidden_activation")) b.hiddenActivation(String.valueOf(m.get("hidden_activation")));
        if (m.containsKey("attention_dropout")) b.attentionDropout(asDouble(m.get("attention_dropout")));
        if (m.containsKey("attn_logit_softcap")) b.attnLogitSoftcap(asDouble(m.get("attn_logit_softcap")));
        if (m.containsKey("final_logit_softcap")) b.finalLogitSoftcap(asDouble(m.get("final_logit_softcap")));
        if (m.containsKey("query_pre_attn_scalar")) b.queryPreAttnScalar(asInt(m.get("query_pre_attn_scalar")));
        if (m.containsKey("use_bidirectional_attention")) {
            b.useBidirectionalAttention(asBool(m.get("use_bidirectional_attention")));
        }
        if (m.containsKey("sliding_window")) b.slidingWindow(asInt(m.get("sliding_window")));
        if (m.containsKey("layer_types") && m.get("layer_types") instanceof List<?>) {
            @SuppressWarnings("unchecked")
            List<Object> raw = (List<Object>) m.get("layer_types");
            List<String> types = new java.util.ArrayList<>();
            for (Object o : raw) types.add(String.valueOf(o));
            b.layerTypes(types);
        }
        if (m.containsKey("rope_scaling") && m.get("rope_scaling") instanceof Map<?, ?>) {
            @SuppressWarnings("unchecked")
            Map<String, Object> raw = (Map<String, Object>) m.get("rope_scaling");
            b.ropeScaling(raw);
        }
        if (m.containsKey("initializer_range")) b.initializerRange(asDouble(m.get("initializer_range")));
        if (m.containsKey("use_sliding_window")) b.useSlidingWindow(asBool(m.get("use_sliding_window")));
        // ----- MoE fields (Mixtral, DeepSeek, etc.) -----
        if (m.containsKey("num_local_experts")) b.numLocalExperts(asInt(m.get("num_local_experts")));
        if (m.containsKey("num_experts_per_tok")) b.numExpertsPerTok(asInt(m.get("num_experts_per_tok")));
        // ----- Mamba / hybrid (Jamba / Zephyr) -----
        if (m.containsKey("mamba_d_conv")) b.mambaDConv(asInt(m.get("mamba_d_conv")));
        if (m.containsKey("mamba_d_state")) b.mambaDState(asInt(m.get("mamba_d_state")));
        if (m.containsKey("mamba_expand")) b.mambaExpand(asInt(m.get("mamba_expand")));
        for (Map.Entry<String, Object> e : m.entrySet()) {
            b.extra(e.getKey(), e.getValue());
        }
        return b.build();
    }

    /** Parse {@code config.json} via {@link Json} (supports nested objects / arrays). */
    public static PretrainedConfig fromJson(String json) {
        if (json == null || json.isBlank()) return tinyGpt2();
        try {
            Map<String, Object> m = Json.decodeObject(json);
            // Multimodal VL configs nest LM hyperparams under text_config (Qwen2-VL / Qwen3-VL).
            m = flattenTextConfig(m);
            // Vision hyperparams nested under vision_config → top-level vision_* keys.
            m = flattenVisionConfig(m);
            return fromMap(m);
        } catch (IOException e) {
            throw new IllegalArgumentException("Invalid config.json: " + e.getMessage(), e);
        }
    }

    /**
     * Promote nested {@code text_config} fields to the top level so
     * {@link #fromMap} can read hidden_size / layers / heads for VL models
     * ({@code qwen3_vl}, {@code qwen2_vl}, …). Top-level keys win on conflict.
     */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> flattenTextConfig(Map<String, Object> m) {
        if (m == null) return m;
        Object tc = m.get("text_config");
        if (!(tc instanceof Map<?, ?> raw)) return m;
        Map<String, Object> text = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : raw.entrySet()) {
            if (e.getKey() != null) text.put(String.valueOf(e.getKey()), e.getValue());
        }
        if (text.isEmpty()) return m;
        Map<String, Object> out = new LinkedHashMap<>(text);
        // Preserve original top-level (architectures, vision_*, tokens, …) over text defaults
        out.putAll(m);
        // Prefer text model_type when top is a VL umbrella type (also qwen4/glm5_next/etc.)
        Object topMt = m.get("model_type");
        Object textMt = text.get("model_type");
        if (topMt != null && textMt != null) {
            String t = String.valueOf(topMt).toLowerCase(Locale.ROOT);
            if (t.contains("_vl") || t.contains("vl_") || t.equals("multi_modality")
                    || t.contains("conditional") || t.contains("qwen3_5")
                    || t.contains("qwen4") || t.contains("glm5") || t.contains("glm46v")
                    || t.contains("kimi_k25") || t.contains("gemma4") || t.contains("muse_")
                    || t.contains("minimax_m3") || t.contains("hunyuan_vl") || t.contains("mimo")) {
                out.put("model_type", textMt);
                out.put("vl_model_type", topMt);
            }
        }
        // dtype often only on text_config as "dtype" not "torch_dtype"
        if (!out.containsKey("torch_dtype") || out.get("torch_dtype") == null) {
            Object d = text.get("dtype");
            if (d == null) d = text.get("torch_dtype");
            if (d != null) out.put("torch_dtype", d);
        }
        return out;
    }

    public static PretrainedConfig fromFile(Path path) throws IOException {
        return fromJson(Files.readString(path, StandardCharsets.UTF_8));
    }

    /**
     * Load config.json from a model directory (mirrors HF {@code PretrainedConfig.from_pretrained}).
     *
     * <p>Searches for {@code config.json} directly under the directory or inside
     * a {@code model} or {@code model_name} subdirectory.
     */
    public static PretrainedConfig fromDirectory(Path dir) throws IOException {
        Path resolved = resolveConfigJson(dir);
        return fromFile(resolved);
    }

    private static Path resolveConfigJson(Path dir) throws IOException {
        Path direct = dir.resolve("config.json");
        if (Files.exists(direct)) return direct;
        for (String sub : new String[]{"model", "model_name", "model_dir"}) {
            Path nested = dir.resolve(sub).resolve("config.json");
            if (Files.exists(nested)) return nested;
        }
        throw new IOException("config.json not found under " + dir);
    }

    public String toJson() {
        return Json.encode(toMap());
    }

    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("model_type", modelType.name().toLowerCase(Locale.ROOT));
        m.put("vocab_size", vocabSize);
        m.put("hidden_size", hiddenSize);
        m.put("intermediate_size", intermediateSize);
        m.put("num_hidden_layers", numHiddenLayers);
        m.put("num_attention_heads", numAttentionHeads);
        m.put("num_key_value_heads", numKeyValueHeads);
        m.put("head_dim", headDim);
        m.put("max_position_embeddings", maxPositionEmbeddings);
        m.put("rms_norm_eps", rmsNormEps);
        m.put("layer_norm_eps", layerNormEps);
        m.put("rope_theta", ropeTheta);
        m.put("tie_word_embeddings", tieWordEmbeddings);
        m.put("attention_bias", attentionBias);
        m.put("bos_token_id", bosTokenId);
        m.put("eos_token_id", eosTokenId);
        m.put("pad_token_id", padTokenId);
        m.put("torch_dtype", torchDtype);
        if (hiddenActivation != null) m.put("hidden_activation", hiddenActivation);
        if (attentionDropout != 0.0) m.put("attention_dropout", attentionDropout);
        if (attnLogitSoftcap != 0.0) m.put("attn_logit_softcap", attnLogitSoftcap);
        if (finalLogitSoftcap != 0.0) m.put("final_logit_softcap", finalLogitSoftcap);
        if (queryPreAttnScalar > 0) m.put("query_pre_attn_scalar", queryPreAttnScalar);
        if (useBidirectionalAttention) m.put("use_bidirectional_attention", true);
        if (slidingWindow > 0) m.put("sliding_window", slidingWindow);
        if (layerTypes != null && !layerTypes.isEmpty()) m.put("layer_types", layerTypes);
        if (ropeScaling != null && !ropeScaling.isEmpty()) m.put("rope_scaling", ropeScaling);
        if (initializerRange != 0.02) m.put("initializer_range", initializerRange);
        if (useSlidingWindow) m.put("use_sliding_window", true);
        if (numLocalExperts > 0) m.put("num_local_experts", numLocalExperts);
        if (numExpertsPerTok > 0) m.put("num_experts_per_tok", numExpertsPerTok);
        if (mambaDConv > 0) m.put("mamba_d_conv", mambaDConv);
        if (mambaDState > 0) m.put("mamba_d_state", mambaDState);
        if (mambaExpand > 0) m.put("mamba_expand", mambaExpand);
        m.putAll(extra);
        return m;
    }

    /** Attention head dimension (explicit or derived as hidden/heads). */
    public int headDim() {
        return headDim > 0 ? headDim : (numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0);
    }

    public ModelType modelType() { return modelType; }
    public int vocabSize() { return vocabSize; }
    public int hiddenSize() { return hiddenSize; }
    public int intermediateSize() { return intermediateSize; }
    public int numHiddenLayers() { return numHiddenLayers; }
    public int numAttentionHeads() { return numAttentionHeads; }
    public int numKeyValueHeads() { return numKeyValueHeads; }
    public int maxPositionEmbeddings() { return maxPositionEmbeddings; }
    public double rmsNormEps() { return rmsNormEps; }
    public double layerNormEps() { return layerNormEps; }
    public double ropeTheta() { return ropeTheta; }
    public boolean tieWordEmbeddings() { return tieWordEmbeddings; }
    /** Qwen2 uses attention bias on q/k/v; Qwen3/Llama typically do not. */
    public boolean attentionBias() { return attentionBias; }
    public int bosTokenId() { return bosTokenId; }
    public int eosTokenId() { return eosTokenId; }
    public int padTokenId() { return padTokenId; }
    public String torchDtype() { return torchDtype; }
    public Map<String, Object> extra() { return extra; }

    // ---- Convenience accessors over the `extra` map for downstream model code ----
    // These get/set values by HF key so modeling files can read whatever each
    // architecture stores there without needing every config type to know about
    // every model. Falls back to a sensible default when the key is absent.

    /** Number of labels for the classification head (HF "num_labels"). */
    public int numLabels() { return extraInt("num_labels", 2); }
    public PretrainedConfig numLabels(int v) { extra.put("num_labels", v); return this; }

    /** Transformer hidden / model dimension (HF "d_model" — used by T5, BART, MBart, M2M100, NLLB). */
    public int dModel() { return extraInt("d_model", hiddenSize); }
    public PretrainedConfig dModel(int v) { extra.put("d_model", v); return this; }

    /** Vision Transformer / Beit / DeiT patch size (HF "patch_size"). */
    public int patchSize() { return extraInt("patch_size", 16); }
    public PretrainedConfig patchSize(int v) { extra.put("patch_size", v); return this; }

    /** GPT-2 / ImageGPT main embedding width (HF "n_embd"). */
    public int n_embd() { return extraInt("n_embd", hiddenSize); }

    /** GPT-2 / ImageGPT feed-forward inner dimension (HF "n_inner"). */
    public int n_inner() {
        Object v = extra.get("n_inner");
        if (v instanceof Number n) return n.intValue();
        if (v != null) return Integer.parseInt(String.valueOf(v));
        return 4 * hiddenSize;
    }

    /** Generic hidden_size (alias of hiddenSize() but spelled like HF key). */
    public int hidden_size() { return hiddenSize; }

    /** Embedding dimension (HF "embedding_size" — Albert). */
    public int embeddingSize() {
        Object v = extra.get("embedding_size");
        if (v instanceof Number n) return n.intValue();
        if (v != null) return Integer.parseInt(String.valueOf(v));
        return hiddenSize;
    }

    /** Projection output dim for CLIP-style architectures. */
    public int projectionDim() { return extraInt("projection_dim", hiddenSize); }

    // ========================================================================
    // Vision-language (VL) configuration
    // ========================================================================

    /**
     * Whether this checkpoint declares a vision tower ({@code vision_config} /
     * {@code vision_tower_config} present in {@code config.json}).
     *
     * <p>Used by {@code AutoModelForMultimodalLM} to decide whether the model
     * must be constructed as a conditional-generation (vision + LM) module
     * rather than a plain causal LM.
     */
    public boolean hasVisionConfig() {
        if (extra.containsKey("vision_config") || extra.containsKey("vision_tower_config")) {
            return true;
        }
        Object mt = extra.get("model_type");
        if (mt == null) return false;
        String t = String.valueOf(mt).toLowerCase(Locale.ROOT);
        return t.contains("_vl") || t.contains("vl_") || t.contains("vision")
                || t.contains("llava") || t.contains("omni") || t.contains("multimodal");
    }

    /**
     * Raw vision sub-config map (HF {@code vision_config}), or {@code null}.
     */
    @SuppressWarnings("unchecked")
    public Map<String, Object> visionConfig() {
        Object v = extra.get("vision_config");
        if (!(v instanceof Map<?, ?> raw)) return null;
        Map<String, Object> out = new LinkedHashMap<>();
        for (Map.Entry<?, ?> e : raw.entrySet()) {
            if (e.getKey() != null) out.put(String.valueOf(e.getKey()), e.getValue());
        }
        return out;
    }

    /**
     * Vision full-attention block indices (HF {@code vision_config.fullatt_block_indexes}).
     * Qwen3-VL 2B uses full attention at layers 7, 15, 23, 31; Qwen3-VL 4B at 8, 16, 24.
     */
    /** Vision transformer hidden size (HF {@code vision_config.hidden_size}). */
    public int visionHiddenSize() { return visionInt("hidden_size", 0); }

    /** Vision transformer depth (HF {@code vision_config.depth} / {@code num_hidden_layers}). */
    public int visionDepth() {
        int v = visionInt("depth", 0);
        return v > 0 ? v : visionInt("num_hidden_layers", 0);
    }

    /** Vision attention head count. */
    public int visionNumHeads() { return visionInt("num_heads", 0); }

    /** Vision patch size (Qwen-VL: 14; Qwen3-VL: 16). */
    public int visionPatchSize() { return visionInt("patch_size", 14); }

    /** Vision temporal patch size (Qwen3-VL: 2). */
    public int visionTemporalPatchSize() { return visionInt("temporal_patch_size", 2); }

    /** Spatial merge unit (Qwen-VL: 2 → each merged token covers 2×2 patches). */
    public int visionSpatialMergeSize() { return visionInt("spatial_merge_size", 2); }

    /** Vision intermediate (MLP) size. */
    public int visionIntermediateSize() { return visionInt("intermediate_size", 0); }

    /** Full-resolution image size for the vision tower (0 → dynamic resolution). */
    public int visionImageSize() { return visionInt("image_size", 0); }

    /** Depth of the Qwen-VL vision attention (per-block heads). */
    public int visionNumPositionEmbeddings() { return visionInt("num_position_embeddings", 0); }

    private int visionInt(String key, int def) {
        Map<String, Object> vc = visionConfig();
        if (vc == null) return def;
        Object v = vc.get(key);
        if (v instanceof Number n) return n.intValue();
        if (v == null) return def;
        String s = String.valueOf(v).trim();
        if (s.isEmpty() || "null".equalsIgnoreCase(s)) return def;
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return (int) Double.parseDouble(s);
        }
    }

    /**
     * Image placeholder token id (HF {@code image_token_id} / {@code image_token_index}).
     * Used to locate the slots where vision features must be merged into the
     * language-model embedding sequence.
     */
    public int imageTokenId() {
        int v = extraInt("image_token_id", -1);
        if (v >= 0) return v;
        v = extraInt("image_token_index", -1);
        return v;
    }

    /**
     * Video placeholder token id (HF {@code video_token_id} / {@code video_token_index}).
     */
    public int videoTokenId() {
        int v = extraInt("video_token_id", -1);
        if (v >= 0) return v;
        return extraInt("video_token_index", -1);
    }

    /**
     * Vision→LM projection output dim (HF {@code vision_config.out_hidden_size} /
     * {@code projector_hidden_act}). Defaults to the LM hidden size.
     */
    public int visionOutputHiddenSize() {
        int v = visionInt("out_hidden_size", 0);
        return v > 0 ? v : hiddenSize;
    }

    /**
     * Whether the vision tower is a 3-D (video) conv patch-embed
     * (Qwen3-VL) rather than a 2-D conv (Qwen2-VL).
     */
    public boolean visionUsesTemporalPatch() {
        return visionTemporalPatchSize() > 1;
    }

    /**
     * Flatten a nested {@code vision_config} into top-level {@code vision_*}
     * keys so that weight binding and model construction can read them without
     * knowing each architecture's nesting convention.
     */
    public static Map<String, Object> flattenVisionConfig(Map<String, Object> m) {
        if (m == null) return m;
        Object vc = m.get("vision_config");
        if (!(vc instanceof Map<?, ?> raw)) return m;
        Map<String, Object> out = new LinkedHashMap<>(m);
        for (Map.Entry<?, ?> e : raw.entrySet()) {
            if (e.getKey() == null) continue;
            String k = String.valueOf(e.getKey());
            if (k.startsWith("vision_")) continue;
            out.put("vision_" + k, e.getValue());
        }
        return out;
    }

    /** Hidden sizes for hierarchical / ConvNext models. Returns int[]{}. */
    public int[] hiddenSizes() {
        Object v = extra.get("hidden_sizes");
        if (v instanceof List<?> list) {
            int[] out = new int[list.size()];
            for (int i = 0; i < list.size(); i++) out[i] = extraInt("hidden_sizes[" + i + "]", 0);
            // Re-read raw since extraInt would rekey...
            for (int i = 0; i < list.size(); i++) {
                Object item = list.get(i);
                if (item instanceof Number n) out[i] = n.intValue();
                else if (item != null) out[i] = Integer.parseInt(String.valueOf(item));
            }
            return out;
        }
        return new int[0];
    }

    private int extraInt(String key, int dflt) {
        Object v = extra.get(key);
        if (v instanceof Number n) return n.intValue();
        if (v != null) return Integer.parseInt(String.valueOf(v));
        return dflt;
    }

    // ---- Gemma-specific getters ----
    public String hiddenActivation() { return hiddenActivation; }
    public double attentionDropout() { return attentionDropout; }
    public double attnLogitSoftcap() { return attnLogitSoftcap; }
    public double finalLogitSoftcap() { return finalLogitSoftcap; }
    public int queryPreAttnScalar() { return queryPreAttnScalar; }
    public boolean useBidirectionalAttention() { return useBidirectionalAttention; }
    public int slidingWindow() { return slidingWindow; }
    public List<String> layerTypes() { return layerTypes; }
    public Map<String, Object> ropeScaling() { return ropeScaling; }
    public double initializerRange() { return initializerRange; }
    public boolean useSlidingWindow() { return useSlidingWindow; }
    public int numLocalExperts() { return numLocalExperts; }
    public int numExpertsPerTok() { return numExpertsPerTok; }
    public int mambaDConv() { return mambaDConv; }
    public int mambaDState() { return mambaDState; }
    public int mambaExpand() { return mambaExpand; }

    // ========================================================================
    // Qwen-VL specific accessors (vision tower + multimodal RoPE)
    // ========================================================================

    /**
     * Vision attention window size in <b>pixels</b> (HF {@code vision_config.window_size}).
     *
     * <p>Qwen2.5-VL default: {@code 112}.  The effective window in merged-token
     * units is {@code window_size / spatial_merge_size / patch_size}.
     */
    public int visionWindowSize() { return visionInt("window_size", 0); }

    /**
     * Indices of the vision blocks that use <b>full</b> attention instead of
     * windowed attention (HF {@code vision_config.fullatt_block_indexes}).
     *
     * <p>Qwen2.5-VL default: {@code [7, 15, 23, 31]}.  Returns an empty array
     * when the config does not declare it.
     */
    public int[] visionFullattBlockIndexes() {
        Map<String, Object> vc = visionConfig();
        if (vc == null) return new int[0];
        Object v = vc.get("fullatt_block_indexes");
        if (!(v instanceof List<?> list)) return new int[0];
        int[] out = new int[list.size()];
        int n = 0;
        for (Object o : list) {
            try {
                out[n++] = (int) Double.parseDouble(String.valueOf(o));
            } catch (NumberFormatException ignored) {
            }
        }
        if (n == out.length) return out;
        int[] trimmed = new int[n];
        System.arraycopy(out, 0, trimmed, 0, n);
        return trimmed;
    }

    /**
     * Number of temporal tokens generated per second of video
     * (HF {@code vision_config.tokens_per_second}).  Default: {@code 2}.
     */
    public int visionTokensPerSecond() {
        int v = visionInt("tokens_per_second", 0);
        return v > 0 ? v : 2;
    }

    /**
     * Multimodal RoPE section sizes (HF {@code rope_scaling.mrope_section}).
     *
     * <p>Qwen2-VL / Qwen2.5-VL default: {@code [16, 24, 24]}.  Returns
     * {@code null} when the model does not use mRoPE.
     */
    public int[] mropeSection() {
        Map<String, Object> rs = ropeScaling;
        if (rs == null) rs = ropeScaling();
        if (rs == null) return null;
        Object v = rs.get("mrope_section");
        if (!(v instanceof List<?> list)) return null;
        int[] out = new int[list.size()];
        int n = 0;
        for (Object o : list) {
            try {
                out[n++] = (int) Double.parseDouble(String.valueOf(o));
            } catch (NumberFormatException ignored) {
            }
        }
        if (n != out.length || n == 0) return null;
        return out;
    }

    /**
     * RoPE base of the <b>vision</b> tower (HF {@code vision_config.rope_theta}).
     *
     * <p>The vision tower uses an axial 2-D RoPE with its own theta; it falls
     * back to the language-model theta when not declared.
     */
    public double visionRopeTheta() {
        Map<String, Object> vc = visionConfig();
        if (vc != null) {
            Object v = vc.get("rope_theta");
            if (v instanceof Number n) return n.doubleValue();
            if (v != null) {
                try {
                    return Double.parseDouble(String.valueOf(v));
                } catch (NumberFormatException ignored) {
                }
            }
        }
        return ropeTheta;
    }

    /**
     * RoPE scaling type (HF {@code rope_scaling.type} / {@code rope_scaling.rope_type}).
     *
     * <p>Returns {@code "default"} when the model uses plain RoPE, and
     * {@code "mrope"} for the multimodal 3-D variant.
     */
    public String ropeScalingType() {
        Map<String, Object> rs = ropeScaling;
        if (rs == null) rs = ropeScaling();
        if (rs == null) return "default";
        Object t = rs.get("rope_type");
        if (t == null) t = rs.get("type");
        if (t == null) return "default";
        String s = String.valueOf(t).toLowerCase(Locale.ROOT);
        return s.isEmpty() ? "default" : s;
    }

    /** True when the language model uses multimodal (3-D) RoPE. */
    public boolean usesMrope() {
        return "mrope".equals(ropeScalingType()) && mropeSection() != null;
    }

    /** True when config looks like Qwen3 (model_type=qwen3 or architectures contain Qwen3). */
    public boolean isQwen3() {
        Object mt = extra.get("model_type");
        if (mt != null && String.valueOf(mt).toLowerCase(Locale.ROOT).contains("qwen3")) return true;
        Object archs = extra.get("architectures");
        if (archs instanceof List<?> list) {
            for (Object a : list) {
                if (String.valueOf(a).toLowerCase(Locale.ROOT).contains("qwen3")) return true;
            }
        }
        return false;
    }

    /** True when config looks like Gemma (any flavor). */
    public boolean isGemma() {
        return modelType == ModelType.GEMMA || modelType == ModelType.GEMMA2 || modelType == ModelType.GEMMA3;
    }

    /** True when model_type is Gemma (v1). */
    public boolean isGemma1() {
        return modelType == ModelType.GEMMA;
    }

    /** True when model_type is Gemma2. */
    public boolean isGemma2() {
        return modelType == ModelType.GEMMA2;
    }

    /** True when model_type is Gemma3. */
    public boolean isGemma3() {
        return modelType == ModelType.GEMMA3;
    }

    /** True when model_type is Phi3 family. */
    public boolean isPhi3() {
        return modelType == ModelType.PHI3;
    }

    /** True when model is MoE (Mixtral, DeepSeek-MoE, etc.). */
    public boolean isMoE() {
        return numLocalExperts > 0;
    }

    /** True when explicit per-layer attention types are configured (Gemma3). */
    public boolean hasLayerTypes() {
        return layerTypes != null && !layerTypes.isEmpty();
    }

    /** True when sliding-window attention is configured. */
    public boolean hasSlidingWindow() {
        return slidingWindow > 0 || useSlidingWindow;
    }

    /** True when RoPE scaling is configured (extended context). */
    public boolean hasRopeScaling() {
        return ropeScaling != null && !ropeScaling.isEmpty();
    }

    private static ModelType parseType(String s) {
        if (s == null) return ModelType.GENERIC;
        String t = s.toLowerCase(Locale.ROOT);
        if (t.contains("gpt2") || t.equals("gpt")) return ModelType.GPT2;
        if (t.contains("llama")) return ModelType.LLAMA;
        if (t.contains("qwen3")) return ModelType.QWEN3;
        if (t.contains("qwen")) return ModelType.QWEN;
        if (t.contains("mistral")) return ModelType.MISTRAL;
        if (t.contains("mixtral")) return ModelType.MIXTRAL;
        if (t.contains("glm") || t.contains("chatglm")) return ModelType.GLM;
        if (t.contains("bert")) return ModelType.BERT;
        if (t.contains("gemma3")) return ModelType.GEMMA3;
        if (t.contains("gemma2")) return ModelType.GEMMA2;
        if (t.contains("gemma")) return ModelType.GEMMA;
        if (t.contains("phi3")) return ModelType.PHI3;
        if (t.contains("phi")) return ModelType.PHI;
        if (t.contains("starcoder2")) return ModelType.STARCODER2;
        if (t.contains("falcon")) return ModelType.FALCON;
        if (t.contains("bloom")) return ModelType.BLOOM;
        if (t.contains("mpt")) return ModelType.MPT;
        if (t.contains("deepseek")) return ModelType.DEEPSEEK;
        try {
            return ModelType.valueOf(t.toUpperCase(Locale.ROOT));
        } catch (Exception e) {
            return ModelType.GENERIC;
        }
    }

    /** HF often uses int or [int,…] for special token ids — take the first. */
    private static Object firstNumber(Object o) {
        if (o instanceof List<?> list && !list.isEmpty()) return list.get(0);
        return o;
    }

    private static int asInt(Object o) {
        if (o == null) return 0;
        if (o instanceof Number n) return n.intValue();
        String s = String.valueOf(o).trim();
        if (s.isEmpty() || "null".equalsIgnoreCase(s) || "none".equalsIgnoreCase(s)) return 0;
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            // HF configs occasionally store numeric values as strings ("28") or
            // as floating point ("28.0"); fall back to double parsing.
            try {
                return (int) Double.parseDouble(s);
            } catch (NumberFormatException e2) {
                throw e;
            }
        }
    }

    private static double asDouble(Object o) {
        if (o == null) return 0.0;
        if (o instanceof Number n) return n.doubleValue();
        String s = String.valueOf(o).trim();
        if (s.isEmpty() || "null".equalsIgnoreCase(s) || "none".equalsIgnoreCase(s)) return 0.0;
        return Double.parseDouble(s);
    }

    private static boolean asBool(Object o) {
        if (o == null) return false;
        if (o instanceof Boolean b) return b;
        String s = String.valueOf(o).trim();
        if ("null".equalsIgnoreCase(s) || "none".equalsIgnoreCase(s)) return false;
        return Boolean.parseBoolean(s);
    }

    public static final class Builder {
        private ModelType modelType = ModelType.GPT2;
        private int vocabSize = 50257;
        private int hiddenSize = 768;
        private int intermediateSize = 0;
        private int numHiddenLayers = 12;
        private int numAttentionHeads = 12;
        private boolean numAttentionHeadsExplicit = false;
        private int numKeyValueHeads = 0;
        private int headDim = 0;
        private int maxPositionEmbeddings = 1024;
        private double rmsNormEps = 1e-6;
        private double layerNormEps = 1e-5;
        private double ropeTheta = 10000.0;
        private boolean tieWordEmbeddings = true;
        private boolean attentionBias = false;
        private int bosTokenId = 50256;
        private int eosTokenId = 50256;
        private int padTokenId = 50256;
        private String torchDtype = "float32";
        private final Map<String, Object> extra = new LinkedHashMap<>();
        // Gemma / advanced fields
        private String hiddenActivation = null;
        private double attentionDropout = 0.0;
        private double attnLogitSoftcap = 0.0;
        private double finalLogitSoftcap = 0.0;
        private int queryPreAttnScalar = 0;
        private boolean useBidirectionalAttention = false;
        private int slidingWindow = 0;
        private List<String> layerTypes = null;
        private Map<String, Object> ropeScaling = null;
        private double initializerRange = 0.02;
        private int numLocalExperts = 0;
        private int numExpertsPerTok = 0;
        private boolean useSlidingWindow = false;
        private int mambaDConv = 0;
        private int mambaDState = 0;
        private int mambaExpand = 0;

        public Builder modelType(ModelType modelType) { this.modelType = modelType; return this; }
        public Builder vocabSize(int vocabSize) { this.vocabSize = vocabSize; return this; }
        public Builder hiddenSize(int hiddenSize) { this.hiddenSize = hiddenSize; return this; }
        public Builder intermediateSize(int intermediateSize) { this.intermediateSize = intermediateSize; return this; }
        public Builder numHiddenLayers(int numHiddenLayers) { this.numHiddenLayers = numHiddenLayers; return this; }
        public Builder numAttentionHeads(int numAttentionHeads) { this.numAttentionHeads = numAttentionHeads; return this; }
        public Builder numKeyValueHeads(int numKeyValueHeads) { this.numKeyValueHeads = numKeyValueHeads; return this; }
        public Builder headDim(int headDim) { this.headDim = headDim; return this; }
        public Builder maxPositionEmbeddings(int maxPositionEmbeddings) { this.maxPositionEmbeddings = maxPositionEmbeddings; return this; }
        public Builder rmsNormEps(double rmsNormEps) { this.rmsNormEps = rmsNormEps; return this; }
        public Builder layerNormEps(double layerNormEps) { this.layerNormEps = layerNormEps; return this; }
        public Builder ropeTheta(double ropeTheta) { this.ropeTheta = ropeTheta; return this; }
        public Builder tieWordEmbeddings(boolean tieWordEmbeddings) { this.tieWordEmbeddings = tieWordEmbeddings; return this; }
        public Builder attentionBias(boolean attentionBias) { this.attentionBias = attentionBias; return this; }
        public Builder bosTokenId(int bosTokenId) { this.bosTokenId = bosTokenId; return this; }
        public Builder eosTokenId(int eosTokenId) { this.eosTokenId = eosTokenId; return this; }
        public Builder padTokenId(int padTokenId) { this.padTokenId = padTokenId; return this; }
        public Builder torchDtype(String torchDtype) { this.torchDtype = torchDtype; return this; }
        public Builder extra(String k, Object v) { this.extra.put(k, v); return this; }
        public Builder hiddenActivation(String v) { this.hiddenActivation = v; return this; }
        public Builder attentionDropout(double v) { this.attentionDropout = v; return this; }
        public Builder attnLogitSoftcap(double v) { this.attnLogitSoftcap = v; return this; }
        public Builder finalLogitSoftcap(double v) { this.finalLogitSoftcap = v; return this; }
        public Builder queryPreAttnScalar(int v) { this.queryPreAttnScalar = v; return this; }
        public Builder useBidirectionalAttention(boolean v) { this.useBidirectionalAttention = v; return this; }
        public Builder slidingWindow(int v) { this.slidingWindow = v; return this; }
        public Builder layerTypes(List<String> v) { this.layerTypes = v; return this; }
        public Builder ropeScaling(Map<String, Object> v) { this.ropeScaling = v; return this; }
        public Builder initializerRange(double v) { this.initializerRange = v; return this; }
        public Builder numLocalExperts(int v) { this.numLocalExperts = v; return this; }
        public Builder numExpertsPerTok(int v) { this.numExpertsPerTok = v; return this; }
        public Builder useSlidingWindow(boolean v) { this.useSlidingWindow = v; return this; }
        public Builder mambaDConv(int v) { this.mambaDConv = v; return this; }
        public Builder mambaDState(int v) { this.mambaDState = v; return this; }
        public Builder mambaExpand(int v) { this.mambaExpand = v; return this; }

        public PretrainedConfig build() {
            return new PretrainedConfig(this);
        }
    }

    @Override
    public String toString() {
        return "PretrainedConfig{" + modelType + ", d=" + hiddenSize
                + ", L=" + numHiddenLayers + ", H=" + numAttentionHeads
                + ", V=" + vocabSize + "}";
    }
}
