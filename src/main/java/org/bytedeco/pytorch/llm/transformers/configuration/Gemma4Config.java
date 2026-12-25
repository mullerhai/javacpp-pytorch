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
package org.bytedeco.pytorch.llm.transformers.configuration;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * HuggingFace {@code Gemma4Config} (transformers 5.27.1) — Google Gemma 4
 * multimodal (text / vision / audio) decoder-only architecture.
 *
 * <p>Reference: transformers/models/gemma4/configuration_gemma4.py</p>
 */
public final class Gemma4Config extends Config {

    public static final String MODEL_TYPE = "gemma4";

    public Gemma4Config(PretrainedConfig base) {
        super(base);
    }

    // ---- Gemma4TextConfig ----
    public int headDim() { return intKey("head_dim", 256); }
    public String hiddenActivation() { return strKey("hidden_activation", "gelu_pytorch_tanh"); }
    public int slidingWindow() { return intKey("sliding_window", 512); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public boolean attentionBias() { return base().extra().containsKey("attention_bias")
            ? boolKey("attention_bias", false) : false; }
    public List<String> layerTypes() { return stringList("layer_types"); }
    public Map<String, Object> ropeParameters() {
        Object rp = base().extra().get("rope_parameters");
        if (rp instanceof Map<?, ?> raw) return stringKeyMap(raw);
        return Map.of(
                "sliding_attention", Map.of("rope_type", "default", "rope_theta", 10000.0),
                "full_attention", Map.of("rope_type", "proportional", "partial_rotary_factor", 0.25, "rope_theta", 1000000.0));
    }
    public int vocabSizePerLayerInput() { return intKey("vocab_size_per_layer_input", 262144); }
    public int hiddenSizePerLayerInput() { return intKey("hidden_size_per_layer_input", 256); }
    public boolean attentionKEqV() { return boolKey("attention_k_eq_v", false); }
    public int numKvSharedLayers() { return intKey("num_kv_shared_layers", 0); }
    public boolean enableMoeBlock() { return boolKey("enable_moe_block", false); }
    public boolean useDoubleWideMlp() { return boolKey("use_double_wide_mlp", false); }
    public Integer numExperts() { return optInt("num_experts"); }
    public Integer topKExperts() { return optInt("top_k_experts"); }
    public Integer moeIntermediateSize() { return optInt("moe_intermediate_size"); }
    public Map<String, Object> perLayerConfig() {
        Object v = base().extra().get("per_layer_config");
        if (v instanceof Map<?, ?> raw) return stringKeyMap(raw);
        return Map.of("05", Map.of("head_dim", 512), "11", Map.of("head_dim", 512),
                "17", Map.of("head_dim", 512), "23", Map.of("head_dim", 512), "29", Map.of("head_dim", 512));
    }

    // ---- Gemma4VisionConfig ----
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 768; }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 3072; }
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 16; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 12; }
    public int visionPatchSize() { return visInt("patch_size", 16); }
    public int visionPoolingKernelSize() { return visInt("pooling_kernel_size", 3); }
    public int visionPositionEmbeddingSize() { return visInt("position_embedding_size", 10240); }
    public boolean visionUseClippedLinears() { return visBool("use_clipped_linears", false); }
    public boolean visionStandardize() { return visBool("standardize", false); }
    public String visionHiddenActivation() { return visStr("hidden_activation", "gelu_pytorch_tanh"); }

    // ---- Gemma4AudioConfig ----
    public int audioHiddenSize() { return audInt("hidden_size", 1024); }
    public int audioNumHiddenLayers() { return audInt("num_hidden_layers", 12); }
    public int audioNumAttentionHeads() { return audInt("num_attention_heads", 8); }
    public int audioOutputProjDims() { return audInt("output_proj_dims", 1536); }
    public int audioConvKernelSize() { return audInt("conv_kernel_size", 5); }
    public double audioResidualWeight() { return audDouble("residual_weight", 0.5); }
    public int audioAttentionChunkSize() { return audInt("attention_chunk_size", 12); }
    public int audioAttentionContextLeft() { return audInt("attention_context_left", 13); }
    public int audioAttentionContextRight() { return audInt("attention_context_right", 0); }
    public double audioAttentionLogitCap() { return audDouble("attention_logit_cap", 50.0); }
    public double audioAttentionInvalidLogitsValue() { return audDouble("attention_invalid_logits_value", -1e9); }
    public boolean audioUseClippedLinears() { return audBool("use_clipped_linears", true); }
    public List<Long> audioSubsamplingConvChannels() {
        Object v = audRaw("subsampling_conv_channels");
        if (v instanceof List<?> list) {
            List<Long> out = new ArrayList<>();
            for (Object o : list) if (o instanceof Number n) out.add(n.longValue());
            return out;
        }
        return List.of(128L, 32L);
    }

    // ---- Multimodal special token ids ----
    public int boiTokenId() { return intKey("boi_token_id", 255999); }
    public int eoiTokenId() { return intKey("eoi_token_id", 258882); }
    public int imageTokenId() { return intKey("image_token_id", 258880); }
    public int videoTokenId() { return intKey("video_token_id", 258884); }
    public int boaTokenId() { return intKey("boa_token_id", 256000); }
    public int eoaTokenIndex() { return intKey("eoa_token_index", 258883); }
    public int audioTokenId() { return intKey("audio_token_id", 258881); }

    private Object subRaw(String subPrefix, String k) {
        Map<String, Object> vc = "vision_".equals(subPrefix) ? base().visionConfig()
                : "audio_".equals(subPrefix) ? subConfig("audio_config") : null;
        if (vc != null && vc.containsKey(k)) return vc.get(k);
        return base().extra().get(subPrefix + k);
    }
    private Map<String, Object> subConfig(String k) {
        Object v = base().extra().get(k);
        if (v instanceof Map<?, ?> raw) return stringKeyMap(raw);
        return null;
    }
    private Object visRaw(String k) { return subRaw("vision_", k); }
    private Object audRaw(String k) { return subRaw("audio_", k); }
    private int visInt(String k, int f) { return toInt(visRaw(k), f); }
    private String visStr(String k, String f) { Object v = visRaw(k); return v == null ? f : String.valueOf(v); }
    private boolean visBool(String k, boolean f) { Object v = visRaw(k); return v instanceof Boolean b ? b : f; }
    private int audInt(String k, int f) { return toInt(audRaw(k), f); }
    private double audDouble(String k, double f) { return toDouble(audRaw(k), f); }
    private boolean audBool(String k, boolean f) { Object v = audRaw(k); return v instanceof Boolean b ? b : f; }
    private static int toInt(Object v, int f) {
        if (v instanceof Number n) return n.intValue();
        if (v != null) try { return Integer.parseInt(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return f;
    }
    private static double toDouble(Object v, double f) {
        if (v instanceof Number n) return n.doubleValue();
        if (v != null) try { return Double.parseDouble(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return f;
    }
    private static Map<String, Object> stringKeyMap(Map<?, ?> raw) {
        Map<String, Object> out = new java.util.LinkedHashMap<>();
        for (Map.Entry<?, ?> e : raw.entrySet()) if (e.getKey() != null) out.put(String.valueOf(e.getKey()), e.getValue());
        return out;
    }
    private int intKey(String k, int f) { return toInt(base().extra().get(k), f); }
    private double doubleKey(String k, double f) { return toDouble(base().extra().get(k), f); }
    private boolean boolKey(String k, boolean f) { Object v = base().extra().get(k); return v instanceof Boolean b ? b : f; }
    private String strKey(String k, String f) { Object v = base().extra().get(k); return v == null ? f : String.valueOf(v); }
    private Integer optInt(String k) { Object v = base().extra().get(k); return v instanceof Number n ? n.intValue() : null; }
    private List<String> stringList(String k) {
        Object v = base().extra().get(k);
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        return List.of();
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return Gemma4Config.class; }
}
