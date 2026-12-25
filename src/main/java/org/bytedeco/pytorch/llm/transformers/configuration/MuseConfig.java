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
 * HuggingFace {@code MuseGlimmerConfig} and {@code MuseSparkConfig}
 * (transformers 5.27.1) — Meta Muse multimodal family (Glimmer: dense text +
 * 50-layer vision; Spark: MoE text + vision + audio).
 *
 * <p>References:
 * transformers/models/muse_glimmer/configuration_muse_glimmer.py
 * transformers/models/muse_spark/configuration_muse_spark.py</p>
 */
public final class MuseConfig extends Config {

    public static final String MODEL_TYPE = "muse_glimmer";

    public MuseConfig(PretrainedConfig base) {
        super(base);
    }

    // ---- Text ----
    public int headDim() { return intKey("head_dim", 128); }
    public int slidingWindow() { return intKey("sliding_window", 2048); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public boolean attentionBias() { return base().extra().containsKey("attention_bias")
            ? boolKey("attention_bias", false) : false; }
    public String hiddenActivation() { return strKey("hidden_activation", "silu"); }
    public Double finalLogitSoftcapping() {
        Object v = base().extra().get("final_logit_softcapping");
        if (v == null) return 20.0;
        return v instanceof Number n ? n.doubleValue() : null;
    }
    public double qkScaleFactor() { return doubleKey("qk_scale_factor", 3.87); }
    public double outputMultiplier() { return doubleKey("output_multiplier", 0.19611613513818404); }
    public double postNormEps() { return doubleKey("post_norm_eps", 1e-8); }
    public List<Double> layerRopeTheta() {
        Object v = base().extra().get("layer_rope_theta");
        if (v instanceof List<?> list) {
            List<Double> out = new ArrayList<>();
            for (Object o : list) if (o instanceof Number n) out.add(n.doubleValue());
            return out;
        }
        return List.of();
    }
    public List<String> layerTypes() { return stringList("layer_types"); }
    public List<String> mlpLayerTypes() { return stringList("mlp_layer_types"); }

    // ---- Muse Spark text MoE ----
    public int moeIntermediateSize() { return intKey("moe_intermediate_size", 4096); }
    public int moeHiddenSize() { return intKey("moe_hidden_size", 4096); }
    public int numLocalExperts() { return intKey("num_local_experts", 256); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 8); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 1.0); }
    public double residualGateTemperature() { return doubleKey("residual_gate_temperature", 0.3); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }

    // ---- Vision (50 layers, 1536 hidden, 16 heads) ----
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 50; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1536; }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 8960; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public int visionPatchSize() { return visInt("patch_size", 14); }
    public int visionPosEmbHeight() { return visInt("pos_emb_height", 32); }
    public int visionPosEmbWidth() { return visInt("pos_emb_width", 32); }
    public int visionPatchTemporal() { return visInt("patch_temporal", 2); }
    public int visionMergeSize() { return visInt("merge_size", 2); }
    public int visionMaxPositionEmbeddings() { return visInt("max_position_embeddings", 1024); }
    public double visionLayerNormEps() { return visDouble("layer_norm_eps", 1e-5); }
    public String visionHiddenAct() { return visStr("hidden_act", "gelu"); }
    public List<String> visionLayerTypes() {
        Object v = visRaw("layer_types");
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        List<String> out = new ArrayList<>(50);
        for (int i = 0; i < 50; i++) out.add((i % 4 == 3 || i == 49) ? "full_attention" : "window_attention");
        return out;
    }

    // ---- Muse Spark audio_config ----
    public List<Long> audioPatchSizes() { return longList(subConfig("audio_config"), "patch_sizes", List.of(16L, 6L, 5L, 4L)); }
    public List<Long> audioHiddenSizes() { return longList(subConfig("audio_config"), "hidden_sizes", List.of(256L, 512L, 1024L, 2048L)); }
    public List<Long> audioDepths() { return longList(subConfig("audio_config"), "depths", List.of(2L, 2L, 2L, 2L)); }
    public int audioNumHiddenLayers() { return subInt("audio_config", "num_hidden_layers", 4); }
    public double audioMlpRatio() { return subDouble("audio_config", "mlp_ratio", 4.0); }
    public int audioConvKernelSize() { return subInt("audio_config", "conv_kernel_size", 7); }
    public String audioHiddenAct() { return subStr("audio_config", "hidden_act", "gelu"); }
    public int audioOutHiddenSize() { return subInt("audio_config", "out_hidden_size", 8192); }

    // ---- Top-level multimodal projection / special tokens ----
    public int outHiddenSize() { return intKey("out_hidden_size", 6144); }
    public int projectorHiddenSize() { return intKey("projector_hidden_size", 4096); }
    public String projectorHiddenAct() { return strKey("projector_hidden_act", "gelu"); }
    public int imageTokenId() { return intKey("image_token_id", 200092); }
    public int videoTokenId() { return intKey("video_token_id", 200091); }
    public int audioTokenId() { return intKey("audio_token_id", 200038); }

    private Map<String, Object> subConfig(String k) {
        Object v = base().extra().get(k);
        if (v instanceof Map<?, ?> raw) {
            Map<String, Object> out = new java.util.LinkedHashMap<>();
            for (Map.Entry<?, ?> e : raw.entrySet()) if (e.getKey() != null) out.put(String.valueOf(e.getKey()), e.getValue());
            return out;
        }
        return null;
    }
    private Object visRaw(String k) {
        Map<String, Object> vc = base().visionConfig();
        if (vc != null && vc.containsKey(k)) return vc.get(k);
        return base().extra().get("vision_" + k);
    }
    private int visInt(String k, int f) { return toInt(visRaw(k), f); }
    private double visDouble(String k, double f) { return toDouble(visRaw(k), f); }
    private String visStr(String k, String f) { Object v = visRaw(k); return v == null ? f : String.valueOf(v); }
    private int subInt(String cfg, String k, int f) { return toInt(subVal(cfg, k), f); }
    private double subDouble(String cfg, String k, double f) { return toDouble(subVal(cfg, k), f); }
    private String subStr(String cfg, String k, String f) { Object v = subVal(cfg, k); return v == null ? f : String.valueOf(v); }
    private Object subVal(String cfg, String k) {
        Map<String, Object> m = subConfig(cfg);
        return m == null ? null : m.get(k);
    }
    private static List<Long> longList(Map<String, Object> m, String k, List<Long> fallback) {
        if (m == null) return fallback;
        Object v = m.get(k);
        if (v instanceof List<?> list) {
            List<Long> out = new ArrayList<>();
            for (Object o : list) if (o instanceof Number n) out.add(n.longValue());
            return out;
        }
        return fallback;
    }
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
    private int intKey(String k, int f) { return toInt(base().extra().get(k), f); }
    private double doubleKey(String k, double f) { return toDouble(base().extra().get(k), f); }
    private boolean boolKey(String k, boolean f) { Object v = base().extra().get(k); return v instanceof Boolean b ? b : f; }
    private String strKey(String k, String f) { Object v = base().extra().get(k); return v == null ? f : String.valueOf(v); }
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
    @Override public Class<? extends Config> getClass_() { return MuseConfig.class; }
}
