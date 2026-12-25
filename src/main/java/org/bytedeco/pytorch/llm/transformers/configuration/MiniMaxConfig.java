/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
    20| * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.configuration;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * MiniMax family configs (transformers 5.27.1).
 *
 * <p>Covers {@code minimax} (MiniMax-Text-01 hybrid lightning/full attention),
 * {@code minimax_m2}, and {@code minimax_m3_vl} / {@code minimax_m3_vl_text} /
 * {@code minimax_m3_vl_vision}. Nested {@code text_config} / {@code vision_config}
 * are flattened by {@link PretrainedConfig#fromMap}.</p>
 *
 * <p>References:
 * transformers/models/minimax/configuration_minimax.py
 * transformers/models/minimax_m2/configuration_minimax_m2.py
 * transformers/models/minimax_m3_vl/configuration_minimax_m3_vl.py</p>
 */
public final class MiniMaxConfig extends Config {

    public static final String MODEL_TYPE = "minimax";

    public MiniMaxConfig(PretrainedConfig base) {
        super(base);
    }

    // ---- MiniMaxConfig (MiniMax-Text-01) ----
    public int blockSize() { return intKey("block_size", 256); }
    public double fullAttnAlphaFactor() { return doubleKey("full_attn_alpha_factor", 1.0); }
    public double fullAttnBetaFactor() { return doubleKey("full_attn_beta_factor", 1.0); }
    public double linearAttnAlphaFactor() { return doubleKey("linear_attn_alpha_factor", 1.0); }
    public double linearAttnBetaFactor() { return doubleKey("linear_attn_beta_factor", 1.0); }
    public double mlpAlphaFactor() { return doubleKey("mlp_alpha_factor", 1.0); }
    public double mlpBetaFactor() { return doubleKey("mlp_beta_factor", 1.0); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 2); }
    public int numLocalExperts() { return intKey("num_local_experts", 8); }
    public double routerAuxLossCoef() { return doubleKey("router_aux_loss_coef", 0.001); }
    public double routerJitterNoise() { return doubleKey("router_jitter_noise", 0.0); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }
    public int slidingWindow() { return intKey("sliding_window", 0); }
    public int rotaryDim() { return intKey("rotary_dim", 0); }

    /** Default MiniMax-Text-01 layer types: alternating full / linear attention. */
    public List<String> layerTypes() {
        Object v = base().extra().get("layer_types");
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        int n = Math.max(0, base().numHiddenLayers());
        List<String> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            out.add(((i + 1) % 2 != 0) ? "full_attention" : "linear_attention");
        }
        return out;
    }

    // ---- MiniMaxM2Config ----
    public int denseIntermediateSize() { return intKey("dense_intermediate_size", 12288); }
    public int sharedIntermediateSize() { return intKey("shared_intermediate_size", 3072); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 2.0); }
    public double swigluAlpha() { return doubleKey("swiglu_alpha", 1.702); }
    public double swigluLimit() { return doubleKey("swiglu_limit", 7.0); }
    public boolean normTopkProb() { return boolKey("norm_topk_prob", true); }
    public int nGroup() { return intKey("n_group", 1); }
    public int topkGroup() { return intKey("topk_group", 1); }

    // ---- MiniMaxM3VL sparse lightning indexer ----
    public int indexNHeads() { return intKey("index_n_heads", 4); }
    public int indexHeadDim() { return intKey("index_head_dim", 128); }
    public int indexBlockSize() { return intKey("index_block_size", 128); }
    public int indexTopkBlocks() { return intKey("index_topk_blocks", 16); }
    public int indexLocalBlocks() { return intKey("index_local_blocks", 1); }
    public List<String> mlpLayerTypes() {
        Object v = base().extra().get("mlp_layer_types");
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        int n = Math.max(0, base().numHiddenLayers());
        List<String> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) out.add("sparse");
        return out;
    }

    // ---- MiniMaxM3VLConfig multimodal ----
    public int imageTokenId() {
        return intKey("image_token_id", intKey("image_token_index", 200025));
    }
    public int videoTokenId() {
        return intKey("video_token_id", intKey("video_token_index", 200026));
    }
    public int projectorHiddenSize() { return intKey("projector_hidden_size", 6144); }
    public int mergedHiddenSize() { return intKey("merged_hidden_size", 0); }

    // ---- Vision tower ----
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 32; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1280; }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 5120; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public String visionHiddenAct() { return visStr("hidden_act", "gelu"); }
    public int visionPatchSize() { return visInt("patch_size", 14); }
    public int visionImageSize() { return visInt("image_size", 2016); }
    public int visionTemporalPatchSize() { return visInt("temporal_patch_size", 2); }
    public int visionSpatialMergeSize() { return visInt("spatial_merge_size", 2); }

    public double ropeTheta() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("rope_theta") instanceof Number n) return n.doubleValue();
        if (super.ropeTheta() > 0) return super.ropeTheta();
        return strKey("model_type", MODEL_TYPE).startsWith("minimax_m3") ? 5000000.0 : 1000000.0;
    }

    private Object visRaw(String k) {
        Map<String, Object> vc = base().visionConfig();
        if (vc != null && vc.containsKey(k)) return vc.get(k);
        return base().extra().get("vision_" + k);
    }
    private int visInt(String k, int fallback) {
        Object v = visRaw(k);
        if (v instanceof Number n) return n.intValue();
        if (v != null) try { return Integer.parseInt(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fallback;
    }
    private String visStr(String k, String fallback) {
        Object v = visRaw(k);
        return v == null ? fallback : String.valueOf(v);
    }
    private int intKey(String k, int fallback) {
        Object v = base().extra().get(k);
        if (v instanceof Number n) return n.intValue();
        if (v != null) try { return Integer.parseInt(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fallback;
    }
    private double doubleKey(String k, double fallback) {
        Object v = base().extra().get(k);
        if (v instanceof Number n) return n.doubleValue();
        if (v != null) try { return Double.parseDouble(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fallback;
    }
    private boolean boolKey(String k, boolean fallback) {
        Object v = base().extra().get(k);
        return v instanceof Boolean b ? b : fallback;
    }
    private String strKey(String k, String fallback) {
        Object v = base().extra().get(k);
        return v == null ? fallback : String.valueOf(v);
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return MiniMaxConfig.class; }
}
