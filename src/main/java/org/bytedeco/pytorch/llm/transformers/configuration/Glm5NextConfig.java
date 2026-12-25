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
 * HuggingFace {@code Glm5NextConfig} (transformers 5.27.1) — GLM-5-Next
 * hybrid linear/indexed attention + MLA + MoE multimodal config.
 *
 * <p>Also covers {@code glm_moe_dsa} / GLM-4.x MoE variants (which share the
 * MLA + routed-expert hyperparameter set, with HF defaults supplied here).</p>
 *
 * <p>Reference: transformers/models/glm5_next/configuration_glm5_next.py</p>
 */
public final class Glm5NextConfig extends Config {

    public static final String MODEL_TYPE = "glm5_next";

    public Glm5NextConfig(PretrainedConfig base) {
        super(base);
    }

    // ---- Text (Glm5NextTextConfig) ----
    public int moeIntermediateSize() { return intKey("moe_intermediate_size", 2048); }
    public int nSharedExperts() { return intKey("n_shared_experts", 1); }
    public int nRoutedExperts() { return intKey("n_routed_experts", 288); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 2.5); }
    public int kvLoraRank() { return intKey("kv_lora_rank", 512); }
    public int qLoraRank() { return intKey("q_lora_rank", 1536); }
    public int qkRopeHeadDim() { return intKey("qk_rope_head_dim", 0); }
    public int vHeadDim() { return intKey("v_head_dim", 256); }
    public int qkNopeHeadDim() { return intKey("qk_nope_head_dim", 256); }
    public int nGroup() { return intKey("n_group", 1); }
    public int topkGroup() { return intKey("topk_group", 1); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 8); }
    public boolean normTopkProb() { return boolKey("norm_topk_prob", true); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }
    public double routerAuxLossCoef() { return doubleKey("router_aux_loss_coef", 0.001); }
    public int indexTopk() { return intKey("index_topk", 2048); }
    public int indexHeadDim() { return intKey("index_head_dim", 128); }
    public int indexNHeads() { return intKey("index_n_heads", 32); }
    public int hcMult() { return intKey("hc_mult", 4); }
    public int hcSinkhornIters() { return intKey("hc_sinkhorn_iters", 20); }
    public double hcEps() { return doubleKey("hc_eps", 1e-6); }
    public double swigluLimit() { return doubleKey("swiglu_limit", 10.0); }
    public int linearHeadDim() { return intKey("linear_head_dim", 128); }
    public int linearNumHeads() { return intKey("linear_num_heads", 64); }
    public int linearConvKernelDim() { return intKey("linear_conv_kernel_dim", 4); }
    public Double linearLowerBound() {
        Object v = base().extra().get("linear_lower_bound");
        if (v == null) return -5.0;
        if (v instanceof Number n) return n.doubleValue();
        return null;
    }
    public int indexKpool() { return intKey("index_kpool", 16); }
    public boolean indexKpoolAlwaysSelectTail() { return boolKey("index_kpool_always_select_tail", true); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public List<String> layerTypes() { return stringList("layer_types"); }
    public List<String> mlpLayerTypes() { return stringList("mlp_layer_types"); }
    public List<String> indexerTypes() { return stringList("indexer_types"); }

    // ---- Vision (Glm5NextVisionConfig) ----
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 24; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1024; }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 4096; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public int visionOutHiddenSize() { return visInt("out_hidden_size", 1536); }
    public int visionProjectionIntermediateSize() { return visInt("projection_intermediate_size", 10240); }
    public int visionImageSize() { return visInt("image_size", 336); }
    public int visionPatchSize() { return visInt("patch_size", 14); }
    public int visionSpatialMergeSize() { return visInt("spatial_merge_size", 2); }
    public int visionTemporalPatchSize() { return visInt("temporal_patch_size", 2); }
    public String visionHiddenAct() { return visStr("hidden_act", "silu"); }
    public double visionRmsNormEps() { return visDouble("rms_norm_eps", 1e-5); }

    // ---- Multimodal special token ids ----
    public int imageTokenId() { return intKey("image_token_id", 154854); }
    public int videoTokenId() { return intKey("video_token_id", 154855); }
    public int imageStartTokenId() { return intKey("image_start_token_id", 154830); }
    public int imageEndTokenId() { return intKey("image_end_token_id", 154831); }
    public int videoStartTokenId() { return intKey("video_start_token_id", 154832); }
    public int videoEndTokenId() { return intKey("video_end_token_id", 154833); }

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
    private double visDouble(String k, double fallback) {
        Object v = visRaw(k);
        if (v instanceof Number n) return n.doubleValue();
        if (v != null) try { return Double.parseDouble(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        return fallback;
    }
    private String visStr(String k, String fallback) {
        Object v = visRaw(k);
        return v == null ? fallback : String.valueOf(v);
    }
    private List<String> stringList(String k) {
        Object v = base().extra().get(k);
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        return List.of();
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

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return Glm5NextConfig.class; }
}
