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
 * HuggingFace {@code Kimi_K25Config} and {@code KimiLinearConfig}
 * (transformers 5.27.1) — Moonshot Kimi K2.5 multimodal (DeepSeek-V3 MLA
 * text + MoonViT-style vision) and Kimi Linear hybrid linear attention.
 *
 * <p>References:
 * transformers/models/kimi_k25/configuration_kimi_k25.py
 * transformers/models/kimi_linear/configuration_kimi_linear.py</p>
 */
public final class KimiConfig extends Config {

    public static final String MODEL_TYPE = "kimi_k25";

    public KimiConfig(PretrainedConfig base) {
        super(base);
    }

    // ---- Kimi K2.5 text_config (DeepSeek-V3 based MLA + MoE) ----
    public int moeIntermediateSize() { return intKey("moe_intermediate_size", 2048); }
    public int nSharedExperts() { return intKey("n_shared_experts", 1); }
    public int nRoutedExperts() { return intKey("n_routed_experts", 256); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 2.5); }
    public int kvLoraRank() { return intKey("kv_lora_rank", 512); }
    public int qLoraRank() { return intKey("q_lora_rank", 1536); }
    public int qkRopeHeadDim() { return intKey("qk_rope_head_dim", 64); }
    public int qkNopeHeadDim() { return intKey("qk_nope_head_dim", 128); }
    public int vHeadDim() { return intKey("v_head_dim", 128); }
    public int qkHeadDim() { return intKey("qk_head_dim", 192); }
    public int nGroup() { return intKey("n_group", 8); }
    public int topkGroup() { return intKey("topk_group", 4); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 8); }
    public int firstKDenseReplace() { return intKey("first_k_dense_replace", 3); }
    public boolean normTopkProb() { return boolKey("norm_topk_prob", true); }
    public boolean ropeInterleave() { return boolKey("rope_interleave", true); }
    public int numNextnPredictLayers() { return intKey("num_nextn_predict_layers", 1); }
    public int pretrainingTp() { return intKey("pretraining_tp", 1); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public List<String> layerTypes() { return stringList("layer_types"); }
    public List<String> mlpLayerTypes() { return stringList("mlp_layer_types"); }

    // ---- Kimi K2.5 vision_config ----
    public int visionPatchSize() { return visInt("patch_size", 14); }
    public int visionPosEmbHeight() { return visInt("pos_emb_height", 64); }
    public int visionPosEmbWidth() { return visInt("pos_emb_width", 64); }
    public int visionPosEmbTime() { return visInt("pos_emb_time", 4); }
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 27; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1152; }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 4304; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public String visionHiddenAct() { return visStr("hidden_act", "gelu_pytorch_tanh"); }
    public List<Long> mergeKernelSize() {
        Object v = visRaw("merge_kernel_size");
        if (v instanceof List<?> list) {
            List<Long> out = new ArrayList<>();
            for (Object o : list) {
                if (o instanceof Number n) out.add(n.longValue());
                else if (o != null) try { out.add(Long.parseLong(String.valueOf(o))); } catch (NumberFormatException ignored) {}
            }
            return out;
        }
        return List.of(2L, 2L);
    }

    // ---- Kimi K2.5 multimodal projection / special tokens ----
    public int projectionHiddenSize() { return intKey("projection_hidden_size", 1152); }
    public double projectionLayerNormEps() { return doubleKey("projection_layer_norm_eps", 1e-5); }
    public int imageTokenId() { return intKey("image_token_id", 163605); }
    public int videoTokenId() { return intKey("video_token_id", 163840); }
    public int visionStartTokenId() { return intKey("vision_start_token_id", 163602); }
    public int visionEndTokenId() { return intKey("vision_end_token_id", 163604); }

    // ---- KimiLinearConfig ----
    public int linearHeadDim() { return intKey("linear_head_dim", 128); }
    public int linearNumHeads() { return intKey("linear_num_heads", 32); }
    public int linearConvKernelDim() { return intKey("linear_conv_kernel_dim", 4); }
    public int numExperts() { return intKey("num_experts", 256); }
    public int numSharedExperts() { return intKey("num_shared_experts", 1); }
    public int numExpertGroup() { return intKey("num_expert_group", 1); }
    public int numExpertsPerToken() { return intKey("num_experts_per_token", 8); }
    public boolean moeRenormalize() { return boolKey("moe_renormalize", true); }
    public int modelMaxLength() { return intKey("model_max_length", 1048576); }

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
    @Override public Class<? extends Config> getClass_() { return KimiConfig.class; }
}
