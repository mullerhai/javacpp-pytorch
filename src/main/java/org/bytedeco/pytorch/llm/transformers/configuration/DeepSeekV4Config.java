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
 * HuggingFace {@code DeepseekV4Config} (transformers 5.27.1) —
 * compressed sparse attention + Hyper-Connections + Hash MoE.
 *
 * <p>Reference: transformers/models/deepseek_v4/configuration_deepseek_v4.py</p>
 */
public final class DeepSeekV4Config extends Config {

    public static final String MODEL_TYPE = "deepseek_v4";

    public DeepSeekV4Config(PretrainedConfig base) {
        super(base);
    }

    public int intermediateSize() { return intKey("moe_intermediate_size", 2048); }
    public int headDim() { return intKey("head_dim", 512); }
    public int qLoraRank() { return intKey("q_lora_rank", 1024); }
    public int qkRopeHeadDim() { return intKey("qk_rope_head_dim", 64); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 6); }
    public int nRoutedExperts() { return intKey("n_routed_experts", 256); }
    public int nSharedExperts() { return intKey("n_shared_experts", 1); }
    public String scoringFunc() { return strKey("scoring_func", "sqrtsoftplus"); }
    public boolean normTopkProb() { return boolKey("norm_topk_prob", true); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 1.5); }
    public double compressRopeTheta() { return doubleKey("compress_rope_theta", 160000.0); }
    public int hcMult() { return intKey("hc_mult", 4); }
    public int hcSinkhornIters() { return intKey("hc_sinkhorn_iters", 20); }
    public double hcEps() { return doubleKey("hc_eps", 1e-6); }
    public double swigluLimit() { return doubleKey("swiglu_limit", 10.0); }
    public int slidingWindow() { return intKey("sliding_window", 128); }
    public int oGroups() { return intKey("o_groups", 8); }
    public int oLoraRank() { return intKey("o_lora_rank", 1024); }
    public int indexNHeads() { return intKey("index_n_heads", 64); }
    public int indexHeadDim() { return intKey("index_head_dim", 128); }
    public int indexTopk() { return intKey("index_topk", 512); }
    public int numNextnPredictLayers() { return intKey("num_nextn_predict_layers", 1); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }
    public double routerAuxLossCoef() { return doubleKey("router_aux_loss_coef", 0.001); }
    public double routerJitterNoise() { return doubleKey("router_jitter_noise", 0.0); }
    public boolean mlpBias() { return boolKey("mlp_bias", false); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public double partialRotaryFactor() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("main") instanceof Map<?, ?> main
                && main.get("partial_rotary_factor") instanceof Number n) return n.doubleValue();
        return doubleKey("partial_rotary_factor", 64.0 / 512.0);
    }
    public Map<String, Object> compressRates() {
        Object v = base().extra().get("compress_rates");
        if (v instanceof Map<?, ?>) {
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) v;
            return m;
        }
        return Map.of("compressed_sparse_attention", 4, "heavily_compressed_attention", 128);
    }
    public List<String> layerTypes() { return stringList("layer_types"); }
    public List<String> mlpLayerTypes() { return stringList("mlp_layer_types"); }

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
    private String strKey(String k, String fallback) {
        Object v = base().extra().get(k);
        return v == null ? fallback : String.valueOf(v);
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return DeepSeekV4Config.class; }
}
