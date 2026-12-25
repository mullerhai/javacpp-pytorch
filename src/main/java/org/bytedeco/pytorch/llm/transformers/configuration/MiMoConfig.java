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
 * Xiaomi MiMo-V2-Flash config (transformers 5.27.1).
 *
 * <p>Hybrid full/sliding attention with per-layer RoPE parameters, dense first
 * MLP layer + sparse MoE for the rest, and decoupled qk/v head dims.</p>
 *
 * <p>Reference: transformers/models/mimo_v2_flash/configuration_mimo_v2_flash.py</p>
 */
public final class MiMoConfig extends Config {

    public static final String MODEL_TYPE = "mimo_v2_flash";

    public MiMoConfig(PretrainedConfig base) {
        super(base);
    }

    public int headDim() { return intKey("head_dim", 192); }
    public int vHeadDim() { return intKey("v_head_dim", 128); }
    public int moeIntermediateSize() { return intKey("moe_intermediate_size", 2048); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 8); }
    public int nRoutedExperts() { return intKey("n_routed_experts", 256); }
    public int numLocalExperts() { return nRoutedExperts(); }
    public int nGroup() { return intKey("n_group", 1); }
    public int topkGroup() { return intKey("topk_group", 1); }
    public boolean normTopkProb() { return boolKey("norm_topk_prob", true); }
    public double routedScalingFactor() { return doubleKey("routed_scaling_factor", 1.0); }
    public int slidingWindow() { return intKey("sliding_window", 129); }
    public double attentionValueScale() { return doubleKey("attention_value_scale", 0.707); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }

    /** Default: full attention on layer 0 and every 6th layer, sliding elsewhere. */
    public List<String> layerTypes() { return listKey("layer_types", true); }

    /** Default: first layer dense MLP, remaining layers sparse MoE. */
    public List<String> mlpLayerTypes() { return listKey("mlp_layer_types", false); }

    public double fullAttentionRopeTheta() { return ropeParam("full_attention", "rope_theta", 5000000.0); }
    public double slidingAttentionRopeTheta() { return ropeParam("sliding_attention", "rope_theta", 10000.0); }
    public double partialRotaryFactor() { return ropeParam("full_attention", "partial_rotary_factor", 0.334); }

    private List<String> listKey(String k, boolean attention) {
        Object v = base().extra().get(k);
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        int n = Math.max(0, base().numHiddenLayers());
        List<String> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            if (attention) out.add((i == 0 || (i + 1) % 6 == 0) ? "full_attention" : "sliding_attention");
            else out.add(i == 0 ? "dense" : "sparse");
        }
        return out;
    }

    private double ropeParam(String group, String key, double fallback) {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get(group) instanceof Map<?, ?> g
                && g.get(key) instanceof Number n) return n.doubleValue();
        if (rs instanceof Map<?, ?> m && m.get(key) instanceof Number n) return n.doubleValue();
        return fallback;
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
    @Override public Class<? extends Config> getClass_() { return MiMoConfig.class; }
}
