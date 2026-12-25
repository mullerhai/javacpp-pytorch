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
 * HuggingFace {@code GptOssConfig} (transformers 5.27.1) —
 * GPT-OSS / OpenAI GPT-6.x style MoE with alternating sliding/full attention,
 * YaRN RoPE, and SwiGLU alpha/limit.
 *
 * <p>Reference: transformers/models/gpt_oss/configuration_gpt_oss.py</p>
 */
public final class GptOssConfig extends Config {

    public static final String MODEL_TYPE = "gpt_oss";

    public GptOssConfig(PretrainedConfig base) {
        super(base);
    }

    public int numLocalExperts() { return intKey("num_local_experts", 128); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 4); }
    public int slidingWindow() { return intKey("sliding_window", 128); }
    public double swigluAlpha() { return doubleKey("swiglu_alpha", 1.702); }
    public double swigluLimit() { return doubleKey("swiglu_limit", 7.0); }
    public double routerAuxLossCoef() { return doubleKey("router_aux_loss_coef", 0.001); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public boolean attentionBias() { return base().extra().containsKey("attention_bias")
            ? boolKey("attention_bias", true) : true; }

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
            out.add((i % 2 == 0) ? "sliding_attention" : "full_attention");
        }
        return out;
    }

    /** YaRN RoPE parameters (rope_type, factor, beta_fast, beta_slow, truncate, original_max_position_embeddings, rope_theta). */
    public Map<String, Object> ropeParameters() {
        Map<String, Object> rp = base().extra().get("rope_parameters") instanceof Map<?, ?> raw
                ? stringKeyMap(raw) : null;
        if (rp != null) return rp;
        return Map.of("rope_type", "yarn", "factor", 32.0, "beta_fast", 32.0, "beta_slow", 1.0,
                "truncate", false, "original_max_position_embeddings", 4096, "rope_theta", 150000.0);
    }

    public double ropeTheta() {
        Map<String, Object> rp = ropeParameters();
        if (rp.get("rope_theta") instanceof Number n) return n.doubleValue();
        return super.ropeTheta() > 0 ? super.ropeTheta() : 150000.0;
    }

    private static Map<String, Object> stringKeyMap(Map<?, ?> raw) {
        Map<String, Object> out = new java.util.LinkedHashMap<>();
        for (Map.Entry<?, ?> e : raw.entrySet()) {
            if (e.getKey() != null) out.put(String.valueOf(e.getKey()), e.getValue());
        }
        return out;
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
    @Override public Class<? extends Config> getClass_() { return GptOssConfig.class; }
}
