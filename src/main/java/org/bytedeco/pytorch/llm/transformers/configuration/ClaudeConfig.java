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
 * HuggingFace {@code ClaudeConfig} (Anthropic Claude / Claude Opus / Sonnet
 * family config schema) — checkpoint configs are not published in
 * {@code transformers} (Claude is served via the Anthropic API), so this
 * wrapper preserves the full {@code config.json} hyper-parameter surface
 * with typed accessors for the standard decoder-only fields plus
 * Claude-style aliases.
 *
 * <p>Works with local Claude-compatible checkpoints and {@code AutoConfig}
 * dispatch for {@code model_type: "claude"} / {@code "claude_3"} /
 * {@code "anthropic"}.</p>
 */
public final class ClaudeConfig extends Config {

    public static final String MODEL_TYPE = "claude";

    public ClaudeConfig(PretrainedConfig base) {
        super(base);
    }

    public String modelNameOrPath() { return strKey("model_name_or_path", null); }
    public String architecture() {
        Object v = base().extra().get("architectures");
        if (v instanceof List<?> list && !list.isEmpty()) return String.valueOf(list.get(0));
        return strKey("architecture", null);
    }
    public int maxSequenceLength() { return intKey("max_sequence_length", 200000); }
    public int slidingWindow() { return intKey("sliding_window", 4096); }
    public int numExperts() { return intKey("num_experts", 0); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 0); }
    public double ropeTheta() {
        double t = super.ropeTheta();
        if (t > 0) return t;
        return doubleKey("rope_theta", 10000000.0);
    }
    public double partialRotaryFactor() { return doubleKey("partial_rotary_factor", 1.0); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }
    public boolean useCache() { return !base().extra().containsKey("use_cache") || boolKey("use_cache", true); }
    public List<String> layerTypes() {
        Object v = base().extra().get("layer_types");
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        return List.of();
    }
    public Map<String, Object> ropeParameters() {
        Map<String, Object> rp = base().extra().get("rope_parameters") instanceof Map<?, ?> raw
                ? stringKeyMap(raw) : null;
        return rp == null ? Map.of() : rp;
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
    private String strKey(String k, String fallback) {
        Object v = base().extra().get(k);
        return v == null ? fallback : String.valueOf(v);
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return ClaudeConfig.class; }
}
