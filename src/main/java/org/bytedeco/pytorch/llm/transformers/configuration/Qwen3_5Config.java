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
 * HuggingFace {@code Qwen3_5Config} (transformers 5.27.1) — hybrid
 * linear-attention / full-attention multimodal conditional generation.
 *
 * <p>Text hyperparams are nested under {@code text_config}, vision under
 * {@code vision_config}. {@link PretrainedConfig#fromJson} flattens both, and
 * the accessors here read the flattened keys with canonical HF defaults.</p>
 *
 * <p>Reference: transformers/models/qwen3_5/configuration_qwen3_5.py</p>
 */
public final class Qwen3_5Config extends Config {

    public static final String MODEL_TYPE = "qwen3_5";

    public Qwen3_5Config(PretrainedConfig base) {
        super(base);
    }

    // ---- Qwen3_5TextConfig ----
    public int linearConvKernelDim() { return intKey("linear_conv_kernel_dim", 4); }
    public int linearKeyHeadDim() { return intKey("linear_key_head_dim", 128); }
    public int linearValueHeadDim() { return intKey("linear_value_head_dim", 128); }
    public int linearNumKeyHeads() { return intKey("linear_num_key_heads", 16); }
    public int linearNumValueHeads() { return intKey("linear_num_value_heads", 16); }
    public int fullAttentionInterval() { return intKey("full_attention_interval", 4); }
    public boolean attnOutputGate() { return boolKey("attn_output_gate", true); }
    public List<String> layerTypes() {
        Object v = base().extra().get("layer_types");
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        int n = base().numHiddenLayers();
        int interval = Math.max(1, fullAttentionInterval());
        List<String> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            out.add(((i + 1) % interval == 0) ? "full_attention" : "linear_attention");
        }
        return out;
    }
    public int mtpNumHiddenLayers() { return intKey("mtp_num_hidden_layers", 1); }
    public boolean mtpUseDedicatedEmbeddings() { return boolKey("mtp_use_dedicated_embeddings", false); }
    public double partialRotaryFactor() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("partial_rotary_factor") instanceof Number n) return n.doubleValue();
        return 0.25;
    }
    public int[] mropeSection() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("mrope_section") instanceof List<?> list) {
            int[] out = new int[list.size()];
            for (int i = 0; i < list.size(); i++) {
                Object o = list.get(i);
                out[i] = o instanceof Number n ? n.intValue() : Integer.parseInt(String.valueOf(o));
            }
            return out;
        }
        return null;
    }
    public boolean mropeInterleaved() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m) return Boolean.TRUE.equals(m.get("mrope_interleaved"));
        return false;
    }
    public double ropeTheta() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("rope_theta") instanceof Number n) return n.doubleValue();
        return super.ropeTheta() > 0 ? super.ropeTheta() : 10000000.0;
    }

    // ---- Qwen3_5Config multimodal ----
    public int imageTokenId() { return intKey("image_token_id", 248056); }
    public int videoTokenId() { return intKey("video_token_id", 248057); }
    public int visionStartTokenId() { return intKey("vision_start_token_id", 248053); }
    public int visionEndTokenId() { return intKey("vision_end_token_id", 248054); }

    // ---- Qwen3_5VisionConfig (nested vision_config) ----
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 27; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1152; }
    public String visionHiddenAct() { return visStr("hidden_act", "gelu_pytorch_tanh"); }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 4304; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public int visionOutHiddenSize() { return visInt("out_hidden_size", 3584); }
    public int visionNumPositionEmbeddings() { return base().visionNumPositionEmbeddings() > 0 ? base().visionNumPositionEmbeddings() : 2304; }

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
    private boolean boolKey(String k, boolean fallback) {
        Object v = base().extra().get(k);
        return v instanceof Boolean b ? b : fallback;
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return Qwen3_5Config.class; }
}
