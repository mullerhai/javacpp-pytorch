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
import java.util.Map;

/**
 * HuggingFace {@code Qwen3VLConfig} (transformers 5.27.1).
 *
 * <p>Vision hyperparameters live under the nested {@code vision_config}
 * sub-config ({@code Qwen3VLVisionConfig}), while LM parameters live under
 * {@code text_config}. Accessors here read {@link PretrainedConfig#visionConfig()}
 * / {@code vision_*} flattened keys with the canonical HF defaults.</p>
 *
 * <p>Reference: transformers/models/qwen3_vl/configuration_qwen3_vl.py</p>
 */
public final class Qwen3VLConfig extends Config {

    public static final String MODEL_TYPE = "qwen3_vl";

    public Qwen3VLConfig(PretrainedConfig base) {
        super(base);
    }

    public int depth() { return visInt("depth", 27); }
    public String hiddenAct() { return visStr("hidden_act", "gelu_pytorch_tanh"); }
    public int intermediateSize() { return visInt("intermediate_size", 4304); }
    public int mlpRatio() { return visInt("mlp_ratio", 4); }
    public int numHeads() { return visInt("num_heads", 16); }
    public int inChannels() { return visInt("in_channels", 3); }
    public int patchSize() { return visInt("patch_size", 16); }
    public int spatialMergeSize() { return visInt("spatial_merge_size", 2); }
    public int temporalPatchSize() { return visInt("temporal_patch_size", 2); }
    public int outHiddenSize() { return visInt("out_hidden_size", 3584); }
    public int numPositionEmbeddings() { return visInt("num_position_embeddings", 2304); }
    public Object deepstackVisualIndexes() {
        Object v = visRaw("deepstack_visual_indexes");
        return v != null ? v : java.util.List.of(8, 16, 24);
    }
    public int imageTokenId() { return intKey("image_token_id", 151655); }
    public int videoTokenId() { return intKey("video_token_id", 151656); }
    public int visionStartTokenId() { return intKey("vision_start_token_id", 151652); }
    public int visionEndTokenId() { return intKey("vision_end_token_id", 151653); }
    public boolean tieWordEmbeddings() {
        Object v = base().extra().get("tie_word_embeddings");
        return v == Boolean.TRUE || "true".equalsIgnoreCase(String.valueOf(v));
    }

    private Object visRaw(String k) {
        Map<String, Object> vc = base().visionConfig();
        if (vc != null && vc.containsKey(k)) return vc.get(k);
        return base().extra().get("vision_" + k);
    }
    private int visInt(String k, int fallback) {
        Object v = visRaw(k);
        if (v instanceof Number n) return n.intValue();
        if (v != null) {
            try { return Integer.parseInt(String.valueOf(v)); } catch (NumberFormatException ignored) {}
        }
        return fallback;
    }
    private String visStr(String k, String fallback) {
        Object v = visRaw(k);
        return v == null ? fallback : String.valueOf(v);
    }
    private int intKey(String k, int fallback) {
        Object v = base().extra().get(k);
        if (v instanceof Number n) return n.intValue();
        return fallback;
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return Qwen3VLConfig.class; }
}
