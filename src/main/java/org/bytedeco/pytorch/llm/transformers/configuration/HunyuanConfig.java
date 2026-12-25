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

import java.util.Map;

/**
 * Tencent Hunyuan configs (transformers 5.27.1):
 * {@code hunyuan_v1_dense}, {@code hunyuan_v1_moe},
 * {@code hunyuan_vl} / {@code hunyuan_vl_text} / {@code hunyuan_vl_vision}.
 *
 * <p>References:
 * transformers/models/hunyuan_v1_dense/configuration_hunyuan_v1_dense.py
 * transformers/models/hunyuan_v1_moe/configuration_hunyuan_v1_moe.py
 * transformers/models/hunyuan_vl/configuration_hunyuan_vl.py</p>
 */
public final class HunyuanConfig extends Config {

    public static final String MODEL_TYPE = "hunyuan_v1_dense";

    public HunyuanConfig(PretrainedConfig base) {
        super(base);
    }

    public int eodTokenId() { return intKey("eod_token_id", 3); }
    public int sepTokenId() { return intKey("sep_token_id", 4); }
    public int pretrainingTp() { return intKey("pretraining_tp", 1); }
    public int numExperts() { return intKey("num_experts", 1); }
    public boolean outputRouterLogits() { return boolKey("output_router_logits", false); }
    public int moeTopk() {
        Object v = base().extra().get("moe_topk");
        if (v instanceof Number n) return n.intValue();
        if (v instanceof java.util.List<?> l && !l.isEmpty() && l.get(0) instanceof Number n) return n.intValue();
        return 1;
    }

    // ---- HunyuanVL multimodal ----
    public int imageTokenId() { return intKey("image_token_id", 120120); }
    public int imStartId() { return intKey("im_start_id", 120118); }
    public int imEndId() { return intKey("im_end_id", 120119); }
    public int imNewlineId() { return intKey("im_newline_id", 120121); }
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 27; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1152; }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 4304; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public String visionHiddenAct() { return visStr("hidden_act", "gelu"); }
    public String interpolateMode() { return visStr("interpolate_mode", "bilinear"); }
    public int outHiddenSize() { return visInt("out_hidden_size", 4096); }
    public int visionPatchSize() { return visInt("patch_size", 16); }
    public int spatialMergeSize() { return visInt("spatial_merge_size", 2); }
    public int temporalPatchSize() { return visInt("temporal_patch_size", 1); }
    public int imgMaxTokenNum() { return visInt("img_max_token_num", 4096); }
    public int maxImageSize() { return visInt("max_image_size", 2048); }
    public int minImageSize() { return visInt("min_image_size", 512); }
    public int maxVitSeqLen() { return visInt("max_vit_seq_len", 16384); }
    public int textHiddenSize() { return visInt("text_hidden_size", 3072); }

    public double ropeTheta() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("rope_theta") instanceof Number n) return n.doubleValue();
        return super.ropeTheta();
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
    private boolean boolKey(String k, boolean fallback) {
        Object v = base().extra().get(k);
        return v instanceof Boolean b ? b : fallback;
    }

    @Override public String modelType() { return MODEL_TYPE; }
    @Override public Class<? extends Config> getClass_() { return HunyuanConfig.class; }
}
