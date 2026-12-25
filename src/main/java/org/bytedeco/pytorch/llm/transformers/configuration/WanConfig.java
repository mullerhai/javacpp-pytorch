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

/**
 * Configuration for Alibaba Wan 2.1 / 2.2 video diffusion transformer
 * (diffusers {@code WanTransformer3DModel}).
 *
 * <p>Checkpoint {@code transformer/config.json} uses {@code _class_name}
 * instead of {@code model_type}; {@code WanConfig} maps both
 * {@code "wan"} / {@code "wan2"} and {@code "WanTransformer3DModel"}.</p>
 *
 * <p>Reference: https://huggingface.co/docs/diffusers/api/models/wan_transformer_3d</p>
 */
public final class WanConfig extends Config {

    public static final String MODEL_TYPE = "wan";

    public WanConfig(PretrainedConfig base) {
        super(base);
    }

    public int attentionHeadDim() { return intKey("attention_head_dim", 128); }
    public int ffnDim() { return intKey("ffn_dim", 13824); }
    public int numLayers() { return intKey("num_layers", 40); }
    public int inChannels() { return intKey("in_channels", 16); }
    public int outChannels() { return intKey("out_channels", inChannels()); }
    public int textDim() { return intKey("text_dim", 4096); }
    public int freqDim() { return intKey("freq_dim", 256); }
    public boolean crossAttnNorm() { return boolKey("cross_attn_norm", true); }
    public String qkNorm() { return strKey("qk_norm", "rms_norm_across_heads"); }
    public double eps() { return doubleKey("eps", 1e-6); }
    public int ropeMaxSeqLen() { return intKey("rope_max_seq_len", 1024); }
    public int addedKvProjDim() { return intKey("added_kv_proj_dim", 0); }
    public int imageDim() { return intKey("image_dim", 0); }
    public int posEmbedSeqLen() { return intKey("pos_embed_seq_len", 0); }
    public String className() { return strKey("_class_name", "WanTransformer3DModel"); }
    public double boundaryRatio() { return doubleKey("boundary_ratio", 0.875); }

    public List<Integer> patchSize() { return intList("patch_size", new int[]{1, 2, 2}); }

    /** Inner transformer width: heads * attention_head_dim. */
    @Override public int hiddenSize() {
        if (base().hiddenSize() > 0) return base().hiddenSize();
        return numAttentionHeads() * attentionHeadDim();
    }

    @Override public int numAttentionHeads() {
        return base().numAttentionHeads() > 0 ? base().numAttentionHeads() : 40;
    }

    @Override public int numHiddenLayers() {
        return base().numHiddenLayers() > 0 ? base().numHiddenLayers() : numLayers();
    }

    @Override public int headDim() {
        return base().headDim() > 0 ? base().headDim() : attentionHeadDim();
    }

    private List<Integer> intList(String k, int[] fallback) {
        Object v = base().extra().get(k);
        if (v instanceof List<?> list && !list.isEmpty()) {
            List<Integer> out = new ArrayList<>();
            for (Object o : list) if (o instanceof Number n) out.add(n.intValue());
            if (!out.isEmpty()) return out;
        }
        List<Integer> out = new ArrayList<>();
        for (int x : fallback) out.add(x);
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
    @Override public Class<? extends Config> getClass_() { return WanConfig.class; }
}
