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
 * HuggingFace {@code Qwen4Config} (transformers 5.27.1).
 *
 * <p>Nested {@code text_config} / {@code vision_config} are flattened by
 * {@link PretrainedConfig#fromMap}, so typed accessors read from
 * {@link #base()}'s extra map with canonical HF defaults.</p>
 *
 * <p>References:
 * transformers/models/qwen4/configuration_qwen4.py
 * transformers/models/qwen4_moe/configuration_qwen4_moe.py
 * transformers/models/qwen4_exp/configuration_qwen4_exp.py</p>
 */
public final class Qwen4Config extends Config {

    public static final String MODEL_TYPE = "qwen4";

    public Qwen4Config(PretrainedConfig base) {
        super(base);
    }

    // ---- Qwen4TextConfig ----
    public int headDim() { return intKey("head_dim", 256); }
    public int linearConvKernelDim() { return intKey("linear_conv_kernel_dim", 4); }
    public int linearKeyHeadDim() { return intKey("linear_key_head_dim", 128); }
    public int linearValueHeadDim() { return intKey("linear_value_head_dim", 128); }
    public int linearNumKeyHeads() { return intKey("linear_num_key_heads", 16); }
    public int linearNumValueHeads() { return intKey("linear_num_value_heads", 32); }
    public int hcCount() { return intKey("hc_count", 4); }
    public int hcLowrank() { return intKey("hc_lowrank", 320); }
    public int indexerNHeads() { return intKey("indexer_n_heads", 16); }
    public int indexerKvHeads() { return intKey("indexer_kv_heads", 1); }
    public int indexerHeadDim() { return intKey("indexer_head_dim", 256); }
    public int indexerBudget() { return intKey("indexer_budget", 2048); }
    public int indexerCompressRatio() { return intKey("indexer_compress_ratio", 4); }
    public String outputGateType() { return strKey("output_gate_type", null); }
    public double attentionDropout() { return doubleKey("attention_dropout", 0.0); }

    /** Default: every 4th layer is indexed_attention (0-based i where (i + 1) % 4 == 0). */
    public List<String> layerTypes() {
        Object v = base().extra().get("layer_types");
        if (v instanceof List<?> list) {
            List<String> out = new ArrayList<>();
            for (Object o : list) out.add(String.valueOf(o));
            return out;
        }
        int n = Math.max(0, base().numHiddenLayers());
        int interval = Math.max(1, intKey("full_attention_interval", 4));
        List<String> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            out.add(((i + 1) % interval == 0) ? "indexed_attention" : "linear_attention");
        }
        return out;
    }

    // ---- Qwen4MoeTextConfig extra ----
    public int moeIntermediateSize() { return intKey("moe_intermediate_size", 512); }
    public int sharedExpertIntermediateSize() { return intKey("shared_expert_intermediate_size", 512); }
    public int numExpertsPerTok() { return intKey("num_experts_per_tok", 10); }
    public int numExperts() { return intKey("num_experts", 512); }
    public int pleEmbedDim() { return intKey("ple_embed_dim", 2048); }
    public int pleConvKernelSize() { return intKey("ple_conv_kernel_size", 4); }
    public int ngramSize() { return intKey("ngram_size", 3); }
    public int headsPerNgram() { return intKey("heads_per_ngram", 8); }
    public long ngramVocabSizeBase() { return longKey("ngram_vocab_size_base", 20000000L); }
    public int splitNgramParts() { return intKey("split_ngram_parts", 512); }
    public boolean normTopkProb() { return boolKey("norm_topk_prob", true); }
    public double routerAuxLossCoef() { return doubleKey("router_aux_loss_coef", 0.001); }

    // ---- Qwen4VisionConfig ----
    public int visionDepth() { return base().visionDepth() > 0 ? base().visionDepth() : 27; }
    public int visionHiddenSize() { return base().visionHiddenSize() > 0 ? base().visionHiddenSize() : 1152; }
    public String visionHiddenAct() { return visStr("hidden_act", "gelu_pytorch_tanh"); }
    public int visionIntermediateSize() { return base().visionIntermediateSize() > 0 ? base().visionIntermediateSize() : 4304; }
    public int visionNumHeads() { return base().visionNumHeads() > 0 ? base().visionNumHeads() : 16; }
    public int visionOutHiddenSize() { return visInt("out_hidden_size", 2048); }
    public int visionNumPositionEmbeddings() { return base().visionNumPositionEmbeddings() > 0 ? base().visionNumPositionEmbeddings() : 2304; }
    public int visionPatchSize() { return visInt("patch_size", 16); }
    public int visionSpatialMergeSize() { return visInt("spatial_merge_size", 2); }
    public int visionTemporalPatchSize() { return visInt("temporal_patch_size", 2); }

    // ---- Multimodal special token ids ----
    public int imageTokenId() { return intKey("image_token_id", 248056); }
    public int videoTokenId() { return intKey("video_token_id", 248057); }
    public int visionStartTokenId() { return intKey("vision_start_token_id", 248053); }
    public int visionEndTokenId() { return intKey("vision_end_token_id", 248054); }

    public double ropeTheta() {
        Object rs = base().extra().get("rope_parameters");
        if (rs instanceof Map<?, ?> m && m.get("rope_theta") instanceof Number n) return n.doubleValue();
        return super.ropeTheta() > 0 ? super.ropeTheta() : 10000.0;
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
    private long longKey(String k, long fallback) {
        Object v = base().extra().get(k);
        if (v instanceof Number n) return n.longValue();
        if (v != null) try { return Long.parseLong(String.valueOf(v)); } catch (NumberFormatException ignored) {}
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
    @Override public Class<? extends Config> getClass_() { return Qwen4Config.class; }
}
