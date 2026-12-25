/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 * http://www.gnu.org/licenses/licenses-2.0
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
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * <b>Inkling2Loop 配置</b> —— 对齐 HuggingFace 官方
 * {@code transformers/models/inkling2_loop/configuration_inkling2_loop.py}
 * 的 {@code Inkling2LoopTextConfig}。
 *
 * <p><b>与 {@link Inkling2Config} 的区别</b>：后者是给 llama.cpp 的
 * {@code inkling2} / {@code inkling2_loop} 架构用的（字段名是 llama.cpp 的
 * {@code local_layer_ids} / {@code core_start} 那一套）；本类是给
 * <b>HF 官方 Python 实现</b>用的（字段名是
 * {@code layer_types} / {@code loop_layer_index_start} 那一套）。
 * 两者语义等价，但字段名不同 —— 对齐官方是硬要求。</p>
 *
 * <p>官方 {@code Inkling2LoopTextConfig} 的默认值（与 Inkling-2-Mini 的
 * {@code config.json} 一致）：</p>
 * <pre>
 *   hidden_size=2304, num_hidden_layers=24, num_attention_heads=24,
 *   num_key_value_heads=8, head_dim=128, swa_* 同样 24/8/128,
 *   sliding_window_size=1024, d_rel=16, rel_extent=1024,
 *   log_scaling_n_floor=8192, log_scaling_alpha=0.1,
 *   rms_norm_eps=1e-6, conv_kernel_size=4,
 *   n_routed_experts=128, num_experts_per_tok=8, route_scale=8.0,
 *   moe_intermediate_size=1152, mlp_gate_softcap=4.0, mlp_up_softcap=25.0,
 *   final_logit_softcapping=30.0, scoring_func="sigmoid",
 *   n_layers_per_attn_res_block=6,
 *   loop_layer_index_start=6, loop_layer_index_end=18,
 *   loop_num_passes=3, loop_gate_rank=64,
 *   vocab_size=201024, unpadded_vocab_size=200058
 * </pre>
 */
public final class Inkling2LoopConfig extends Config {

    public static final String MODEL_TYPE = "inkling2_loop";
    public static final String MODEL_TYPE_TEXT = "inkling2_loop_text";

    private final Map<String, Object> tc;

    public Inkling2LoopConfig(PretrainedConfig base) {
        super(base);
        this.tc = textConfig(base.extra());
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> textConfig(Map<String, Object> extra) {
        Object o = extra.get("text_config");
        if (o instanceof Map) return (Map<String, Object>) o;
        return extra;
    }

    // ------------------------------------------------------------------
    // 基础尺寸
    // ------------------------------------------------------------------

    @Override public int vocabSize() { return toInt(tc.get("vocab_size"), 201024); }
    /** 不填充的词表大小（logits 只取前这么多列）。 */
    public int unpaddedVocabSize() { return toInt(tc.get("unpadded_vocab_size"), 200058); }

    @Override public int hiddenSize() { return toInt(tc.get("hidden_size"), 2304); }
    @Override public int numHiddenLayers() { return toInt(tc.get("num_hidden_layers"), 24); }
    @Override public int numAttentionHeads() { return toInt(tc.get("num_attention_heads"), 24); }
    @Override public int numKeyValueHeads() { return toInt(tc.get("num_key_value_heads"), 8); }
    @Override public int headDim() { return toInt(tc.get("head_dim"), 128); }

    public int swaNumAttentionHeads() { return toInt(tc.get("swa_num_attention_heads"), 24); }
    public int swaNumKeyValueHeads() { return toInt(tc.get("swa_num_key_value_heads"), 8); }
    public int swaHeadDim() { return toInt(tc.get("swa_head_dim"), 128); }
    public int slidingWindowSize() { return toInt(tc.get("sliding_window_size"), 1024); }

    /** 官方 {@code layer_types}：{@code "hybrid_sliding"} 或 {@code "hybrid"}。 */
    public List<String> layerTypes() {
        Object o = tc.get("layer_types");
        if (!(o instanceof List)) return Collections.emptyList();
        List<String> out = new ArrayList<>();
        for (Object x : (List<Object>) o) out.add(String.valueOf(x));
        return out;
    }

    /** 第 {@code il} 层是不是滑动窗口层。 */
    public boolean isSwa(int il) {
        List<String> lt = layerTypes();
        if (il < lt.size()) return "hybrid_sliding".equals(lt.get(il));
        // 没有 layer_types 时退回 local_layer_ids
        return localLayerIds().contains(il);
    }

    @SuppressWarnings("unchecked")
    public List<Integer> localLayerIds() {
        Object o = tc.get("local_layer_ids");
        if (!(o instanceof List)) return Collections.emptyList();
        List<Integer> out = new ArrayList<>();
        for (Object x : (List<Object>) o) {
            if (x instanceof Number) out.add(((Number) x).intValue());
        }
        return out;
    }

    // ------------------------------------------------------------------
    // 相对位置偏置 / 裁剪 / 缩放
    // ------------------------------------------------------------------

    public int dRel() { return toInt(tc.get("d_rel"), 16); }
    public int relExtent() { return toInt(tc.get("rel_extent"), 1024); }
    public float qkL2ClipThreshold() { return toFloat(tc.get("qk_l2_clip_threshold"), 22.627416997969522f); }
    public float relL2ClipThreshold() { return toFloat(tc.get("rel_l2_clip_threshold"), 8.0f); }
    public int logScalingNFloor() { return toInt(tc.get("log_scaling_n_floor"), 8192); }
    public float logScalingAlpha() { return toFloat(tc.get("log_scaling_alpha"), 0.1f); }

    // ------------------------------------------------------------------
    // 短卷积
    // ------------------------------------------------------------------

    public int sconvKernelSize() { return toInt(tc.get("conv_kernel_size"), 4); }

    // ------------------------------------------------------------------
    // MoE
    // ------------------------------------------------------------------

    public int nRoutedExperts() { return toInt(tc.get("n_routed_experts"), 128); }
    public int numExpertsPerTok() { return toInt(tc.get("num_experts_per_tok"), 8); }
    public int moeIntermediateSize() { return toInt(tc.get("moe_intermediate_size"), 1152); }
    @Override public int intermediateSize() { return toInt(tc.get("intermediate_size"), 1152); }
    public float routeScale() { return toFloat(tc.get("route_scale"), 8.0f); }
    public float mlpGateSoftcap() { return toFloat(tc.get("mlp_gate_softcap"), 4.0f); }
    public float mlpUpSoftcap() { return toFloat(tc.get("mlp_up_softcap"), 25.0f); }
    public String scoringFunc() { return String.valueOf(tc.getOrDefault("scoring_func", "sigmoid")); }

    // ------------------------------------------------------------------
    // 输出
    // ------------------------------------------------------------------

    public float finalLogitSoftcapping() { return toFloat(tc.get("final_logit_softcapping"), 30.0f); }

    // ------------------------------------------------------------------
    // 注意力残差块
    // ------------------------------------------------------------------

    public int nLayersPerAttnResBlock() { return toInt(tc.get("n_layers_per_attn_res_block"), 6); }
    public boolean attnResNormalizeValues() { return toBool(tc.get("attn_res_normalize_values"), true); }

    // ------------------------------------------------------------------
    // 归一化
    // ------------------------------------------------------------------

    @Override public double rmsNormEps() { return toDouble(tc.get("rms_norm_eps"), 1e-6); }
    public boolean useValueNormNoGamma() { return toBool(tc.get("use_value_norm_no_gamma"), true); }

    // ------------------------------------------------------------------
    // 循环
    // ------------------------------------------------------------------

    public int loopLayerIndexStart() { return toInt(tc.get("loop_layer_index_start"), 6); }
    public int loopLayerIndexEnd() { return toInt(tc.get("loop_layer_index_end"), 18); }
    public int loopNumPasses() { return toInt(tc.get("loop_num_passes"), 3); }
    public int loopGateRank() { return toInt(tc.get("loop_gate_rank"), 64); }

    /** 循环层数（{@code end - start}）。 */
    public int numLoopLayers() {
        int n = loopLayerIndexEnd() - loopLayerIndexStart();
        return n > 0 ? n : 0;
    }

    /** 第 {@code il} 层是不是循环层。 */
    public boolean isLoopLayer(int il) {
        return il >= loopLayerIndexStart() && il < loopLayerIndexEnd();
    }

    // ------------------------------------------------------------------
    // 派生属性
    // ------------------------------------------------------------------

    public int headCount(int il) { return isSwa(il) ? swaNumAttentionHeads() : numAttentionHeads(); }
    public int kvHeadCount(int il) { return isSwa(il) ? swaNumKeyValueHeads() : numKeyValueHeads(); }
    public int headDimOf(int il) { return isSwa(il) ? swaHeadDim() : headDim(); }

    /** 第 {@code il} 层的相对距离窗口。 */
    public int relExtentOf(int il) { return isSwa(il) ? slidingWindowSize() : relExtent(); }

    public boolean[] swaFlags() {
        boolean[] f = new boolean[numHiddenLayers()];
        for (int il : localLayerIds()) {
            if (il >= 0 && il < f.length) f[il] = true;
        }
        // layer_types 优先
        List<String> lt = layerTypes();
        if (!lt.isEmpty()) {
            for (int i = 0; i < Math.min(lt.size(), f.length); i++) {
                f[i] = "hybrid_sliding".equals(lt.get(i));
            }
        }
        return f;
    }

    /**
     * 校验配置一致性。
     *
     * @throws IllegalArgumentException 配置非法
     */
    public void validate() {
        if (hiddenSize() <= 0 || numHiddenLayers() <= 0 || numAttentionHeads() <= 0
                || numKeyValueHeads() <= 0 || headDim() <= 0) {
            throw new IllegalArgumentException("Inkling2Loop: 尺寸必须为正");
        }
        if (numAttentionHeads() % numKeyValueHeads() != 0) {
            throw new IllegalArgumentException("Inkling2Loop: head 数必须能被 KV head 数整除");
        }
        if (sconvKernelSize() < 2 || sconvKernelSize() > 64) {
            throw new IllegalArgumentException("Inkling2Loop: 短卷积核大小必须在 [2, 64]，实际 " + sconvKernelSize());
        }
        if (nRoutedExperts() <= 0 || numExpertsPerTok() <= 0 || numExpertsPerTok() > nRoutedExperts()) {
            throw new IllegalArgumentException("Inkling2Loop: MoE 专家参数非法");
        }
        if (unpaddedVocabSize() <= 0 || unpaddedVocabSize() > vocabSize()) {
            throw new IllegalArgumentException("Inkling2Loop: 词表尺寸非法");
        }
        int block = nLayersPerAttnResBlock();
        int s = loopLayerIndexStart(), e = loopLayerIndexEnd();
        if (s < 0 || e > numHiddenLayers() || s >= e) {
            throw new IllegalArgumentException("Inkling2Loop: 循环区间非法: [" + s + ", " + e + ")");
        }
        if (s % block != 0 || e % block != 0) {
            throw new IllegalArgumentException("Inkling2Loop: 循环区间必须是残差块大小的整数倍");
        }
        if (loopNumPasses() < 1) {
            throw new IllegalArgumentException("Inkling2Loop: 循环遍数至少为 1");
        }
        if (loopGateRank() < 1) {
            throw new IllegalArgumentException("Inkling2Loop: gate_rank 必须为正");
        }
    }

    @Override public String modelType() { return MODEL_TYPE_TEXT; }
    @Override public Class<? extends Config> getClass_() { return Inkling2LoopConfig.class; }

    public static Inkling2LoopConfig fromConfigMap(Map<String, Object> parsed) {
        return new Inkling2LoopConfig(PretrainedConfig.fromMap(parsed));
    }

    private static int toInt(Object o, int fallback) {
        return (o instanceof Number) ? ((Number) o).intValue() : fallback;
    }

    private static float toFloat(Object o, float fallback) {
        return (o instanceof Number) ? ((Number) o).floatValue() : fallback;
    }

    private static double toDouble(Object o, double fallback) {
        return (o instanceof Number) ? ((Number) o).doubleValue() : fallback;
    }

    private static boolean toBool(Object o, boolean fallback) {
        return (o instanceof Boolean) ? (Boolean) o : fallback;
    }

    @Override public String toString() {
        return "Inkling2LoopConfig{L=" + numHiddenLayers() + ", d=" + hiddenSize()
                + ", heads=" + numAttentionHeads() + "/" + numKeyValueHeads()
                + ", hd=" + headDim() + ", E=" + nRoutedExperts() + "x" + numExpertsPerTok()
                + ", vocab=" + vocabSize() + "/" + unpaddedVocabSize()
                + ", loop=" + loopLayerIndexStart() + ".." + loopLayerIndexEnd()
                + "x" + loopNumPasses() + ", rank=" + loopGateRank() + '}';
    }
}
