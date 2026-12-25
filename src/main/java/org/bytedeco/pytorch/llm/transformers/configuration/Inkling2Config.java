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
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * <b>Inkling2 / Inkling2Loop 配置</b> —— 对齐 llama.cpp 的
 * {@code llama_model_inkling2::load_arch_hparams}
 * 与 {@code llama_model_inkling2_loop::load_arch_hparams}。
 *
 * <p>Inkling2 是一个<b>混合注意力</b>架构，与常规 LLM 有几处根本差异，
 * 这里逐条列清楚（全部来自上游 llama.cpp {@code src/models/inkling2.cpp}）：</p>
 *
 * <ol>
 *   <li><b>无 RoPE</b> —— 位置信息由「相对位置偏置」承担
 *       （{@code d_rel} 个相对距离 × {@code rel_extent} 个窗口位置）。
 *       上游写死 {@code hparams.rope_pattern.fill(false)}。</li>
 *   <li><b>滑动窗口层</b>（{@code local_layer_ids}）只有 <b>一个</b>输入 norm，
 *       全注意力层有 <b>三个</b>（Q/K/V 各一个）。</li>
 *   <li><b>全注意力层</b>的 K/V 短卷积是<b>输入相关</b>的
 *       （{@code k_sconv.weight_proj} / {@code v_sconv.weight_proj}），
 *       滑动窗口层的是静态的。</li>
 *   <li><b>注意力残差混合</b>（{@code attn_res}）：每 {@code n_layers_per_attn_res_block}
 *       层一组，层与层之间用可学习的 query 做 softmax 混合。</li>
 *   <li><b>SITU 激活</b>：{@code situ(gate, up) = beta·tanh(gate/beta)·sigmoid(gate) · lb·tanh(up/lb)}。</li>
 *   <li><b>注意力 sink</b>：softmax 的分母额外加一项 {@code exp(sink)}。</li>
 * </ol>
 *
 * <p><b>Inkling2Loop</b> 在此之上加了一层「循环」：核心区
 * （{@code core_start..core_end}）的层会被跑 {@code num_passes} 遍，
 * 第 2 遍起每一层会收到上一遍的<b>跨遍消息</b>（message），
 * 由 4 组门控（Q/K/V/FFN 的 down/gain/forget）控制注入量。</p>
 *
 * <p><b>注意</b>：Inkling2 的 {@code config.json} 把语言模型的参数放在
 * {@code text_config} 里；顶层还有 {@code vision_config} 与 {@code mtp_config}。
 * 本类只处理语言模型部分（{@code text_config}）。</p>
 */
public final class Inkling2Config extends Config {

    public static final String MODEL_TYPE = "inkling2_loop";
    public static final String MODEL_TYPE_TEXT = "inkling2";

    private final Map<String, Object> tc;

    public Inkling2Config(PretrainedConfig base) {
        super(base);
        this.tc = textConfig(base.extra());
    }

    /**
     * 取语言模型的参数表。
     *
     * <p>{@code config.json} 顶层有 {@code text_config} 时用它，否则用顶层本身。</p>
     */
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
    /** 不填充的词表大小（输出 logits 只取前这么多列）。 */
    public int unpaddedVocabSize() { return toInt(tc.get("unpadded_vocab_size"), 200058); }

    @Override public int hiddenSize() { return toInt(tc.get("hidden_size"), 2304); }
    @Override public int numHiddenLayers() { return toInt(tc.get("num_hidden_layers"), 24); }
    @Override public int numAttentionHeads() { return toInt(tc.get("num_attention_heads"), 24); }
    @Override public int numKeyValueHeads() { return toInt(tc.get("num_key_value_heads"), 8); }
    @Override public int headDim() { return toInt(tc.get("head_dim"), 128); }

    // ---- 滑动窗口（局部层） ----

    /** 滑动窗口层的 head 数（可与全注意力层不同）。 */
    public int swaNumAttentionHeads() { return toInt(tc.get("swa_num_attention_heads"), 24); }
    public int swaNumKeyValueHeads() { return toInt(tc.get("swa_num_key_value_heads"), 8); }
    public int swaHeadDim() { return toInt(tc.get("swa_head_dim"), 128); }
    /** 滑动窗口大小。 */
    public int slidingWindowSize() { return toInt(tc.get("sliding_window_size"), 1024); }

    /** 哪些层是滑动窗口层（索引列表）。 */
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

    // ---- 相对位置偏置 ----

    /** 相对距离的种数（{@code d_rel}）。 */
    public int dRel() { return toInt(tc.get("d_rel"), 16); }
    /** 相对距离的窗口大小（{@code rel_extent}）。 */
    public int relExtent() { return toInt(tc.get("rel_extent"), 1024); }

    // ---- 裁剪与缩放 ----

    /** Q/K 的 L2 裁剪阈值。 */
    public float qkL2ClipThreshold() { return toFloat(tc.get("qk_l2_clip_threshold"), 22.627416997969522f); }
    /** 相对位置投影的 L2 裁剪阈值。 */
    public float relL2ClipThreshold() { return toFloat(tc.get("rel_l2_clip_threshold"), 8.0f); }
    /** 对数缩放的下限（{@code log_scaling_n_floor}）。 */
    public int logScalingNFloor() { return toInt(tc.get("log_scaling_n_floor"), 8192); }
    /** 对数缩放的系数（{@code log_scaling_alpha}）。 */
    public float logScalingAlpha() { return toFloat(tc.get("log_scaling_alpha"), 0.1f); }

    // ---- 短卷积 ----

    /** 短卷积的核大小（{@code sconv_kernel_size}）。 */
    public int sconvKernelSize() { return toInt(tc.get("sconv_kernel_size"), 4); }

    // ---- MoE ----

    public int nRoutedExperts() { return toInt(tc.get("n_routed_experts"), 128); }
    public int numExpertsPerTok() { return toInt(tc.get("num_experts_per_tok"), 8); }
    @Override public int intermediateSize() { return toInt(tc.get("intermediate_size"), 1152); }
    /** 路由权重的缩放（{@code route_scale}）。 */
    public float routeScale() { return toFloat(tc.get("route_scale"), 8.0f); }
    /** SITU 的 {@code beta}（gate 侧，对应 {@code mlp_gate_softcap}）。 */
    public float mlpGateSoftcap() { return toFloat(tc.get("mlp_gate_softcap"), 4.0f); }
    /** SITU 的 {@code lb}（up 侧，对应 {@code mlp_up_softcap}）。 */
    public float mlpUpSoftcap() { return toFloat(tc.get("mlp_up_softcap"), 25.0f); }
    /** 路由是否带偏置（{@code use_gate_bias}）。 */
    public boolean useGateBias() { return toBool(tc.get("use_gate_bias"), true); }

    // ---- 输出 ----

    /** 最终 logits 的软上限（0 表示不限制）。 */
    public float finalLogitSoftcapping() { return toFloat(tc.get("final_logit_softcapping"), 30.0f); }

    // ---- 注意力残差块 ----

    /** 每多少层一组注意力残差混合。 */
    public int nLayersPerAttnResBlock() { return toInt(tc.get("n_layers_per_attn_res_block"), 6); }
    /** 混合时是否对状态做归一化。 */
    public boolean attnResNormalizeValues() { return toBool(tc.get("attn_res_normalize_values"), true); }

    // ---- 归一化 ----

    @Override public double rmsNormEps() { return toDouble(tc.get("rms_norm_eps"), 1e-6); }
    /** V 的 norm 是否不带 gamma（{@code use_value_norm_no_gamma}）。 */
    public boolean useValueNormNoGamma() { return toBool(tc.get("use_value_norm_no_gamma"), true); }

    // ---- 偏置 ----

    public boolean qBias() { return toBool(tc.get("q_bias"), false); }
    public boolean oBias() { return toBool(tc.get("o_bias"), false); }

    // ---- Inkling2Loop ----

    @SuppressWarnings("unchecked")
    private Map<String, Object> loopConfig() {
        Object o = tc.get("loop_config");
        return (o instanceof Map) ? (Map<String, Object>) o : null;
    }

    /** 是否是 Inkling2Loop（带循环）。 */
    public boolean isLoop() { return loopConfig() != null; }
    /** 循环核心的起始层（含）。 */
    public int loopCoreStart() { return loopConfig() == null ? 0 : toInt(loopConfig().get("core_start"), 0); }
    /** 循环核心的结束层（不含）。 */
    public int loopCoreEnd() { return loopConfig() == null ? 0 : toInt(loopConfig().get("core_end"), 0); }
    /** 循环遍数。 */
    public int loopNumPasses() { return loopConfig() == null ? 0 : toInt(loopConfig().get("num_passes"), 0); }
    /** 门控的秩（{@code gate_rank}）。 */
    public int loopGateRank() { return loopConfig() == null ? 0 : toInt(loopConfig().get("gate_rank"), 0); }
    /** 是否是可变长度循环。 */
    public boolean loopIsVarloop() { return loopConfig() != null && toBool(loopConfig().get("is_varloop"), false); }

    // ------------------------------------------------------------------
    // 派生属性
    // ------------------------------------------------------------------

    /** 第 {@code il} 层是不是滑动窗口层。 */
    public boolean isSwa(int il) {
        return localLayerIds().contains(il);
    }

    /** 第 {@code il} 层的 head 数（滑动窗口层可用不同的 head 数）。 */
    public int headCount(int il) {
        return isSwa(il) ? swaNumAttentionHeads() : numAttentionHeads();
    }

    /** 第 {@code il} 层的 KV head 数。 */
    public int kvHeadCount(int il) {
        return isSwa(il) ? swaNumKeyValueHeads() : numKeyValueHeads();
    }

    /** 第 {@code il} 层的 head 维度。 */
    public int headDimOf(int il) {
        return isSwa(il) ? swaHeadDim() : headDim();
    }

    /**
     * 第 {@code il} 层的相对位置窗口大小。
     *
     * <p>滑动窗口层只看 {@code sliding_window_size}，
     * 全注意力层看完整的 {@code rel_extent}。</p>
     */
    public int relExtentOf(int il) {
        return isSwa(il) ? slidingWindowSize() : relExtent();
    }

    /** 滑动窗口层的布尔数组（按层索引）。 */
    public boolean[] swaFlags() {
        boolean[] f = new boolean[numHiddenLayers()];
        for (int il : localLayerIds()) {
            if (il >= 0 && il < f.length) f[il] = true;
        }
        return f;
    }

    /**
     * 校验配置的一致性（对齐 llama.cpp 的 hparams 校验）。
     *
     * @throws IllegalArgumentException 配置非法
     */
    public void validate() {
        if (hiddenSize() <= 0 || numHiddenLayers() <= 0 || numAttentionHeads() <= 0
                || numKeyValueHeads() <= 0 || headDim() <= 0) {
            throw new IllegalArgumentException("Inkling2: 尺寸必须为正");
        }
        if (numAttentionHeads() % numKeyValueHeads() != 0) {
            throw new IllegalArgumentException("Inkling2: head 数必须能被 KV head 数整除");
        }
        if (dRel() <= 0 || relExtent() <= 0) {
            throw new IllegalArgumentException("Inkling2: 相对位置参数非法");
        }
        if (slidingWindowSize() <= 0 || nLayersPerAttnResBlock() <= 0) {
            throw new IllegalArgumentException("Inkling2: 窗口 / 残差块大小非法");
        }
        if (sconvKernelSize() < 2 || sconvKernelSize() > 64) {
            throw new IllegalArgumentException("Inkling2: 短卷积核大小必须在 [2, 64] 内，实际 " + sconvKernelSize());
        }
        if (qkL2ClipThreshold() <= 0 || relL2ClipThreshold() <= 0
                || mlpGateSoftcap() <= 0 || mlpUpSoftcap() <= 0) {
            throw new IllegalArgumentException("Inkling2: 裁剪 / 激活参数必须为正");
        }
        if (logScalingNFloor() <= 0 || logScalingAlpha() < 0) {
            throw new IllegalArgumentException("Inkling2: 对数缩放参数非法");
        }
        if (nRoutedExperts() <= 0 || numExpertsPerTok() <= 0 || numExpertsPerTok() > nRoutedExperts()) {
            throw new IllegalArgumentException("Inkling2: MoE 专家参数非法");
        }
        if (unpaddedVocabSize() <= 0 || unpaddedVocabSize() > vocabSize()) {
            throw new IllegalArgumentException("Inkling2: 词表尺寸非法");
        }
        if (isLoop()) {
            int minPasses = loopIsVarloop() ? 1 : 2;
            int block = nLayersPerAttnResBlock();
            if (loopCoreStart() <= 0 || loopCoreStart() >= loopCoreEnd()
                    || loopCoreEnd() > numHiddenLayers()
                    || loopCoreStart() % block != 0
                    || loopCoreEnd() % block != 0) {
                throw new IllegalArgumentException("Inkling2Loop: 循环核心区间非法: ["
                        + loopCoreStart() + ", " + loopCoreEnd() + ")");
            }
            if (loopNumPasses() < minPasses) {
                throw new IllegalArgumentException("Inkling2Loop: 循环遍数至少为 " + minPasses);
            }
            if (loopGateRank() < 1) {
                throw new IllegalArgumentException("Inkling2Loop: gate_rank 必须为正");
            }
        }
    }

    @Override public String modelType() {
        return isLoop() ? MODEL_TYPE : MODEL_TYPE_TEXT;
    }

    @Override public Class<? extends Config> getClass_() { return Inkling2Config.class; }

    /**
     * 从 {@code config.json} 的解析结果构造配置。
     *
     * @param parsed {@code config.json} 的解析结果
     * @return 配置
     */
    public static Inkling2Config fromConfigMap(Map<String, Object> parsed) {
        return new Inkling2Config(PretrainedConfig.fromMap(parsed));
    }

    private static int toInt(Object o, int fallback) {
        if (o instanceof Number) return ((Number) o).intValue();
        return fallback;
    }

    private static float toFloat(Object o, float fallback) {
        if (o instanceof Number) return ((Number) o).floatValue();
        return fallback;
    }

    private static double toDouble(Object o, double fallback) {
        if (o instanceof Number) return ((Number) o).doubleValue();
        return fallback;
    }

    private static boolean toBool(Object o, boolean fallback) {
        if (o instanceof Boolean) return (Boolean) o;
        return fallback;
    }

    @Override
    public String toString() {
        return "Inkling2Config{L=" + numHiddenLayers() + ", d=" + hiddenSize()
                + ", heads=" + numAttentionHeads() + "/" + numKeyValueHeads()
                + ", hd=" + headDim() + ", E=" + nRoutedExperts() + "x" + numExpertsPerTok()
                + ", vocab=" + vocabSize() + ", swa=" + localLayerIds().size()
                + ", loop=" + (isLoop()
                    ? (loopCoreStart() + ".." + loopCoreEnd() + "x" + loopNumPasses()) : "no")
                + '}';
    }
}
