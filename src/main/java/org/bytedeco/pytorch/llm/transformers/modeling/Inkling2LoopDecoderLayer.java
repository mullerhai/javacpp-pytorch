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
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.configuration.Inkling2LoopConfig;
import org.bytedeco.pytorch.nn.Module;

import java.util.Map;

/**
 * <b>Inkling2Loop decoder 层</b> —— 对齐官方的四类层：
 * <ul>
 *   <li>{@code Inkling2LoopSlidingDecoderLayer}（滑动窗口，非循环）</li>
 *   <li>{@code Inkling2LoopFullDecoderLayer}（全注意力，非循环）</li>
 *   <li>{@code Inkling2LoopSlidingLoopDecoderLayer}（滑动窗口，循环）</li>
 *   <li>{@code Inkling2LoopFullLoopDecoderLayer}（全注意力，循环）</li>
 * </ul>
 *
 * <p>四类层的差别只有三处：</p>
 * <table border="1">
 *   <caption>四类层的差异</caption>
 *   <tr><th></th><th>滑动窗口层</th><th>全注意力层</th></tr>
 *   <tr><td>attention_input 的 query 数</td><td>1</td><td>3（Q/K/V 各一个）</td></tr>
 *   <tr><td>输入 norm</td><td>1 个（{@code input_layernorm}）</td>
 *       <td>3 个（{@code q/k/v_input_layernorm}）</td></tr>
 *   <tr><td>K/V 短卷积</td><td>静态</td><td>动态</td></tr>
 *   <tr><td>Q 的 norm</td><td>{@code ScaledL2Clip}</td><td>{@code LogScaledL2Clip}</td></tr>
 *   <tr><td>相对位置偏置</td><td>无 log scaling</td><td>有 log scaling</td></tr>
 * </table>
 *
 * <p>循环层额外多 4 个 {@code MessageGate}（Q/K/V/MLP 各一个）。</p>
 *
 * <h2>官方源码 ↔ 本类 对照（滑动窗口循环层）</h2>
 * <pre>
 *   block_residual = hidden_states
 *   hidden_states = self.attention_input(block_states, hidden_states)[0]
 *
 *   if messages is None:
 *       query_hidden_states = key_hidden_states = value_hidden_states = self.input_layernorm(hidden_states)
 *   else:
 *       query_message, key_message, value_message, mlp_message = messages.unbind(-2)
 *       query_hidden_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
 *       key_hidden_states   = self.input_layernorm(self.k_message_gate(hidden_states, key_message))
 *       value_hidden_states = self.input_layernorm(self.v_message_gate(hidden_states, value_message))
 *
 *   hidden_states, _ = self.self_attn(hidden_states=query_hidden_states.to(dtype), ...)
 *   hidden_states = self.post_attention_convolution(hidden_states, ...)
 *
 *   residual = hidden_states = hidden_states.float()
 *   if self.is_block_boundary:
 *       block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
 *   else:
 *       residual = hidden_states = block_residual.float() + hidden_states
 *
 *   hidden_states = self.mlp_input(block_states, hidden_states)[0]
 *   if messages is not None:
 *       hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
 *   hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
 *   hidden_states = self.post_mlp_convolution(hidden_states, ...)
 *   return (residual + hidden_states).to(dtype)
 * </pre>
 *
 * <p><b>⚠️ 重要</b>：{@code is_block_boundary} 时，层内把
 * {@code block_residual}（<b>层的输入</b>）追加到 {@code block_states}，
 * 而 {@code residual} 保持等于 {@code hidden_states}（<b>不含</b> block_residual）。
 * 非边界层则 {@code residual = block_residual + hidden_states}。
 * 这个区别<b>直接影响</b>跨层残差混合的结果，必须严格区分。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class Inkling2LoopDecoderLayer extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private final Inkling2LoopConfig config;
    private final int layerIdx;
    private final boolean isSwa;
    private final boolean isLoop;

    // ---- 注意力残差混合 ----
    /** {@code attention_input} 的 query（layer 0 为 null）。 */
    private final Tensor attentionInputQuery;
    /** {@code mlp_input} 的 query。 */
    private final Tensor mlpInputQuery;

    // ---- 注意力 ----
    /** Q 投影权重 {@code [num_heads*head_dim, hidden]}。 */
    private final Tensor qProjWeight;
    /** Q 的 L2 clip scale {@code [num_heads, head_dim]}。 */
    private final Tensor qProjNormScale;
    /** K 投影权重 {@code [kv_heads*head_dim, hidden]}。 */
    private final Tensor kProjWeight;
    /** K 的静态短卷积权重 {@code [kv_heads*head_dim, 1, kernel]}（仅滑动窗口层）。 */
    private final Tensor kSconvWeight;
    /** K 的动态短卷积静态抽头 {@code [kernel, kv_heads*head_dim]}（仅全注意力层）。 */
    private final Tensor kSconvStaticW;
    /** K 的动态短卷积投影 {@code [num_heads*kernel, hidden]}（仅全注意力层）。 */
    private final Tensor kSconvWeightProj;
    /** V 投影权重 {@code [kv_heads*head_dim, hidden]}。 */
    private final Tensor vProjWeight;
    /** V 的静态短卷积权重。 */
    private final Tensor vSconvWeight;
    /** V 的动态短卷卷静态抽头。 */
    private final Tensor vSconvStaticW;
    /** V 的动态短卷积投影。 */
    private final Tensor vSconvWeightProj;
    /** O 投影的 gate {@code [num_heads*head_dim, hidden]}。 */
    private final Tensor oProjGateWeight;
    /** O 投影 {@code [hidden, num_heads*head_dim]}。 */
    private final Tensor oProjWeight;
    /** 注意力 sink {@code [num_heads, hidden]}。 */
    private final Tensor sinkProjWeight;
    /** 相对位置偏置的 linear {@code [num_heads*d_rel, hidden]}。 */
    private final Tensor relBiasLinearWeight;
    /** 相对位置偏置的 proj {@code [d_rel, rel_extent]}。 */
    private final Tensor relBiasProj;
    /** 相对位置 norm 的 scale {@code [num_heads, d_rel]}。 */
    private final Tensor relBiasNormScale;

    // ---- norm ----
    /** 滑动窗口层的输入 norm（全注意力层用 q/k/v 三个）。 */
    private final Tensor inputLayernormWeight;
    private final Tensor qInputLayernormWeight;
    private final Tensor kInputLayernormWeight;
    private final Tensor vInputLayernormWeight;
    private final Tensor postAttentionLayernormWeight;

    // ---- 卷积 ----
    private final Tensor postAttentionConvWeight;
    private final Tensor postMlpConvWeight;

    // ---- MoE ----
    /** 路由权重 {@code [num_experts, hidden]}。 */
    private final Tensor gateWeight;
    /** 路由偏置 {@code [num_experts]}。 */
    private final Tensor gateBias;
    /** 专家的 gate_up 投影 {@code [E, 2*inter, hidden]}。 */
    private final Tensor gateUpProj;
    /** 专家的 down 投影 {@code [E, hidden, inter]}。 */
    private final Tensor downProj;

    // ---- 循环消息门控 ----
    private final Tensor qGateDown;
    private final Tensor qGateForget;
    private final Tensor qGateMessage;
    private final Tensor kGateDown;
    private final Tensor kGateForget;
    private final Tensor kGateMessage;
    private final Tensor vGateDown;
    private final Tensor vGateForget;
    private final Tensor vGateMessage;
    private final Tensor mlpGateDown;
    private final Tensor mlpGateForget;
    private final Tensor mlpGateMessage;

    // ==================================================================
    // 构造
    // ==================================================================

    public Inkling2LoopDecoderLayer(Inkling2LoopConfig config, int layerIdx,
                                    boolean isSwa, boolean isLoop) {
        super("Inkling2LoopDecoderLayer");
        this.config = config;
        this.layerIdx = layerIdx;
        this.isSwa = isSwa;
        this.isLoop = isLoop;

        int hidden = config.hiddenSize();
        int nHead = config.headCount(layerIdx);
        int nKvHead = config.kvHeadCount(layerIdx);
        int headDim = config.headDimOf(layerIdx);
        int kernel = config.sconvKernelSize();
        int dRel = config.dRel();
        int relExt = config.relExtentOf(layerIdx);
        int nExperts = config.nRoutedExperts();
        int inter = config.moeIntermediateSize();
        int rank = config.loopGateRank();

        TensorOptions f32 = new TensorOptions(ScalarType.Float);
        TensorOptions bf16 = new TensorOptions(ScalarType.BFloat16);

        // ---- 注意力残差混合 ----
        // 官方：attention_input 只有 layer_idx > 0 时才有
        // 滑动窗口层 1 个 query，全注意力层 3 个 query
        if (layerIdx > 0) {
            int nQueries = isSwa ? 1 : 3;
            this.attentionInputQuery = register_parameter("attention_input.query",
                    torch.zeros(new long[]{nQueries, hidden}, f32));
        } else {
            this.attentionInputQuery = null;
        }
        this.mlpInputQuery = register_parameter("mlp_input.query",
                torch.zeros(new long[]{1, hidden}, f32));

        // ---- 注意力投影 ----
        this.qProjWeight = register_parameter("self_attn.q_proj.linear.weight",
                torch.zeros(new long[]{(long) nHead * headDim, hidden}, bf16));
        this.qProjNormScale = register_parameter("self_attn.q_proj.norm.scale",
                torch.ones(new long[]{nHead, headDim}, bf16));
        this.kProjWeight = register_parameter("self_attn.k_proj.linear.weight",
                torch.zeros(new long[]{(long) nKvHead * headDim, hidden}, bf16));
        this.vProjWeight = register_parameter("self_attn.v_proj.linear.weight",
                torch.zeros(new long[]{(long) nKvHead * headDim, hidden}, bf16));

        if (isSwa) {
            // 滑动窗口层：静态深度卷积 [kv_heads*head_dim, 1, kernel]
            this.kSconvWeight = register_parameter("self_attn.k_proj.sconv.conv1d.weight",
                    torch.zeros(new long[]{(long) nKvHead * headDim, 1, kernel}, bf16));
            this.vSconvWeight = register_parameter("self_attn.v_proj.sconv.conv1d.weight",
                    torch.zeros(new long[]{(long) nKvHead * headDim, 1, kernel}, bf16));
            this.kSconvStaticW = null;
            this.kSconvWeightProj = null;
            this.vSconvStaticW = null;
            this.vSconvWeightProj = null;
        } else {
            // 全注意力层：动态短卷积 static_weight [kernel, kv_heads*head_dim]
            //                                  weight_proj [num_heads*kernel, hidden]
            this.kSconvWeight = null;
            this.vSconvWeight = null;
            this.kSconvStaticW = register_parameter("self_attn.k_proj.sconv.static_weight",
                    torch.zeros(new long[]{kernel, (long) nKvHead * headDim}, bf16));
            this.kSconvWeightProj = register_parameter("self_attn.k_proj.sconv.weight_proj.weight",
                    torch.zeros(new long[]{(long) nHead * kernel, hidden}, bf16));
            this.vSconvStaticW = register_parameter("self_attn.v_proj.sconv.static_weight",
                    torch.zeros(new long[]{kernel, (long) nKvHead * headDim}, bf16));
            this.vSconvWeightProj = register_parameter("self_attn.v_proj.sconv.weight_proj.weight",
                    torch.zeros(new long[]{(long) nHead * kernel, hidden}, bf16));
        }

        this.oProjGateWeight = register_parameter("self_attn.o_proj.gate_proj.weight",
                torch.zeros(new long[]{(long) nHead * headDim, hidden}, bf16));
        this.oProjWeight = register_parameter("self_attn.o_proj.linear.weight",
                torch.zeros(new long[]{hidden, (long) nHead * headDim}, bf16));
        this.sinkProjWeight = register_parameter("self_attn.sink_proj.weight",
                torch.zeros(new long[]{nHead, hidden}, bf16));
        this.relBiasLinearWeight = register_parameter("self_attn.relative_position_bias.linear.weight",
                torch.zeros(new long[]{(long) nHead * dRel, hidden}, bf16));
        this.relBiasProj = register_parameter("self_attn.relative_position_bias.proj",
                torch.zeros(new long[]{dRel, relExt}, bf16));
        this.relBiasNormScale = register_parameter("self_attn.relative_position_bias.norm.scale",
                torch.ones(new long[]{nHead, dRel}, bf16));

        // ---- norm ----
        if (isSwa) {
            this.inputLayernormWeight = register_parameter("input_layernorm.weight",
                    torch.ones(new long[]{hidden}, f32));
            this.qInputLayernormWeight = null;
            this.kInputLayernormWeight = null;
            this.vInputLayernormWeight = null;
        } else {
            this.inputLayernormWeight = null;
            this.qInputLayernormWeight = register_parameter("q_input_layernorm.weight",
                    torch.ones(new long[]{hidden}, f32));
            this.kInputLayernormWeight = register_parameter("k_input_layernorm.weight",
                    torch.ones(new long[]{hidden}, f32));
            this.vInputLayernormWeight = register_parameter("v_input_layernorm.weight",
                    torch.ones(new long[]{hidden}, f32));
        }
        this.postAttentionLayernormWeight = register_parameter("post_attention_layernorm.weight",
                torch.ones(new long[]{hidden}, f32));

        // ---- 卷积 ----
        this.postAttentionConvWeight = register_parameter("post_attention_convolution.conv1d.weight",
                torch.zeros(new long[]{hidden, 1, kernel}, bf16));
        this.postMlpConvWeight = register_parameter("post_mlp_convolution.conv1d.weight",
                torch.zeros(new long[]{hidden, 1, kernel}, bf16));

        // ---- MoE ----
        this.gateWeight = register_parameter("mlp.gate.weight",
                torch.zeros(new long[]{nExperts, hidden}, f32));
        this.gateBias = register_parameter("mlp.gate.e_score_correction_bias",
                torch.zeros(new long[]{nExperts}, f32));
        this.gateUpProj = register_parameter("mlp.experts.gate_up_proj",
                torch.zeros(new long[]{nExperts, 2L * inter, hidden}, bf16));
        this.downProj = register_parameter("mlp.experts.down_proj",
                torch.zeros(new long[]{nExperts, hidden, inter}, bf16));

        // ---- 循环消息门控 ----
        if (isLoop) {
            this.qGateDown = register_parameter("q_message_gate.down_proj.weight",
                    torch.zeros(new long[]{rank, 2L * hidden}, f32));
            this.qGateForget = register_parameter("q_message_gate.forget_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.qGateMessage = register_parameter("q_message_gate.message_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.kGateDown = register_parameter("k_message_gate.down_proj.weight",
                    torch.zeros(new long[]{rank, 2L * hidden}, f32));
            this.kGateForget = register_parameter("k_message_gate.forget_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.kGateMessage = register_parameter("k_message_gate.message_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.vGateDown = register_parameter("v_message_gate.down_proj.weight",
                    torch.zeros(new long[]{rank, 2L * hidden}, f32));
            this.vGateForget = register_parameter("v_message_gate.forget_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.vGateMessage = register_parameter("v_message_gate.message_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.mlpGateDown = register_parameter("mlp_message_gate.down_proj.weight",
                    torch.zeros(new long[]{rank, 2L * hidden}, f32));
            this.mlpGateForget = register_parameter("mlp_message_gate.forget_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
            this.mlpGateMessage = register_parameter("mlp_message_gate.message_gate_proj.weight",
                    torch.zeros(new long[]{hidden, rank}, f32));
        } else {
            this.qGateDown = this.qGateForget = this.qGateMessage = null;
            this.kGateDown = this.kGateForget = this.kGateMessage = null;
            this.vGateDown = this.vGateForget = this.vGateMessage = null;
            this.mlpGateDown = this.mlpGateForget = this.mlpGateMessage = null;
        }
    }

    public int layerIdx() { return layerIdx; }
    public boolean isSwa() { return isSwa; }
    public boolean isLoop() { return isLoop; }

    /** 该层是不是「注意力残差块」的边界（每 {@code blockSize} 层一个）。 */
    public boolean isBlockBoundary(int blockSize) {
        return layerIdx % blockSize == 0;
    }

    // ==================================================================
    // 前向
    // ==================================================================

    /**
     * 层前向。
     *
     * @param hidden      当前状态 {@code [seq, hidden]}
     * @param blockStates 历史块 {@code [seq, n_blocks, hidden]}
     * @param messages    跨轮消息 {@code [seq, 4, hidden]}（非循环层传 null）
     * @param positionIds 位置 id {@code [seq]}
     * @param relDist     相对距离 {@code [seq, seq]}
     * @return 新的 hidden states {@code [seq, hidden]}
     */
    public Tensor forward(Tensor hidden, Tensor blockStates, Tensor messages,
                          Tensor positionIds, Tensor relDist) {
        ScalarType dtype = hidden.scalar_type();
        Tensor blockResidual = hidden;

        // ---- 1. attention_input：跨层残差混合 ----
        // 官方：hidden_states = self.attention_input(block_states, hidden_states)[0]
        // 滑动窗口层 → 1 个 query，取第 0 个
        // 全注意力层 → 3 个 query，分别给 Q / K / V
        Tensor qHidden, kHidden, vHidden;
        // raw 版本（norm 之前），供循环层的消息门控使用
        Tensor rawQHidden = null, rawKHidden = null, rawVHidden = null;
        if (isSwa) {
            Tensor mixed;
            if (attentionInputQuery != null) {
                mixed = Inkling2Ops.blockAttentionResidual(blockStates, hidden,
                        attentionInputQuery, config.rmsNormEps()).select(1, 0);
            } else {
                mixed = hidden;   // layer 0 没有 attention_input
            }
            rawQHidden = mixed;
            rawKHidden = mixed;
            rawVHidden = mixed;
            Tensor normed = Inkling2Ops.rmsNorm(mixed, inputLayernormWeight,
                    config.rmsNormEps()).to(dtype);
            qHidden = normed;
            kHidden = normed;
            vHidden = normed;
        } else {
            Tensor mixed;
            if (attentionInputQuery != null) {
                mixed = Inkling2Ops.blockAttentionResidual(blockStates, hidden,
                        attentionInputQuery, config.rmsNormEps());
            } else {
                // layer 0：官方是 query_hidden_states = key_hidden_states = value_hidden_states = hidden_states
                mixed = hidden.unsqueeze(1).expand(new long[]{1, 3, hidden.size(1)});
            }
            rawQHidden = mixed.select(1, 0);
            rawKHidden = mixed.select(1, 1);
            rawVHidden = mixed.select(1, 2);
            qHidden = Inkling2Ops.rmsNorm(rawQHidden, qInputLayernormWeight,
                    config.rmsNormEps()).to(dtype);
            kHidden = Inkling2Ops.rmsNorm(rawKHidden, kInputLayernormWeight,
                    config.rmsNormEps()).to(dtype);
            vHidden = Inkling2Ops.rmsNorm(rawVHidden, vInputLayernormWeight,
                    config.rmsNormEps()).to(dtype);
        }

        // ---- 2. 循环层：消息门控 ----
        // 官方顺序（Inkling2LoopSlidingLoopDecoderLayer.forward）：
        //   query_hidden_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
        // 注意 gate 的输入是 **attention_input 之后、norm 之前** 的 hidden_states。
        // 所以这里必须保留 raw 版本，不能拿已经 norm 过的 qHidden 去 gate。
        Tensor mlpMessage = null;
        if (isLoop && messages != null) {
            Tensor qRaw = rawQHidden != null ? rawQHidden : qHidden;
            Tensor kRaw = rawKHidden != null ? rawKHidden : kHidden;
            Tensor vRaw = rawVHidden != null ? rawVHidden : vHidden;
            // 滑动窗口层用 input_layernorm（一个）；
            // 全注意力层用 q/k/v_input_layernorm（各一个）。
            Tensor qGamma = isSwa ? inputLayernormWeight : qInputLayernormWeight;
            Tensor kGamma = isSwa ? inputLayernormWeight : kInputLayernormWeight;
            Tensor vGamma = isSwa ? inputLayernormWeight : vInputLayernormWeight;
            qHidden = normAfterGate(qRaw, messages.select(1, 0),
                    qGateDown, qGateForget, qGateMessage, qGamma);
            kHidden = normAfterGate(kRaw, messages.select(1, 1),
                    kGateDown, kGateForget, kGateMessage, kGamma);
            vHidden = normAfterGate(vRaw, messages.select(1, 2),
                    vGateDown, vGateForget, vGateMessage, vGamma);
            mlpMessage = messages.select(1, 3);
        }

        // ---- 3. 注意力 ----
        hidden = attentionForward(qHidden, kHidden, vHidden, positionIds, relDist);

        // ---- 4. 注意力后的卷积 ----
        hidden = Inkling2Ops.shortConv(hidden, postAttentionConvWeight, config.sconvKernelSize());

        // ---- 5. 残差 & 块边界 ----
        // 官方：
        //   residual = hidden_states = hidden_states.float()
        //   if is_block_boundary:
        //       block_states = cat([block_states, block_residual.unsqueeze(-2)])
        //   else:
        //       residual = hidden_states = block_residual.float() + hidden_states
        float[] residualAndBlocks = null;
        Tensor residual;
        if (isBlockBoundary(config.nLayersPerAttnResBlock())) {
            residual = hidden.to(ScalarType.Float);
        } else {
            residual = blockResidual.to(ScalarType.Float).add(hidden.to(ScalarType.Float));
        }

        // ---- 6. mlp_input 残差混合 ----
        // 官方：block_states 已含本层追加的 block_residual（边界层）
        Tensor effectiveBlockStates = blockStates;
        if (isBlockBoundary(config.nLayersPerAttnResBlock())) {
            effectiveBlockStates = torch.cat(new org.bytedeco.pytorch.TensorVector(
                    blockStates, blockResidual.unsqueeze(1)), 1);
        }
        Tensor mlpMixed = Inkling2Ops.blockAttentionResidual(effectiveBlockStates, hidden,
                mlpInputQuery, config.rmsNormEps());
        hidden = mlpMixed.select(1, 0);

        // ---- 7. MLP 消息门控（循环层）----
        if (mlpMessage != null) {
            hidden = Inkling2Ops.messageGate(hidden, mlpMessage, mlpGateDown,
                    mlpGateForget, mlpGateMessage, config.rmsNormEps());
        }

        // ---- 8. MoE ----
        hidden = Inkling2Ops.rmsNorm(hidden, postAttentionLayernormWeight,
                config.rmsNormEps()).to(dtype);
        hidden = mlpForward(hidden);

        // ---- 9. MLP 后的卷积 ----
        hidden = Inkling2Ops.shortConv(hidden, postMlpConvWeight, config.sconvKernelSize());

        return residual.add(hidden).to(dtype);
    }

    /** 门控后再 norm（官方顺序：先 gate，再 norm）。 */
    private Tensor normAfterGate(Tensor x, Tensor message, Tensor down, Tensor forget,
                                 Tensor msgProj, Tensor gamma) {
        Tensor gated = Inkling2Ops.messageGate(x, message, down, forget, msgProj,
                config.rmsNormEps());
        return Inkling2Ops.rmsNorm(gated, gamma, config.rmsNormEps());
    }

    // ==================================================================
    // 注意力
    // ==================================================================

    /**
     * {@code Inkling2LoopSlidingAttention} / {@code Inkling2LoopFullAttention}。
     */
    private Tensor attentionForward(Tensor qHidden, Tensor kHidden, Tensor vHidden,
                                    Tensor positionIds, Tensor relDist) {
        int nHead = config.headCount(layerIdx);
        int nKvHead = config.kvHeadCount(layerIdx);
        int headDim = config.headDimOf(layerIdx);
        int relExt = config.relExtentOf(layerIdx);
        boolean logScaling = !isSwa;   // 全注意力层用 LogScaledL2Clip
        long seqLen = qHidden.size(0);

        // ---- Q ----
        // 官方：self.q_proj(hidden_states, position_ids)
        //   linear → view(..., num_heads, head_dim) → norm → transpose(1,2)
        Tensor qLinear = qProjWeight.matmul(qHidden.transpose(0, 1)).transpose(0, 1);
        Tensor q = Inkling2Ops.logScaledL2Clip(
                qLinear.reshape(new long[]{seqLen, nHead, headDim}),
                qProjNormScale, positionIds, config.qkL2ClipThreshold(),
                config.logScalingAlpha(), config.logScalingNFloor());
        if (!logScaling) {
            q = Inkling2Ops.scaledL2Clip(
                    qLinear.reshape(new long[]{seqLen, nHead, headDim}),
                    qProjNormScale, config.qkL2ClipThreshold());
        }

        // ---- K ----
        // 官方：self.k_proj(key_hidden_states)
        //   linear → sconv(states, hidden_states) → view(..., kv_heads, head_dim) → L2Clip → transpose(1,2)
        Tensor kLinear = kProjWeight.matmul(kHidden.transpose(0, 1)).transpose(0, 1);
        Tensor kConv = convForward(kLinear, kHidden, kSconvWeight, kSconvStaticW, kSconvWeightProj,
                nKvHead, headDim);
        Tensor k = Inkling2Ops.l2Clip(
                kConv.reshape(new long[]{seqLen, nKvHead, headDim}),
                config.qkL2ClipThreshold());

        // ---- V ----
        // 官方：self.v_proj(value_hidden_states)
        //   linear → sconv → view → UnweightedRMSNorm → transpose(1,2)
        Tensor vLinear = vProjWeight.matmul(vHidden.transpose(0, 1)).transpose(0, 1);
        Tensor vConv = convForward(vLinear, vHidden, vSconvWeight, vSconvStaticW, vSconvWeightProj,
                nKvHead, headDim);
        Tensor v = Inkling2Ops.rmsNormNoGamma(
                vConv.reshape(new long[]{seqLen, nKvHead, headDim}),
                config.rmsNormEps());

        // ---- 相对位置偏置 ----
        // 官方：self.relative_position_bias(hidden_states, relative_distance, position_ids)
        //   注意用的是 **query 的输入** hidden_states（不是 norm 后的）
        Tensor bias = Inkling2Ops.relativePositionBias(qHidden, relDist, positionIds,
                relBiasLinearWeight, relBiasProj, relBiasNormScale, nHead, config.dRel(),
                relExt, logScaling, config.relL2ClipThreshold(),
                config.logScalingAlpha(), config.logScalingNFloor());

        // ---- 因果 + 滑动窗口掩码 ----
        Tensor mask = causalMask(seqLen, seqLen, relDist, config.slidingWindowSize(), isSwa);
        bias = bias.add(mask);

        // ---- sink ----
        // 官方：self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        Tensor sinks = sinkProjWeight.matmul(qHidden.transpose(0, 1)).transpose(0, 1);
        sinks = sinks.unsqueeze(2);   // [seq, n_head, 1]

        // ---- 注意力 ----
        Tensor attn = Inkling2Ops.attention(q, k, v, bias, sinks, nHead, nKvHead,
                Math.pow(headDim, -0.5));
        // [seq, n_head, head_dim] → [seq, n_head*head_dim]
        Tensor attnFlat = attn.reshape(new long[]{seqLen, (long) nHead * headDim});

        // ---- 输出投影（带 gate）----
        // 官方：self.o_proj(attn_output, hidden_states)
        //   gate = sigmoid(gate_proj(hidden_states).float())
        //   return linear((attn_output.float() * gate).to(attn_output.dtype))
        Tensor gate = torch.sigmoid(
                oProjGateWeight.matmul(qHidden.transpose(0, 1)).transpose(0, 1).to(ScalarType.Float));
        Tensor gated = attnFlat.to(ScalarType.Float).mul(gate).to(attnFlat.scalar_type());
        return oProjWeight.matmul(gated.transpose(0, 1)).transpose(0, 1);
    }

    /**
     * 短卷积（静态或动态）。
     *
     * @param linear    linear 投影结果 {@code [seq, kv_heads*head_dim]}
     * @param dynamicIn 动态抽头的输入（全注意力层用 hidden states）
     */
    private Tensor convForward(Tensor linear, Tensor dynamicIn, Tensor staticWeight,
                               Tensor staticW, Tensor weightProj, int nKvHead, int headDim) {
        int kernel = config.sconvKernelSize();
        if (isSwa) {
            // 静态深度卷积：weight [channels, 1, kernel]
            return Inkling2Ops.shortConv(linear, staticWeight, kernel);
        }
        // 动态短卷积：static_w [kernel, channels]，weight_proj [num_heads*kernel, hidden]
        int nHeads = config.headCount(layerIdx);
        return Inkling2Ops.dynamicShortConv(linear, staticW, dynamicIn, weightProj, kernel, nHeads);
    }

    /**
     * 因果掩码（滑动窗口层额外屏蔽窗口外的 key）。
     *
     * <p>官方的滑动窗口掩码是
     * {@code and_masks(sliding_window_overlay(w), causal_mask_function)}：
     * 可见条件是 {@code kv_idx <= q_idx}（因果）<b>且</b>
     * {@code kv_idx <= q_idx - w} 为假，即 {@code kv_idx > q_idx - w} 被屏蔽。
     * 换句话说，可见窗口是 {@code [q_idx - w + 1, q_idx]}（共 w 个位置）。</p>
     *
     * @return {@code [1, 1, qLen, kvLen]}
     */
    private static Tensor causalMask(long qLen, long kvLen, Tensor relDist,
                                     int slidingWindow, boolean isSwa) {
        Tensor mask = Inkling2Ops.causalMask(qLen, kvLen);
        if (isSwa) {
            // 相对距离 > slidingWindow 的位置不可见
            // relDist = q_pos - kv_pos，可见条件 relDist <= slidingWindow
            Tensor tooFar = relDist.gt(new Scalar(slidingWindow)).unsqueeze(0).unsqueeze(0);
            mask = mask.masked_fill(tooFar, new Scalar(Float.NEGATIVE_INFINITY));
        }
        return mask;
    }

    // ==================================================================
    // MoE
    // ==================================================================

    /** {@code Inkling2LoopSparseMoeBlock}。 */
    private Tensor mlpForward(Tensor hidden) {
        int nExperts = config.nRoutedExperts();
        int topK = config.numExpertsPerTok();
        int inter = config.moeIntermediateSize();

        long nTokens = hidden.size(0);
        Tensor flat = hidden.reshape(new long[]{nTokens, hidden.size(1)});

        Tensor[] idxOut = new Tensor[1];
        Tensor[] wOut = new Tensor[1];
        Inkling2Ops.topKRoute(flat, gateWeight, gateBias, topK, config.routeScale(),
                idxOut, wOut);

        Tensor out = Inkling2LoopTextModel.expertsForward(flat, gateUpProj, downProj,
                idxOut[0], wOut[0], nExperts, inter, topK,
                config.mlpGateSoftcap(), config.mlpUpSoftcap());

        return out.reshape(hidden.sizes().vec().get());
    }

    // ==================================================================
    // 权重访问（供加载器使用）
    // ==================================================================

    /** 暴露所有可加载参数（名字 → 张量）。 */
    public void collectParameters(Map<String, Tensor> out, String prefix) {
        put(out, prefix + "attention_input.query", attentionInputQuery);
        put(out, prefix + "mlp_input.query", mlpInputQuery);
        put(out, prefix + "self_attn.q_proj.linear.weight", qProjWeight);
        put(out, prefix + "self_attn.q_proj.norm.scale", qProjNormScale);
        put(out, prefix + "self_attn.k_proj.linear.weight", kProjWeight);
        put(out, prefix + "self_attn.k_proj.sconv.conv1d.weight", kSconvWeight);
        put(out, prefix + "self_attn.k_proj.sconv.static_weight", kSconvStaticW);
        put(out, prefix + "self_attn.k_proj.sconv.weight_proj.weight", kSconvWeightProj);
        put(out, prefix + "self_attn.v_proj.linear.weight", vProjWeight);
        put(out, prefix + "self_attn.v_proj.sconv.conv1d.weight", vSconvWeight);
        put(out, prefix + "self_attn.v_proj.sconv.static_weight", vSconvStaticW);
        put(out, prefix + "self_attn.v_proj.sconv.weight_proj.weight", vSconvWeightProj);
        put(out, prefix + "self_attn.o_proj.gate_proj.weight", oProjGateWeight);
        put(out, prefix + "self_attn.o_proj.linear.weight", oProjWeight);
        put(out, prefix + "self_attn.sink_proj.weight", sinkProjWeight);
        put(out, prefix + "self_attn.relative_position_bias.linear.weight", relBiasLinearWeight);
        put(out, prefix + "self_attn.relative_position_bias.proj", relBiasProj);
        put(out, prefix + "self_attn.relative_position_bias.norm.scale", relBiasNormScale);
        put(out, prefix + "input_layernorm.weight", inputLayernormWeight);
        put(out, prefix + "q_input_layernorm.weight", qInputLayernormWeight);
        put(out, prefix + "k_input_layernorm.weight", kInputLayernormWeight);
        put(out, prefix + "v_input_layernorm.weight", vInputLayernormWeight);
        put(out, prefix + "post_attention_layernorm.weight", postAttentionLayernormWeight);
        put(out, prefix + "post_attention_convolution.conv1d.weight", postAttentionConvWeight);
        put(out, prefix + "post_mlp_convolution.conv1d.weight", postMlpConvWeight);
        put(out, prefix + "mlp.gate.weight", gateWeight);
        put(out, prefix + "mlp.gate.e_score_correction_bias", gateBias);
        put(out, prefix + "mlp.experts.gate_up_proj", gateUpProj);
        put(out, prefix + "mlp.experts.down_proj", downProj);
        put(out, prefix + "q_message_gate.down_proj.weight", qGateDown);
        put(out, prefix + "q_message_gate.forget_gate_proj.weight", qGateForget);
        put(out, prefix + "q_message_gate.message_gate_proj.weight", qGateMessage);
        put(out, prefix + "k_message_gate.down_proj.weight", kGateDown);
        put(out, prefix + "k_message_gate.forget_gate_proj.weight", kGateForget);
        put(out, prefix + "k_message_gate.message_gate_proj.weight", kGateMessage);
        put(out, prefix + "v_message_gate.down_proj.weight", vGateDown);
        put(out, prefix + "v_message_gate.forget_gate_proj.weight", vGateForget);
        put(out, prefix + "v_message_gate.message_gate_proj.weight", vGateMessage);
        put(out, prefix + "mlp_message_gate.down_proj.weight", mlpGateDown);
        put(out, prefix + "mlp_message_gate.forget_gate_proj.weight", mlpGateForget);
        put(out, prefix + "mlp_message_gate.message_gate_proj.weight", mlpGateMessage);
    }

    private static void put(Map<String, Tensor> out, String name, Tensor t) {
        if (t != null && t.defined() && !t.isNull()) out.put(name, t);
    }
}
