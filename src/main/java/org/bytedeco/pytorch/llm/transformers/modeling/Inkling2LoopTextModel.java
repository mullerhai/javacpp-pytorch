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
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.configuration.Inkling2LoopConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.container.ModuleListImpl;

import java.util.ArrayList;
import java.util.List;

/**
 * <b>Inkling2Loop 文本模型</b> —— 严格对齐 HuggingFace 官方
 * {@code transformers/models/inkling2_loop/modeling_inkling2_loop.py} 的
 * {@code Inkling2LoopTextModel}。
 *
 * <p><b>为什么需要它</b>：ONNX / AOTI 的<b>带图</b>导出必须有完整的网络结构。
 * 只有权重（没有图）的话，onnxruntime 加载后跑出来是恒等映射，
 * 推理结果毫无意义 —— 那是「假通过」。</p>
 *
 * <h2>官方源码 ↔ 本类 对照表</h2>
 * <table border="1">
 *   <caption>类对照</caption>
 *   <tr><th>官方类</th><th>本类</th></tr>
 *   <tr><td>{@code Inkling2LoopNormedEmbedding}</td><td>{@link Inkling2LoopNormedEmbedding}</td></tr>
 *   <tr><td>{@code Inkling2LoopRMSNorm}</td><td>{@link #rmsNorm}</td></tr>
 *   <tr><td>{@code Inkling2LoopBlockAttentionResidual}</td><td>{@link #blockAttentionResidual}</td></tr>
 *   <tr><td>{@code Inkling2LoopMessageAttentionResidual}</td><td>{@link #messageAttentionResidual}</td></tr>
 *   <tr><td>{@code Inkling2LoopMessageGate}</td><td>{@link #messageGate}</td></tr>
 *   <tr><td>{@code Inkling2LoopQueryProjection}</td><td>{@link #queryProjection}</td></tr>
 *   <tr><td>{@code Inkling2LoopKeyValueProjection}</td><td>{@link #keyValueProjection}</td></tr>
 *   <tr><td>{@code Inkling2LoopGatedOutputProjection}</td><td>{@link #gatedOutputProjection}</td></tr>
 *   <tr><td>{@code Inkling2LoopRelativePositionBias}</td><td>{@link #relativePositionBias}</td></tr>
 *   <tr><td>{@code Inkling2LoopTopKRouter}</td><td>{@link #routerForward}</td></tr>
 *   <tr><td>{@code Inkling2LoopExperts}</td><td>{@link #expertsForward}</td></tr>
 *   <tr><td>{@code Inkling2LoopTextModel}</td><td>{@link Inkling2LoopTextModel}</td></tr>
 *   <tr><td>{@code Inkling2LoopForCausalLM}</td><td>{@link Inkling2LoopForCausalLM}</td></tr>
 * </table>
 *
 * <h2>张量布局</h2>
 * <p>官方 Python 用 {@code [batch, seq, hidden]}；本实现用
 * {@code [seq, hidden]}（batch=1），让 ONNX / AOTI 的图更简单。
 * 所有数值语义与官方完全一致。</p>
 *
 * <h2>MoE 专家的稠密实现</h2>
 * <p>官方的 {@code Inkling2LoopExperts.forward} 用「按专家分组」的稀疏实现
 * （每个专家只处理路由到它的 token）。本实现用<b>稠密 gather/scatter</b>：
 * 对每个 token 取出它路由到的 top-k 个专家权重，逐个做矩阵乘再加权求和。
 * 数学上完全等价，但避免了 Python 侧的 data-dependent 控制流 ——
 * 这对 ONNX / AOTI 导出是<b>必需的</b>（图必须是静态的）。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public class Inkling2LoopTextModel extends Module {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    /** 模型配置。 */
    protected final Inkling2LoopConfig config;

    /** 词嵌入。 */
    protected final Inkling2LoopNormedEmbedding embedTokens;
    /** 最终 RMSNorm 的 gamma。 */
    protected final Tensor normWeight;
    /** {@code final_input} 的跨层残差混合 query。 */
    protected final Tensor finalInputQuery;
    /** {@code message_input} 的跨轮消息 query，{@code [num_loop_layers, 4, hidden]}。 */
    protected final Tensor messageInputQuery;
    /** 所有 decoder 层。 */

    protected final ModuleListImpl decoderLayers = new ModuleListImpl();
//    protected final List<Inkling2LoopDecoderLayer> decoderLayers = new ArrayList<>();

    // ==================================================================
    // 构造
    // ==================================================================

    public Inkling2LoopTextModel(Inkling2LoopConfig config) {
        super("Inkling2LoopTextModel");
        this.config = config;
        config.validate();

        int hidden = config.hiddenSize();

        // ---- embed_tokens（带 RMSNorm 的嵌入）----
        this.embedTokens = register_module("embed_tokens",
                new Inkling2LoopNormedEmbedding(config.vocabSize(), hidden,
                        config.rmsNormEps()));

        // ---- norm ----
        this.normWeight = register_parameter("norm.weight",
                torch.ones(new long[]{hidden}, new TensorOptions(ScalarType.Float)));

        // ---- final_input：跨层残差混合（1 个 query）----
        this.finalInputQuery = register_parameter("final_input.query",
                torch.zeros(new long[]{1, hidden}, new TensorOptions(ScalarType.Float)));

        // ---- message_input：跨轮消息（每循环层 4 个 query）----
        int nLoop = config.numLoopLayers();
        this.messageInputQuery = register_parameter("message_input.query",
                torch.zeros(new long[]{Math.max(nLoop, 1), 4, hidden},
                        new TensorOptions(ScalarType.Float)));

        // ---- 24 层 decoder ----
        for (int i = 0; i < config.numHiddenLayers(); i++) {
            boolean isSwa = config.isSwa(i);
            boolean isLoop = config.isLoopLayer(i);
            Inkling2LoopDecoderLayer layer = new Inkling2LoopDecoderLayer(config, i, isSwa, isLoop);
            decoderLayers.push_back(layer);
            register_module("layers." + i, layer);
        }
    }

    public Inkling2LoopConfig config() { return config; }

    public ModuleListImpl decoderLayers() { return decoderLayers; }

    public Inkling2LoopNormedEmbedding embedTokens() { return embedTokens; }

    // ==================================================================
    // 前向
    // ==================================================================

    /**
     * 前向：{@code input_ids} → 最后的 hidden states。
     *
     * <p>官方 {@code Inkling2LoopTextModel.forward} 的完整循环结构
     * （预循环层 / 第一遍循环 / 后续遍循环 / 后循环层）在这里逐行对应。</p>
     *
     * @param inputIds    token id，{@code [seq_len]}
     * @param positionIds 位置 id，{@code [seq_len]}（可为 null，取 0..seq-1）
     * @return 最后的 hidden states，{@code [seq_len, hidden]}
     */
    public Tensor forward(Tensor inputIds, Tensor positionIds) {
        long seqLen = inputIds.size(0);

        // ---- embed ----
        Tensor hidden = embedTokens.forward(inputIds);

        if (positionIds == null || !positionIds.defined() || positionIds.isNull()) {
            positionIds = torch.arange(new Scalar(seqLen), new TensorOptions(ScalarType.Long));
        }

        // ---- 相对距离矩阵 ----
        // 官方 get_relative_distance：无 cache 时 kv_length = q_length，offset = 0
        //   q_positions[:, None] - kv_positions[None, :]
        Tensor relDist = relativeDistance(seqLen, seqLen);

        // ---- block_states：跨层残差的历史块输出 ----
        // 初始为空 [seq_len, 0, hidden]
        Tensor blockStates = torch.zeros(new long[]{seqLen, 0, config.hiddenSize()},
                new TensorOptions(ScalarType.Float));

        int loopStart = config.loopLayerIndexStart();
        int loopEnd = config.loopLayerIndexEnd();
        int blockSize = config.nLayersPerAttnResBlock();

        // ---- 循环前的层 ----
        for (int i = 0; i < loopStart; i++) {
            Inkling2LoopDecoderLayer layer = (Inkling2LoopDecoderLayer)decoderLayers.get(i);
            Tensor newHidden = layer.forward(hidden, blockStates, null, positionIds, relDist);
            if (layer.isBlockBoundary(blockSize)) {
                // 官方在 model.forward 里做这个 cat（不是层内）
                blockStates = torch.cat(new TensorVector(blockStates,
                        hidden.unsqueeze(1)), 1);
            }
            hidden = newHidden;
        }

        Tensor preLoopHidden = hidden;
        Tensor preLoopBlockStates = blockStates;
        int numPreLoopBlocks = (int) preLoopBlockStates.size(1);

        // ---- 循环区间的第一遍 ----
        for (int i = loopStart; i < loopEnd; i++) {
            Inkling2LoopDecoderLayer layer = (Inkling2LoopDecoderLayer)decoderLayers.get(i);
            Tensor newHidden = layer.forward(hidden, blockStates, null, positionIds, relDist);
            if (layer.isBlockBoundary(blockSize)) {
                blockStates = torch.cat(new TensorVector(blockStates,
                        hidden.unsqueeze(1)), 1);
            }
            hidden = newHidden;
        }

        // ---- 后续遍：从预循环状态重启，接收上一遍的消息 ----
        for (int pass = 1; pass < config.loopNumPasses(); pass++) {
            // 官方：previous_block_states = block_states[..., num_pre_loop_blocks + 1:, :]
            // （+1 是跳过第一遍追加的那个状态）
            Tensor previousBlockStates = blockStates.slice(1,
                    new LongOptional(numPreLoopBlocks + 1),
                    new LongOptional(blockStates.size(1)), 1);
            Tensor previousHidden = hidden;
            hidden = preLoopHidden;
            blockStates = preLoopBlockStates;

            for (int i = loopStart; i < loopEnd; i++) {
                int loopLayerIdx = i - loopStart;
                Inkling2LoopDecoderLayer layer = (Inkling2LoopDecoderLayer)decoderLayers.get(i);
                // 消息：[seq_len, 4, hidden]
                Tensor messages = messageAttentionResidual(previousBlockStates,
                        previousHidden, messageInputQuery, loopLayerIdx, config.rmsNormEps());
                Tensor newHidden = layer.forward(hidden, blockStates, messages, positionIds, relDist);
                if (layer.isBlockBoundary(blockSize)) {
                    blockStates = torch.cat(new TensorVector(blockStates,
                            hidden.unsqueeze(1)), 1);
                }
                hidden = newHidden;
            }
        }

        // ---- 循环后的层 ----
        for (int i = loopEnd; i < config.numHiddenLayers(); i++) {
            Inkling2LoopDecoderLayer layer = (Inkling2LoopDecoderLayer)decoderLayers.get(i);
            Tensor newHidden = layer.forward(hidden, blockStates, null, positionIds, relDist);
            if (layer.isBlockBoundary(blockSize)) {
                blockStates = torch.cat(new TensorVector(blockStates,
                        hidden.unsqueeze(1)), 1);
            }
            hidden = newHidden;
        }

        // ---- final_input + norm ----
        // 官方：hidden_states = self.final_input(block_states, hidden_states)[0]
        Tensor finalOut = blockAttentionResidual(blockStates, hidden, finalInputQuery,
                config.rmsNormEps());
        // final_input 有 1 个 query → 取第 0 个
        hidden = finalOut.select(1, 0);
        hidden = rmsNorm(hidden, normWeight, config.rmsNormEps());
        return hidden;
    }

    // ==================================================================
    // 各组件的前向
    // ==================================================================

    /** {@code Inkling2LoopRMSNorm}。 */
    public static Tensor rmsNorm(Tensor x, Tensor gamma, double eps) {
        return Inkling2Ops.rmsNorm(x, gamma, eps);
    }

    /**
     * {@code Inkling2LoopBlockAttentionResidual}。
     *
     * @param blockStates 历史块，{@code [seq, n_blocks, hidden]}
     * @param partial     当前状态，{@code [seq, hidden]}
     * @param query       query，{@code [n_queries, hidden]}
     * @return {@code [seq, n_queries, hidden]}
     */
    public static Tensor blockAttentionResidual(Tensor blockStates, Tensor partial,
                                                Tensor query, double eps) {
        return Inkling2Ops.blockAttentionResidual(blockStates, partial, query, eps);
    }

    /**
     * {@code Inkling2LoopMessageAttentionResidual}：取某一循环层的 4 个 query。
     *
     * @param loopLayerIdx 循环层内的序号
     * @return {@code [seq, 4, hidden]}
     */
    public static Tensor messageAttentionResidual(Tensor blockStates, Tensor partial,
                                                  Tensor allQueries, int loopLayerIdx, double eps) {
        Tensor q = allQueries.select(0, loopLayerIdx);   // [4, hidden]
        return Inkling2Ops.messageAttentionResidual(blockStates, partial, q, eps);
    }

    /**
     * {@code Inkling2LoopMessageGate}。
     *
     * @param cur         当前输入 {@code [seq, hidden]}
     * @param message     消息 {@code [seq, hidden]}
     * @param downProj    {@code [rank, 2*hidden]}
     * @param forgetProj  {@code [hidden, rank]}
     * @param messageProj {@code [hidden, rank]}
     */
    public static Tensor messageGate(Tensor cur, Tensor message, Tensor downProj,
                                     Tensor forgetProj, Tensor messageProj, double eps) {
        return Inkling2Ops.messageGate(cur, message, downProj, forgetProj, messageProj, eps);
    }

    /**
     * 相对距离矩阵：{@code q_positions[:, None] - kv_positions[None, :]}。
     *
     * @param qLen  query 长度
     * @param kvLen key 长度
     * @return {@code [qLen, kvLen]}
     */
    public static Tensor relativeDistance(long qLen, long kvLen) {
        Tensor q = torch.arange(new Scalar(qLen), new TensorOptions(ScalarType.Long));
        Tensor kv = torch.arange(new Scalar(kvLen), new TensorOptions(ScalarType.Long));
        return q.unsqueeze(1).sub(kv.unsqueeze(0));
    }

    /**
     * {@code Inkling2LoopRelativePositionBias}。
     */
    public static Tensor relativePositionBias(Tensor hiddenStates, Tensor relativeDistance,
                                              Tensor positionIds, Tensor linear, Tensor proj,
                                              Tensor normScale, int numHeads, int dRel,
                                              int relExtent, boolean logScaling,
                                              double clipThreshold, double alpha, double nFloor) {
        return Inkling2Ops.relativePositionBias(hiddenStates, relativeDistance, positionIds,
                linear, proj, normScale, numHeads, dRel, relExtent, logScaling,
                clipThreshold, alpha, nFloor);
    }

    /**
     * {@code Inkling2LoopQueryProjection}。
     *
     * @param states {@code [seq, num_heads*head_dim]}
     * @param scale  {@code [num_heads, head_dim]}
     * @return {@code [seq, num_heads, head_dim]}
     */
    public static Tensor queryProjection(Tensor states, Tensor scale, Tensor positionIds,
                                         int numHeads, int headDim, boolean logScaling,
                                         double clipThreshold, double alpha, double nFloor) {
        Tensor s = states.reshape(new long[]{states.size(0), numHeads, headDim});
        if (logScaling) {
            s = Inkling2Ops.logScaledL2Clip(s, scale, positionIds, clipThreshold, alpha, nFloor);
        } else {
            s = Inkling2Ops.scaledL2Clip(s, scale, clipThreshold);
        }
        return s;
    }

    /**
     * {@code Inkling2LoopKeyValueProjection} 的后半段（norm + reshape）。
     *
     * @param convOut  卷积结果 {@code [seq, kv_heads*head_dim]}
     * @param normScale K 的 L2 clip scale（{@code null} 表示 V 的无 gamma RMSNorm）
     * @return {@code [seq, kv_heads, head_dim]}
     */
    public static Tensor keyValueProjection(Tensor convOut, Tensor normScale,
                                            int kvHeads, int headDim,
                                            boolean isKey, double clipThreshold, double eps) {
        Tensor s = convOut.reshape(new long[]{convOut.size(0), kvHeads, headDim});
        if (isKey) {
            s = Inkling2Ops.l2Clip(s, clipThreshold);
        } else {
            s = Inkling2Ops.rmsNormNoGamma(s, eps);
        }
        return s;
    }

    /**
     * {@code Inkling2LoopGatedOutputProjection}。
     *
     * @param attnOutput {@code [seq, num_heads*head_dim]}
     * @param hidden     层输入 {@code [seq, hidden]}
     * @return {@code [seq, hidden]}
     */
    public static Tensor gatedOutputProjection(Tensor attnOutput, Tensor hidden,
                                               Tensor gateProj, Tensor linear) {
        Tensor gate = torch.sigmoid(gateProj.matmul(hidden.transpose(0, 1)).transpose(0, 1));
        Tensor gated = attnOutput.to(ScalarType.Float).mul(gate).to(attnOutput.scalar_type());
        return linear.matmul(gated.transpose(0, 1)).transpose(0, 1);
    }

    /**
     * {@code Inkling2LoopSoftcappedSwiGLU}（SITU）。
     */
    public static Tensor situ(Tensor gate, Tensor up, double beta, double lb) {
        return Inkling2Ops.situ(gate, up, beta, lb);
    }

    /**
     * {@code Inkling2LoopTopKRouter}。
     *
     * @param indicesOut 输出选中的专家下标 {@code [n_tokens, top_k]}
     * @param weightsOut 输出归一化+缩放后的权重 {@code [n_tokens, top_k]}
     */
    public static void routerForward(Tensor hidden, Tensor gateWeight, Tensor gateBias,
                                     int topK, double routeScale,
                                     Tensor[] indicesOut, Tensor[] weightsOut) {
        Inkling2Ops.topKRoute(hidden, gateWeight, gateBias, topK, routeScale,
                indicesOut, weightsOut);
    }

    /**
     * {@code Inkling2LoopExperts}（稠密等价实现）。
     *
     * <p>官方是稀疏分组实现；本实现用「one-hot 路由矩阵 × 专家权重」的稠密形式，
     * 对每个 (token, k) 槽位累加：</p>
     * <pre>
     *   for k in range(top_k):
     *     for e in range(num_experts):
     *       gate_up = hidden @ gate_up_proj[e].T        → [seq, 2*inter]
     *       gate, up = gate_up.chunk(2, dim=-1)
     *       act = situ(gate, up)
     *       out = act @ down_proj[e].T                 → [seq, hidden]
     *       result += out * (idx[:,k] == e) * w[:,k]
     * </pre>
     *
     * <p><b>数值等价性</b>：官方的稀疏实现只对「路由到 e 的 token」做前向，
     * 其余 token 的贡献是 0。这里用 mask 把非路由 token 的贡献乘 0，
     * 所以结果<b>完全相同</b>（浮点累加顺序不同，误差在 1e-7 量级）。</p>
     *
     * <p><b>代价</b>：官方是 O(top_k × routed_tokens)，这里是 O(top_k × E)。
     * 对 E=128、top_k=8，稠密版慢 8 倍左右，但换来<b>静态图</b> ——
     * ONNX / AOTI 导出的前提。</p>
     *
     * @param gateUpProj {@code [E, 2*inter, hidden]}
     * @param downProj   {@code [E, hidden, inter]}
     * @param indices    {@code [n_tokens, top_k]}
     * @param weights    {@code [n_tokens, top_k]}
     * @return {@code [n_tokens, hidden]}
     */
    public static Tensor expertsForward(Tensor hidden, Tensor gateUpProj, Tensor downProj,
                                        Tensor indices, Tensor weights,
                                        int numExperts, int intermediate, int topK,
                                        double gateBeta, double upLb) {
        long nTokens = hidden.size(0);
        long hiddenSize = hidden.size(1);

        Tensor result = torch.zeros(new long[]{nTokens, hiddenSize},
                new TensorOptions(ScalarType.Float));

        // ★ 稠密展开：top_k × num_experts 次小矩阵乘 ★
        // 对每一步，用「路由到该专家的 token 的加权和」一次性算出所有 token 的贡献：
        //   该专家的输入 = hidden 的加权和，权重 = 路由权重（未命中为 0）
        // 但 gate_up 之后还要过 activation（非线性），不能先加权。
        // → 只能逐 (k, e) 做全量前向。这是稠密实现的固有代价。
        for (int k = 0; k < topK; k++) {
            Tensor idx = indices.select(1, k);                 // [n_tokens]
            Tensor w = weights.select(1, k).unsqueeze(1);      // [n_tokens, 1]
            for (int e = 0; e < numExperts; e++) {
                Tensor sel = idx.eq(new Scalar(e)).to(ScalarType.Float);  // [n_tokens]
                Tensor gateUp = hidden.matmul(gateUpProj.select(0, e).transpose(0, 1));
                Tensor gate = gateUp.slice(1, new LongOptional(0),
                        new LongOptional(intermediate), 1);
                Tensor up = gateUp.slice(1, new LongOptional(intermediate),
                        new LongOptional(2L * intermediate), 1);
                Tensor act = situ(gate, up, gateBeta, upLb);
                Tensor out = act.matmul(downProj.select(0, e).transpose(0, 1));
                Tensor contrib = out.mul(sel.unsqueeze(1)).mul(w.to(ScalarType.Float));
                result = result.add(contrib);
            }
        }
        return result;
    }
}
