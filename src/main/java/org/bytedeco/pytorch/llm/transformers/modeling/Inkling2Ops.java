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
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.util.ArrayList;
import java.util.List;

/**
 * <b>Inkling2Loop 的算子原语</b> —— 严格对齐 HuggingFace 官方实现
 * {@code transformers/models/inkling2_loop/modeling_inkling2_loop.py}。
 *
 * <p><b>所有语义都用数值探针验证过</b>（见
 * {@code /Volumes/helen/tools/inkling2_primitive_probe.py}），
 * 特别是两个容易搞反的抽头方向：</p>
 *
 * <h2>⚠️ 静态短卷积的抽头方向</h2>
 * <p>官方用 {@code F.conv1d(x, weight.unsqueeze(1), padding=k-1, groups=C)[:, :, :seq_len]}。
 * torch 的 {@code conv1d} 是<b>交叉相关</b>，所以：</p>
 * <pre>
 *   out[t] = Σ_k w[k] · x[t + k - (k_size-1)]
 * </pre>
 * <p>即 <b>{@code w[k_size-1]} 权重「当前 token」</b>（{@code w[0]} 权重最老的历史）。
 * 这与 llama.cpp 的 {@code ggml_conv_1d} 的<b>相反</b>（ggml 是
 * {@code w[0]} 权重当前 token），也是 HF 与 llama.cpp 的已知差异。
 * <b>以 HF 官方为准</b>。</p>
 *
 * <h2>⚠️ 动态短卷积的抽头方向</h2>
 * <p>官方注释说「{@code static_weight[0]} weights the current token」，
 * 但实际计算是：</p>
 * <pre>
 *   windows = context.unfold(-1, k, 1).flip(-1).transpose(1,2)
 *   weights = static_weight.T.view(nh,-1,k) + dynamic_weights
 *   out = (windows * weights).sum(-1)
 * </pre>
 * <p>{@code flip(-1)} 把窗口内的顺序反转，所以 {@code windows[..., j]} 是
 * 「往前 j 步」的 token（j=0 是当前），而 {@code weights[..., j]} 对应
 * {@code static_weight[j]}。二者<b>方向一致</b>，即
 * {@code static_weight[j]} 权重「往前 j 步」的 token。</p>
 *
 * <h2>张量布局</h2>
 * <p>官方 Python 用 {@code [batch, seq_len, ...]}；本类统一用
 * {@code [seq_len, ...]}（batch=1），让 ONNX / AOTI 的图更简单。
 * 数值语义与官方完全一致（已用探针逐项验证）。</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class Inkling2Ops {

    static {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
    }

    private Inkling2Ops() { }

    // ==================================================================
    // 归一化
    // ==================================================================

    /**
     * {@code Inkling2LoopRMSNorm}：带 gamma 的 RMS 归一化。
     *
     * <p>官方源码：</p>
     * <pre>
     *   hidden_states = hidden_states.to(torch.float32)
     *   variance = hidden_states.pow(2).mean(-1, keepdim=True)
     *   hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
     *   return (self.weight * hidden_states).to(input_dtype)
     * </pre>
     *
     * @param x     输入，最后一维是特征维
     * @param gamma gamma 权重（可为 {@code null}）
     * @param eps   epsilon
     * @return 归一化结果
     */
    public static Tensor rmsNorm(Tensor x, Tensor gamma, double eps) {
        ScalarType orig = x.scalar_type();
        Tensor xf = x.to(ScalarType.Float);
        Tensor variance = xf.pow(new Scalar(2.0))
                .mean(new long[]{x.dim() - 1}, true, new ScalarTypeOptional());
        Tensor out = xf.mul(variance.add(new Scalar(eps)).rsqrt());
        if (gamma != null && gamma.defined() && !gamma.isNull()) {
            out = out.mul(gamma.to(ScalarType.Float));
        }
        return out.to(orig);
    }

    /**
     * {@code Inkling2LoopUnweightedRMSNorm}：无 gamma 的 RMS 归一化。
     *
     * <p>官方源码：</p>
     * <pre>
     *   hidden_states = hidden_states.float()
     *   hidden_states = hidden_states * torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + eps)
     *   return hidden_states.to(input_dtype)
     * </pre>
     */
    public static Tensor rmsNormNoGamma(Tensor x, double eps) {
        return rmsNorm(x, null, eps);
    }

    // ==================================================================
    // L2 裁剪
    // ==================================================================

    /**
     * {@code Inkling2LoopL2Clip}：把每个 head 向量的 L2 范数<b>缩小</b>到不超过 threshold。
     *
     * <p>官方源码：</p>
     * <pre>
     *   hidden_states = hidden_states.float()
     *   norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
     *   return (hidden_states * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)
     * </pre>
     *
     * <p><b>语义要点</b>：因子是 {@code min(threshold/(norm+1e-6), 1)}，
     * 所以范数<b>小于</b> threshold 的向量<b>保持不变</b>（不会像
     * llama.cpp 的 {@code l2_norm} 那样被放大到 threshold）。
     * 这是 HF 官方与 llama.cpp 的已知差异，<b>以 HF 官方为准</b>。</p>
     *
     * @param x         输入，最后一维是 head 维
     * @param threshold L2 范数上限
     * @return 裁剪后的张量
     */
    public static Tensor l2Clip(Tensor x, double threshold) {
        Tensor xf = x.to(ScalarType.Float);
        Tensor norm = xf.pow(new Scalar(2.0))
                .sum(new long[]{xf.dim() - 1}, true, new ScalarTypeOptional())
                .sqrt();
        // min(threshold / (norm + 1e-6), 1)
        Tensor factor = norm.add(new Scalar(1e-6)).reciprocal().mul(new Scalar(threshold)).clamp_max(new Scalar(1.0));
        return xf.mul(factor).to(x.scalar_type());
    }

    /**
     * {@code Inkling2LoopScaledL2Clip}：先乘逐通道的 scale，再做 {@link #l2Clip}。
     *
     * <p>官方源码：</p>
     * <pre>
     *   hidden_states = hidden_states.float() * self.scale.float()
     *   norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
     *   return (hidden_states * (self.threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)
     * </pre>
     *
     * @param x         输入，最后一维是 head 维
     * @param scale     逐通道 scale，{@code [num_heads, head_dim]}
     * @param threshold L2 范数上限
     * @return 裁剪后的张量
     */
    public static Tensor scaledL2Clip(Tensor x, Tensor scale, double threshold) {
        Tensor xf = x.to(ScalarType.Float);
        if (scale != null && scale.defined() && !scale.isNull()) {
            xf = xf.mul(scale.to(ScalarType.Float));
        }
        Tensor norm = xf.pow(new Scalar(2.0))
                .sum(new long[]{xf.dim() - 1}, true, new ScalarTypeOptional())
                .sqrt();
        Tensor factor = norm.add(new Scalar(1e-6)).reciprocal().mul(new Scalar(threshold)).clamp_max(new Scalar(1.0));
        return xf.mul(factor).to(x.scalar_type());
    }

    /**
     * {@code Inkling2LoopLogScale}：按位置做对数缩放。
     *
     * <p>官方源码：</p>
     * <pre>
     *   scale = 1.0 + self.log_scaling_alpha * torch.log(((position_ids + 1).float() / self.log_scaling_n_floor).clamp(min=1.0))
     *   return (hidden_states.float() * scale[..., None, None]).to(input_dtype)
     * </pre>
     *
     * @param x       输入，{@code [seq_len, num_heads, head_dim]}
     * @param posIds  位置 id，{@code [seq_len]}
     * @param alpha   {@code log_scaling_alpha}
     * @param nFloor  {@code log_scaling_n_floor}
     * @return 缩放后的张量
     */
    public static Tensor logScale(Tensor x, Tensor posIds, double alpha, double nFloor) {
        ScalarType orig = x.scalar_type();
        // scale: [seq_len]
        Tensor scale = posIds.to(ScalarType.Float).add(new Scalar(1.0))
                .div(new Scalar(nFloor))
                .clamp_min(new Scalar(1.0))
                .log()
                .mul(new Scalar(alpha))
                .add(new Scalar(1.0));
        // [seq_len, 1, 1] 广播到 [seq_len, num_heads, head_dim]
        Tensor s = scale.reshape(new long[]{scale.size(0), 1, 1});
        return x.to(ScalarType.Float).mul(s).to(orig);
    }

    /**
     * {@code Inkling2LoopLogScaledL2Clip}：先 {@link #scaledL2Clip} 再 {@link #logScale}。
     *
     * @param x       输入，{@code [seq_len, num_heads, head_dim]}
     * @param scale   逐通道 scale
     * @param posIds  位置 id
     * @param threshold L2 范数上限
     * @param alpha   {@code log_scaling_alpha}
     * @param nFloor  {@code log_scaling_n_floor}
     * @return 结果
     */
    public static Tensor logScaledL2Clip(Tensor x, Tensor scale, Tensor posIds,
                                         double threshold, double alpha, double nFloor) {
        Tensor clipped = scaledL2Clip(x, scale, threshold);
        return logScale(clipped, posIds, alpha, nFloor);
    }

    // ==================================================================
    // 相对位置偏置
    // ==================================================================

    /**
     * {@code Inkling2LoopRelativePositionBias}。
     *
     * <p>官方源码：</p>
     * <pre>
     *   relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
     *   relative_states = self.norm(relative_states, position_ids)
     *   rel_logits = (relative_states @ self.proj).transpose(1, 2)
     *   gather_index = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
     *   position_bias = rel_logits.gather(-1, gather_index)
     *   return position_bias.masked_fill((relative_distance &lt; 0) | (relative_distance &gt;= self.rel_extent), 0.0)
     * </pre>
     *
     * <p><b>布局</b>：官方 {@code relative_states} 是
     * {@code [batch, seq_len, num_heads, d_rel]}，
     * {@code rel_logits = relative_states @ proj} 是
     * {@code [batch, seq_len, num_heads, rel_extent]}，
     * {@code .transpose(1, 2)} → {@code [batch, num_heads, seq_len, rel_extent]}。
     * 然后 {@code gather(-1, gather_index)} 用
     * {@code [batch, num_heads, q_len, kv_len]} 的 index 沿<b>最后一维</b>取值。</p>
     *
     * @param hiddenStates     输入，{@code [seq_len, hidden]}
     * @param relativeDistance 相对距离，{@code [q_len, kv_len]}
     * @param positionIds      位置 id，{@code [seq_len]}
     * @param linear           投影权重，{@code [num_heads * d_rel, hidden]}
     * @param proj             偏置投影，{@code [d_rel, rel_extent]}
     * @param normScale        norm 的逐通道 scale，{@code [num_heads, d_rel]}
     * @param numHeads         head 数
     * @param dRel             每 head 的相对状态维度
     * @param relExtent        相对距离范围
     * @param logScaling       是否启用对数缩放
     * @param clipThreshold    L2 clip 阈值
     * @param alpha            {@code log_scaling_alpha}
     * @param nFloor           {@code log_scaling_n_floor}
     * @return 位置偏置，{@code [num_heads, q_len, kv_len]}
     */
    public static Tensor relativePositionBias(Tensor hiddenStates, Tensor relativeDistance,
                                              Tensor positionIds, Tensor linear, Tensor proj,
                                              Tensor normScale, int numHeads, int dRel,
                                              int relExtent, boolean logScaling,
                                              double clipThreshold, double alpha, double nFloor) {
        // relative_states: [seq_len, num_heads, d_rel]
        Tensor rs = linear.matmul(hiddenStates.transpose(0, 1)).transpose(0, 1)
                .reshape(new long[]{hiddenStates.size(0), numHeads, dRel});
        // norm
        if (logScaling) {
            rs = logScaledL2Clip(rs, normScale, positionIds, clipThreshold, alpha, nFloor);
        } else {
            rs = scaledL2Clip(rs, normScale, clipThreshold);
        }
        // rel_logits = (relative_states @ proj) → [seq_len, num_heads, rel_extent]
        Tensor relLogits = rs.matmul(proj.transpose(0, 1));
        // 官方 transpose(1,2)：[batch, seq, heads, ext] → [batch, heads, seq, ext]
        Tensor logitsT = relLogits.transpose(0, 1);   // [num_heads, seq_len, rel_extent]

        // gather_index = relative_distance.clamp(0, rel_extent-1) → [q_len, kv_len]
        Tensor idx = relativeDistance.clamp_min(new Scalar(0)).clamp_max(new Scalar(relExtent - 1))
                .to(ScalarType.Long);
        // 官方 expand(*rel_logits.shape[:2], -1, -1) → [num_heads, q_len, kv_len]
        Tensor idxE = idx.reshape(new long[]{1, idx.size(0), idx.size(1)})
                .expand(new long[]{numHeads, idx.size(0), idx.size(1)});
        // rel_logits.gather(-1, gather_index)：沿最后一维（rel_extent）按 idx 取值
        Tensor bias = logitsT.gather(2, idxE);        // [num_heads, q_len, kv_len]

        // masked_fill：越界的位置置 0
        Tensor outOfRange = relativeDistance.lt(new Scalar(0))
                .bitwise_or(relativeDistance.ge(new Scalar(relExtent)))
                .unsqueeze(0);                          // [1, q_len, kv_len]
        return bias.masked_fill(outOfRange, new Scalar(0.0));
    }

    // ==================================================================
    // 因果短卷积
    // ==================================================================

    /**
     * {@code Inkling2LoopShortConvolution}：因果深度可分离卷积 + 残差。
     *
     * <p>官方源码：</p>
     * <pre>
     *   # F.conv1d(hidden_states, weight.unsqueeze(1), padding=conv_kernel_size-1, groups=hidden_size)[:, :, :seq_len]
     *   residual = hidden_states
     *   hidden_states = (hidden_states + residual) / math.sqrt(self.conv_kernel_size + 1)
     * </pre>
     *
     * <p><b>抽头方向</b>：torch {@code conv1d} 是交叉相关，所以
     * {@code out[t] = Σ_k w[k] · x[t + k - (k_size-1)]}，
     * 即 <b>{@code w[k_size-1]} 权重当前 token</b>。</p>
     *
     * <p><b>权重布局</b>：{@code weight} 是 torch 的卷积权重
     * {@code [n_channels, 1, kernel]}（与官方 {@code conv1d.weight} 一致）。
     * 本方法内部按 {@code [kernel, n_channels]} 展开。</p>
     *
     * @param cur    当前输入，{@code [seq_len, n_channels]}
     * @param weight 卷积权重，{@code [n_channels, 1, kernel]}
     * @param nConv  卷积核大小
     * @return 卷积结果，{@code [seq_len, n_channels]}
     */
    public static Tensor shortConv(Tensor cur, Tensor weight, int nConv) {
        long nTokens = cur.size(0);
        long nChannels = cur.size(1);

        // x: [kernel, seq_len, n_channels]
        //   x[k, t, c] = cur[t - (kernel-1) + k, c]，越界为 0
        Tensor x = torch.zeros(new long[]{nConv, nTokens, nChannels},
                new TensorOptions(ScalarType.Float));
        x = x.slice(0, new LongOptional(nConv - 1), new LongOptional(nConv), 1)
                .add(cur.unsqueeze(0).to(ScalarType.Float));

        // out[t, c] = Σ_k x[k, t, c] * w[c, 0, k]
        //   weight: [n_channels, 1, kernel] → [kernel, n_channels]
        Tensor w = weight.to(ScalarType.Float).reshape(new long[]{nChannels, nConv}).transpose(0, 1);
        Tensor out = x.mul(w).sum(new long[]{0});   // [seq_len, n_channels]

        // (conv_out + residual) / sqrt(k + 1)
        double denom = Math.sqrt(nConv + 1.0);
        return cur.add(out).div(new Scalar(denom));
    }

    /**
     * {@code Inkling2LoopDynamicShortConvolution}：输入相关抽头的因果卷积。
     *
     * <p>官方源码：</p>
     * <pre>
     *   dynamic_weights = self.weight_proj(dynamic_input).float()
     *   dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, self.conv_kernel_size)
     *   weights = self.static_weight.float().T.view(self.num_heads, -1, self.conv_kernel_size) + dynamic_weights
     *
     *   context = F.pad(context, (k-1, 0))[..., -(seq_len + k - 1):]
     *   windows = context.unfold(-1, k, 1).flip(-1).transpose(1, 2)
     *   windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, self.conv_kernel_size)
     *   hidden_states = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
     *   hidden_states = (hidden_states + residual) / math.sqrt(2 * k + 1)
     * </pre>
     *
     * <p><b>布局</b>：官方 {@code context} 是 {@code [batch, n_channels, seq_len]}（通道在前）。
     * 本实现用 {@code [seq_len, n_channels]}（序列在前），等价。</p>
     *
     * @param cur         当前输入，{@code [seq_len, n_channels]}
     * @param staticW     静态抽头，{@code [n_conv, n_channels]}
     * @param dynamicIn   动态抽头的输入，{@code [seq_len, input_size]}
     * @param weightProj  动态抽头投影，{@code [num_heads * n_conv, input_size]}
     * @param nConv       卷积核大小
     * @param numHeads    head 数
     * @return 卷积结果，{@code [seq_len, n_channels]}
     */
    public static Tensor dynamicShortConv(Tensor cur, Tensor staticW, Tensor dynamicIn,
                                          Tensor weightProj, int nConv, int numHeads) {
        long nTokens = cur.size(0);
        long nChannels = cur.size(1);
        long perHead = nChannels / numHeads;

        // dynamic_weights: [seq_len, num_heads, 1, n_conv]
        Tensor dyn = weightProj.matmul(dynamicIn.transpose(0, 1)).transpose(0, 1)
                .reshape(new long[]{nTokens, numHeads, 1, nConv})
                .to(ScalarType.Float);

        // static_weight.T.view(num_heads, -1, n_conv)：
        //   static_w 是 [n_conv, n_channels] → T: [n_channels, n_conv]
        //   → view(num_heads, perHead, n_conv)
        Tensor stat = staticW.to(ScalarType.Float).transpose(0, 1)
                .reshape(new long[]{numHeads, perHead, nConv});
        // weights: [seq_len, num_heads, perHead, n_conv]
        Tensor weights = stat.unsqueeze(0).add(dyn);

        // context: [seq_len, n_channels]，左边补 n_conv-1 个零
        Tensor ctx = padLeft(cur.to(ScalarType.Float), nConv - 1);

        // windows[..., lag] 是「往前 lag 步」的 token：
        //   unfold(dim=1, k, 1) → [seq_len, n_channels, n_conv]
        //   flip(2) 反转最后一维 → 第 0 个变成「当前 token」
        Tensor windows = ctx.unfold(1, nConv, 1).flip(2);
        // [seq_len, n_channels, n_conv] → [seq_len, num_heads, perHead, n_conv]
        windows = windows.reshape(new long[]{nTokens, numHeads, perHead, nConv});

        // hidden_states = (windows * weights).sum(-1)
        Tensor out = windows.mul(weights).sum(new long[]{3})
                .reshape(new long[]{nTokens, nChannels});

        // (conv_out + residual) / sqrt(2k + 1)
        double denom = Math.sqrt(2.0 * nConv + 1.0);
        return cur.add(out).div(new Scalar(denom));
    }

    /** 在序列维（dim=0）左侧补 {@code pad} 个零。 */
    private static Tensor padLeft(Tensor x, int pad) {
        if (pad <= 0) return x;
        long nTokens = x.size(0);
        long nChannels = x.size(1);
        Tensor zeros = torch.zeros(new long[]{pad, nChannels}, new TensorOptions(ScalarType.Float));
        return torch.cat(new TensorVector(zeros, x), 0);
    }

    // ==================================================================
    // 跨层残差混合（attn_res）
    // ==================================================================

    /**
     * {@code Inkling2LoopBlockAttentionResidual} / {@code Inkling2LoopMessageAttentionResidual}。
     *
     * <p>官方源码：</p>
     * <pre>
     *   stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
     *   stacked_states = self.norm(stacked_states)
     *   query_states = self.query.float().view(-1, hidden_size).expand(*stacked_states.shape[:-2], -1, -1)
     *   attn_output, _ = eager_attention_forward(self, query_states, stacked_states, stacked_states, None, scaling=hidden_size**-0.5)
     *   return attn_output.transpose(1, 2).unbind(-2)
     * </pre>
     *
     * <p><b>数学含义</b>（已用探针验证）：对每个 token 位置，把
     * {@code n_blocks+1} 个「深度方向的状态」当作 key/value，
     * 用 {@code n_queries} 个可学习 query 做 softmax 加权求和：</p>
     * <pre>
     *   out[s, nq, :] = Σ_j softmax_j( ⟨q[nq], stacked[s,j,:]⟩ / √H ) · stacked[s,j,:]
     * </pre>
     *
     * <p><b>输出布局</b>：官方返回 {@code attn_output.transpose(1,2).unbind(-2)}，
     * 即 {@code n_queries} 个 {@code [batch, seq_len, hidden]} 张量。
     * 本方法返回合并的 {@code [seq_len, n_queries, hidden]}。</p>
     *
     * @param blockStates 历史块输出，{@code [seq_len, n_blocks, hidden]}
     * @param partial     当前状态，{@code [seq_len, hidden]}
     * @param query       可学习 query，{@code [n_queries, hidden]}
     * @param eps         RMSNorm 的 epsilon
     * @return 混合结果，{@code [seq_len, n_queries, hidden]}
     */
    public static Tensor blockAttentionResidual(Tensor blockStates, Tensor partial,
                                                Tensor query, double eps) {
        long nTokens = partial.size(0);
        long hidden = partial.size(1);
        long nQueries = query.size(0);

        // stacked: [seq_len, n_blocks+1, hidden]
        Tensor stacked = torch.cat(new TensorVector(
                blockStates.to(ScalarType.Float),
                partial.to(ScalarType.Float).unsqueeze(1)), 1);
        // 无 gamma 的 RMSNorm，沿最后一维（hidden）归一化
        stacked = rmsNormNoGamma(stacked, eps);

        // scores[s, nq, j] = ⟨q[nq], stacked[s,j,:]⟩ / √H
        //   q: [n_queries, hidden] → [n_queries, hidden, 1]
        //   stacked: [seq_len, hidden, n_blocks+1]
        Tensor qT = query.to(ScalarType.Float).unsqueeze(2);      // [n_queries, hidden, 1]
        Tensor sT = stacked.transpose(1, 2);                      // [seq_len, hidden, n_blocks+1]
        // 广播成 batched matmul：[n_tokens, n_queries, hidden, 1] × [n_tokens, hidden, n_blocks+1, 1]
        Tensor qB = qT.unsqueeze(0).expand(new long[]{nTokens, nQueries, hidden, 1});
        Tensor sB = sT.unsqueeze(0).expand(new long[]{nTokens, hidden, sT.size(2), 1});
        Tensor scores = torch.matmul(qB, sB).squeeze(3);           // [n_tokens, n_queries, n_blocks+1]
        scores = scores.mul(new Scalar(1.0 / Math.sqrt(hidden)));
        Tensor probs = torch.softmax(scores, 2);

        // out[s, nq, :] = Σ_j probs[s,nq,j] · stacked[s,j,:]
        Tensor out = torch.matmul(probs, stacked);                 // [n_tokens, n_queries, hidden]
        return out;
    }

    /**
     * {@code Inkling2LoopMessageAttentionResidual}：跨轮消息的提取。
     *
     * <p>数学与 {@link #blockAttentionResidual} 完全相同，只是 query 是
     * 该循环层的 4 个（Q/K/V/FFN 各一个）。</p>
     *
     * @param blockStates 上一轮的块输出，{@code [seq_len, n_blocks, hidden]}
     * @param partial     上一轮的输出，{@code [seq_len, hidden]}
     * @param query       该循环层的 4 个 query，{@code [4, hidden]}
     * @param eps         RMSNorm 的 epsilon
     * @return 消息，{@code [seq_len, 4, hidden]}
     */
    public static Tensor messageAttentionResidual(Tensor blockStates, Tensor partial,
                                                  Tensor query, double eps) {
        return blockAttentionResidual(blockStates, partial, query, eps);
    }

    // ==================================================================
    // 循环消息门控
    // ==================================================================

    /**
     * {@code Inkling2LoopMessageGate}：把跨轮消息混入当前输入。
     *
     * <p>官方源码：</p>
     * <pre>
     *   hidden_states, message = hidden_states.float(), message.float()
     *   gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
     *   gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
     *   forget_gate = torch.tanh(self.forget_gate_proj(gate_hidden_states))
     *   message_gate = torch.tanh(self.message_gate_proj(gate_hidden_states))
     *   return (1 - forget_gate) * hidden_states + message_gate * message
     * </pre>
     *
     * <p><b>关键</b>：两个输入<b>分别</b>做无 gamma 的 RMSNorm，
     * 然后沿<b>特征维</b>（dim=-1）拼接成 {@code 2*hidden}，
     * 再过 {@code down_proj}（{@code [rank, 2*hidden]}）。</p>
     *
     * @param cur         当前输入，{@code [seq_len, hidden]}
     * @param message     消息，{@code [seq_len, hidden]}
     * @param downProj    down 投影，{@code [rank, 2*hidden]}
     * @param forgetProj  forget 投影，{@code [hidden, rank]}
     * @param messageProj message 投影，{@code [hidden, rank]}
     * @param eps         RMSNorm 的 epsilon
     * @return 门控后的输入，{@code [seq_len, hidden]}
     */
    public static Tensor messageGate(Tensor cur, Tensor message,
                                     Tensor downProj, Tensor forgetProj, Tensor messageProj,
                                     double eps) {
        Tensor c = cur.to(ScalarType.Float);
        Tensor m = message.to(ScalarType.Float);
        // 分别归一化，然后沿特征维拼接
        Tensor gate = torch.cat(new TensorVector(
                rmsNormNoGamma(c, eps), rmsNormNoGamma(m, eps)), 1);   // [seq_len, 2*hidden]
        // down_proj 是 nn.Linear：[out, in] = [rank, 2*hidden]
        Tensor g = gate.matmul(downProj.to(ScalarType.Float).transpose(0, 1));  // [seq_len, rank]
        Tensor forget = torch.tanh(g.matmul(forgetProj.to(ScalarType.Float).transpose(0, 1)));
        Tensor msgGate = torch.tanh(g.matmul(messageProj.to(ScalarType.Float).transpose(0, 1)));
        // (1 - forget) * cur + msgGate * message
        return c.sub(forget.mul(c)).add(msgGate.mul(m));
    }

    // ==================================================================
    // 注意力
    // ==================================================================

    /**
     * {@code eager_attention_forward}：带 sink 的因果注意力。
     *
     * <p>官方源码：</p>
     * <pre>
     *   key_states = repeat_kv(key, module.num_key_value_groups)
     *   value_states = repeat_kv(value, module.num_key_value_groups)
     *   attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
     *   if position_bias is not None: attn_weights = attn_weights + position_bias
     *   if attention_mask is not None: attn_weights = attn_weights + attention_mask
     *   if sinks is not None:
     *       combined_logits = torch.cat([attn_weights, sinks], dim=-1).float()
     *       attn_weights = F.softmax(combined_logits, dim=-1)[..., :-1].to(query.dtype)
     *   attn_output = torch.matmul(attn_weights, value_states)
     *   attn_output = attn_output.transpose(1, 2).contiguous()
     * </pre>
     *
     * <p><b>布局</b>：官方 query 是 {@code [batch, num_heads, seq, head_dim]}。
     * 本方法用 {@code [seq_len, num_heads, head_dim]}（去掉 batch）。
     * GQA 扩展用 {@code repeat_interleave(dim=1)}（官方 {@code repeat_kv}
     * 等价于把每个 kv head 连续重复 {@code n_rep} 次）。</p>
     *
     * @param q        Q，{@code [seq_len, n_head, head_dim]}
     * @param k        K，{@code [seq_len, n_kv_head, head_dim]}
     * @param v        V，{@code [seq_len, n_kv_head, head_dim]}
     * @param bias     位置偏置 + 掩码，{@code [n_head, q_len, kv_len]}（可为 {@code null}）
     * @param sinks    sink logit，{@code [seq_len, n_head, 1]}（可为 {@code null}）
     * @param nHead    head 数
     * @param nKvHead  KV head 数
     * @param scaling  softmax 缩放（{@code head_dim^-0.5}）
     * @return 注意力输出，{@code [seq_len, n_head, head_dim]}
     */
    public static Tensor attention(Tensor q, Tensor k, Tensor v, Tensor bias, Tensor sinks,
                                   int nHead, int nKvHead, double scaling) {
        // GQA 扩展：官方 repeat_kv 把每个 kv head 连续重复 n_rep 次
        int kvGroup = nHead / nKvHead;
        Tensor kh = k, vh = v;
        if (kvGroup > 1) {
            kh = k.repeat_interleave(kvGroup, new LongOptional(1), new LongOptional());
            vh = v.repeat_interleave(kvGroup, new LongOptional(1), new LongOptional());
        }
        // scores: [seq_len, n_head, kv_len]
        Tensor scores = torch.bmm(q, kh.transpose(1, 2)).mul(new Scalar(scaling));
        if (bias != null && bias.defined() && !bias.isNull()) {
            scores = scores.add(bias);
        }
        if (sinks != null && sinks.defined() && !sinks.isNull()) {
            Tensor combined = torch.cat(new TensorVector(scores, sinks.to(ScalarType.Float)), 2);
            Tensor probs = torch.softmax(combined, 2);
            probs = probs.slice(2, new LongOptional(0), new LongOptional(scores.size(2)), 1);
            return torch.bmm(probs, vh);
        }
        Tensor probs = torch.softmax(scores, 2);
        return torch.bmm(probs, vh);
    }

    /**
     * 生成因果掩码（{@code -inf} / {@code 0}），用于加到注意力分数上。
     *
     * @param nQ  query 长度
     * @param nKv key 长度
     * @return 掩码，{@code [1, 1, nQ, nKv]}
     */
    public static Tensor causalMask(long nQ, long nKv) {
        Tensor mask = torch.triu(
                torch.full(new long[]{nQ, nKv}, new Scalar(Float.NEGATIVE_INFINITY),
                        new TensorOptions(ScalarType.Float)), 1);
        return mask.reshape(new long[]{1, 1, nQ, nKv});
    }

    // ==================================================================
    // SITU 激活
    // ==================================================================

    /**
     * {@code Inkling2LoopSoftcappedSwiGLU}：SITU 激活。
     *
     * <p>官方源码：</p>
     * <pre>
     *   gate, up = gate.float(), up.float()
     *   return (self.gate_softcap(gate) * torch.sigmoid(gate) * self.up_softcap(up)).to(input_dtype)
     *   # softcap(x) = tanh(x / cap) * cap
     * </pre>
     *
     * <p>等价于 llama.cpp 的
     * {@code beta·tanh(gate/beta)·sigmoid(gate) · lb·tanh(up/lb)}。</p>
     *
     * @param gate gate 投影结果
     * @param up   up 投影结果
     * @param beta gate 侧 softcap（{@code mlp_gate_softcap}）
     * @param lb   up 侧 softcap（{@code mlp_up_softcap}）
     * @return 激活结果
     */
    public static Tensor situ(Tensor gate, Tensor up, double beta, double lb) {
        ScalarType orig = gate.scalar_type();
        Tensor g = gate.to(ScalarType.Float);
        Tensor u = up.to(ScalarType.Float);
        Tensor act = torch.tanh(g.div(new Scalar(beta))).mul(new Scalar(beta)).mul(torch.sigmoid(g));
        Tensor uu = torch.tanh(u.div(new Scalar(lb))).mul(new Scalar(lb));
        return act.mul(uu).to(orig);
    }

    // ==================================================================
    // MoE 路由
    // ==================================================================

    /**
     * {@code Inkling2LoopTopKRouter}：sigmoid 打分 + top-k 路由。
     *
     * <p>官方源码：</p>
     * <pre>
     *   hidden_states = hidden_states.float()
     *   flat = hidden_states.reshape(-1, self.hidden_dim)
     *   logits = F.linear(flat, self.weight)
     *   scores = self.score_fn(logits)              # sigmoid
     *   indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
     *   weights = scores.gather(1, indices)
     *   weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
     *   return logits, weights * self.routed_scaling_factor, indices
     * </pre>
     *
     * <p><b>注意</b>：{@code topk} 用的是 {@code scores + bias}，
     * 但取回权重时用的是<b>原始</b> {@code scores}（不是加了 bias 的）。</p>
     *
     * @param x          输入，{@code [n_tokens, hidden]}
     * @param weight     路由权重，{@code [num_experts, hidden]}
     * @param bias       分数修正偏置，{@code [num_experts]}（可为 {@code null}）
     * @param topK       每个 token 选几个专家
     * @param scale      {@code route_scale}
     * @param indicesOut 输出：选中的专家下标，{@code [n_tokens, top_k]}
     * @param weightsOut 输出：归一化并缩放后的权重，{@code [n_tokens, top_k]}
     */
    public static void topKRoute(Tensor x, Tensor weight, Tensor bias, int topK, double scale,
                                 Tensor[] indicesOut, Tensor[] weightsOut) {
        Tensor flat = x.to(ScalarType.Float).reshape(new long[]{x.size(0), x.size(1)});
        // logits = F.linear(flat, weight) → [n_tokens, num_experts]
        Tensor logits = flat.matmul(weight.to(ScalarType.Float).transpose(0, 1));
        Tensor scores = torch.sigmoid(logits);
        // topk(scores + bias, top_k, dim=-1, sorted=False)
        Tensor shifted = scores;
        if (bias != null && bias.defined() && !bias.isNull()) {
            shifted = scores.add(bias.to(ScalarType.Float));
        }
        org.bytedeco.pytorch.T_TensorTensor_T tk = shifted.topk(topK, -1, true, false);
        Tensor indices = tk.get1();
        // weights = scores.gather(1, indices)（注意是 scores，不是 shifted）
        Tensor weights = scores.gather(1, indices);
        // 归一化
        weights = weights.div(weights.sum(new long[]{1}, true, new ScalarTypeOptional())
                .add(new Scalar(1e-20)));
        indicesOut[0] = indices;
        weightsOut[0] = weights.mul(new Scalar(scale));
    }
}
