/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.attention;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.ScalarType;
import static org.bytedeco.pytorch.global.torch.matmul;
import static org.bytedeco.pytorch.global.torch.softmax;

/**
 * <b>分页注意力（PagedAttention）</b> —— vLLM 的核心算子。
 *
 * <h2>为什么需要它</h2>
 * <p>连续批处理（continuous batching）下，每个请求的序列长度不同。
 * 传统实现给每个请求分配一个连续的 KV 缓冲区，会产生两个致命问题：</p>
 * <ol>
 *   <li><b>显存碎片</b>：请求不断进入/退出，缓冲区被切得七零八落，
 *       实际可用显存远低于标称值（典型的 20%~40% 浪费）。</li>
 *   <li><b>无法共享前缀</b>：两个请求有相同的前缀（多轮对话、
 *       few-shot 示例、system prompt），却必须各算一遍 KV。</li>
 * </ol>
 *
 * <p>PagedAttention 把 KV 切成固定大小的 <b>block</b>（如 16 token），
 * 每个 block 存在一个「物理页」里；请求只持有「逻辑块 → 物理页」的映射表。
 * 这样：</p>
 * <ul>
 *   <li>显存按需分配，无碎片；</li>
 *   <li>相同前缀的请求可以<b>共享物理页</b>（copy-on-write），前缀零重算。</li>
 * </ul>
 *
 * <h2>本实现的注意力计算方式</h2>
 * <p>真正的 PagedAttention 需要自定义 CUDA kernel（block 表驱动的
 * gather + 共享内存 tile）。JavaCPP/libtorch 这里没有现成 kernel，
 * 因此本实现采用<b>等价但通用的两段式</b>方案：</p>
 *
 * <pre>
 *   1. gather：按 block 表把分散在物理页里的 KV 收集成连续张量
 *      [B, H, maxPast, D]，同时记录每个序列的真实历史长度
 *   2. dense attention：标准 SDPA + 变长 mask
 * </pre>
 *
 * <p>这个方案：</p>
 * <ul>
 *   <li><b>数值上与逐序列 forward 完全一致</b>（这是正确性前提）；</li>
 *   <li><b>调用次数从 O(B) 降到 O(1)</b> —— 真正的批处理收益；</li>
 *   <li>gather 阶段的开销可以接受：block 表在序列生命周期内不变，可以缓存。</li>
 * </ul>
 *
 * <h2>变长 batch 的布局约定</h2>
 * <p>批内各序列的历史长度不同（{@code pastLens[b]}），
 * 但「本步新算的 token」必须放在<b>固定列偏移</b> 上，否则没法拼成一个矩形张量。</p>
 *
 * <p>本实现采用如下布局：</p>
 * <pre>
 *   列 [0 .. P-1]           : 历史 KV（每序列只有前 pastLens[b] 列有效）
 *   列 [P .. P+T-1]         : 本步新算的 KV（所有序列同一位置）
 *   其中 P = maxPast（批内历史长度的最大值）
 * </pre>
 *
 * <p>对应的注意力掩码（对第 b 个序列、第 i 个新 token、第 j 列）：</p>
 * <pre>
 *   allowed(b, i, j)  ⟺  (j &lt; pastLens[b])            ← 历史部分
 *                      ∨ (P &lt;= j &lt;= P + i)          ← 新算部分（因果）
 * </pre>
 *
 * <p>历史与新算之间有一段空隙（当 {@code pastLens[b] &lt; P} 时），
 * 那些列被 mask 掉 —— 这正是 padding 的处理方式。</p>
 *
 * <pre>{@code
 *   PagedAttention attn = new PagedAttention(numHeads, headDim);
 *   Tensor out = attn.forward(q, kNew, vNew, pastK, pastV, pastLens);
 *   // q       : [B, H, T_new, D]
 *   // kNew    : [B, H, T_new, D]
 *   // pastK   : [B, H, P, D]（已 gather 的连续张量，可为 null）
 *   // pastLens: 每个序列的历史长度
 * }</pre>
 */
public final class PagedAttention {

    private final int numHeads;
    private final int headDim;
    private final double scale;

    public PagedAttention(int numHeads, int headDim) {
        if (numHeads <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("numHeads/headDim must be > 0");
        }
        this.numHeads = numHeads;
        this.headDim = headDim;
        this.scale = 1.0 / Math.sqrt(headDim);
    }

    public int numHeads() { return numHeads; }
    public int headDim() { return headDim; }

    /**
     * 批量分页注意力。
     *
     * @param q         [B, H, T_new, D]
     * @param kNew      [B, H, T_new, D] 本步新产生的 K
     * @param vNew      [B, H, T_new, D] 本步新产生的 V
     * @param pastK     [B, H, P, D] 历史 K（已 gather），可为 null / 空
     * @param pastV     [B, H, P, D] 历史 V（已 gather），可为 null / 空
     * @param pastLens  每个序列的历史长度（= 该序列在 cache 中的 token 数）
     * @return [B, H, T_new, D]
     */
    public Tensor forward(Tensor q, Tensor kNew, Tensor vNew,
                          Tensor pastK, Tensor pastV, long[] pastLens) {
        return forward(q, kNew, vNew, pastK, pastV, pastLens, null);
    }

    /**
     * 批量分页注意力，支持<b>批内每行有效 token 数不同</b>。
     *
     * @param rowLens 每行本步的有效 token 数（右边的 padding 必须被屏蔽），
     *                 可为 null（所有行都是满的）
     */
    public Tensor forward(Tensor q, Tensor kNew, Tensor vNew,
                          Tensor pastK, Tensor pastV, long[] pastLens, int[] rowLens) {
        if (q == null || !q.defined()) throw new IllegalArgumentException("q must be defined");
        if (kNew == null || !kNew.defined()) throw new IllegalArgumentException("kNew must be defined");
        if (vNew == null || !vNew.defined()) throw new IllegalArgumentException("vNew must be defined");

        long B = q.size(0);
        long H = q.size(1);
        long T = q.size(2);
        long D = q.size(3);

        if (H != numHeads) {
            throw new IllegalArgumentException("head count mismatch: expected " + numHeads + " got " + H);
        }
        if (D != headDim) {
            throw new IllegalArgumentException("head dim mismatch: expected " + headDim + " got " + D);
        }
        if (pastLens == null || pastLens.length != B) {
            throw new IllegalArgumentException("pastLens length must equal batch size");
        }
        if (rowLens != null && rowLens.length != B) {
            throw new IllegalArgumentException("rowLens length must equal batch size");
        }

        boolean hasPast = pastK != null && pastK.defined() && pastK.dim() == 4 && pastK.size(2) > 0;
        long P = hasPast ? pastK.size(2) : 0L;

        // ---- 拼接：历史列 [0,P) + 新算列 [P, P+T) ----
        Tensor k, v;
        // ★ cat 出来的 k/v 是本层的临时大张量
        //   （B=8, H=14, len=176, D=64, bf16 → 每层 2.5 MB，24 层 32 步 = 3.9 GB）
        //   不显式释放的话，JavaCPP 的终结器跟不上，MPS 侧显存直接爆掉。
        boolean catOwned = false;
        if (hasPast) {
            k = torch.cat(new TensorVector(pastK, kNew), 2);
            v = torch.cat(new TensorVector(pastV, vNew), 2);
            catOwned = true;
        } else {
            k = kNew;
            v = vNew;
        }

        long totalLen = P + T;

        // ---- 注意力打分 ----
        attDtype = q.scalar_type();
        lastDevice = q.device();

        // ★ MPS 原生 fused SDPA 路径：
        //   手写 matmul→softmax→matmul 会把 [B,H,T,totalLen] 的注意力矩阵完整物化，
        //   在 MPS 上 kernel launch 次数暴增，是吞吐的主要瓶颈。
        if (fusedSdpa && q.device().is_mps()) {
            Tensor out = fusedSdpa(q, k, v, B, T, P, totalLen, pastLens, rowLens);
            if (catOwned) { k.close(); v.close(); }
            return out;
        }

        Tensor att = matmul(q, k.transpose(-2, -1)).mul(new Scalar(scale));

        // ---- 变长 + 因果 mask ----
        Tensor mask = buildMask(B, T, P, totalLen, pastLens, rowLens);
        att = att.add(mask);
        mask.close();

        att = softmax(att, -1L);
        Tensor out = matmul(att, v);
        att.close();
        if (catOwned) { k.close(); v.close(); }
        return out;
    }

    /** 是否启用 MPS 原生 fused SDPA（可用系统属性关闭）。 */
    private final boolean fusedSdpa =
            !"0".equals(System.getProperty("pytorch.fusedSdpa", "1"));

    /**
     * MPS 原生 fused scaled-dot-product attention（变长 batch）。
     *
     * <p>变长 batch 的 mask 是逐行不同的，所以不能用 {@code is_causal=true}，
     * 必须传显式的 {@code attn_mask}（[B,1,T,totalLen]）。</p>
     *
     * @return [B, H, T, D]
     */
    private Tensor fusedSdpa(Tensor q, Tensor k, Tensor v, long B, long T,
                             long P, long totalLen, long[] pastLens, int[] rowLens) {
        Tensor mask = buildMask(B, T, P, totalLen, pastLens, rowLens);
        Tensor mask4 = mask.view(new long[]{B, 1, T, totalLen});
        Tensor out = org.bytedeco.pytorch.global.torch.scaled_dot_product_attention(
                q, k, v, new org.bytedeco.pytorch.TensorOptional(mask4), 0.0d, false,
                new org.bytedeco.pytorch.DoubleOptional(scale), false);
        // mask 是每层每步的临时张量，必须显式释放
        mask.close();
        return out;
    }

    /**
     * 构建变长因果 mask，shape {@code [B, 1, T, totalLen]}。
     *
     * <p>完全向量化，无 Python 级循环：</p>
     * <pre>
     *   colIdx     : [1, 1, 1, totalLen]
     *   pastLen[b] : [B, 1, 1, 1]
     *   rowIdx     : [1, 1, T, 1]
     *
     *   allowHist = colIdx &lt;  pastLen[b]
     *   allowNew  = (colIdx &gt;= P) &amp; (colIdx &lt;= P + i)
     *   mask      = (allowHist | allowNew) ? 0 : -1e9
     * </pre>
     */
    private Tensor buildMask(long B, long T, long P, long totalLen, long[] pastLens) {
        return buildMask(lastDevice, B, T, P, totalLen, pastLens, null);
    }

    /**
     * 构建变长因果 mask（支持批内每行有效 token 数不同）。
     *
     * @param rowLens 每行的有效 token 数；{@code null} 表示所有行都是满的
     */
    private Tensor buildMask(long B, long T, long P, long totalLen, long[] pastLens,
                             int[] rowLens) {
        return buildMask(lastDevice, B, T, P, totalLen, pastLens, rowLens);
    }

    /** 上一次 forward 的 q 所在设备（供 buildMask 对齐设备）。 */
    private org.bytedeco.pytorch.Device lastDevice;

    /**
     * 在指定设备上构建变长因果 mask。
     *
     * @param dev 目标设备（必须与 q / k / v 一致）
     */
    private Tensor buildMask(org.bytedeco.pytorch.Device dev, long B, long T, long P,
                             long totalLen, long[] pastLens) {
        return buildMask(dev, B, T, P, totalLen, pastLens, null);
    }

    /**
     * 在指定设备上构建变长因果 mask（支持批内每行有效 token 数不同）。
     *
     * @param rowLens 每行的有效 token 数；{@code null} 表示所有行都是满的
     */
    private Tensor buildMask(org.bytedeco.pytorch.Device dev, long B, long T, long P,
                             long totalLen, long[] pastLens, int[] rowLens) {
        // ★ 所有中间张量必须在 q 所在的设备上构建。
        //   在 CPU 上建 mask 再和 MPS 张量做运算，会报
        //   "Expected all tensors to be on the same device, but found at least two devices"
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(ScalarType.Long)
                        .device(new org.bytedeco.pytorch.DeviceOptional(dev));

        // 列索引 [1, 1, 1, totalLen]
        Tensor colIdx = torch.arange(new Scalar(totalLen), opts)
                .reshape(new long[]{1, 1, 1, totalLen});

        // 行索引 [1, 1, T, 1]
        Tensor rowIdx = torch.arange(new Scalar(T), opts)
                .reshape(new long[]{1, 1, T, 1});

        // 每个序列的历史长度 [B, 1, 1, 1]
        long[] pl = new long[(int) B];
        for (int b = 0; b < B; b++) pl[b] = Math.max(0L, pastLens[b]);
        Tensor pastLenT = torch.tensor(pl, opts).reshape(new long[]{B, 1, 1, 1});

        // ---- 允许历史部分：j < pastLens[b] ----
        Tensor allowHist = colIdx.lt(pastLenT);          // [B, 1, 1, totalLen]

        // ---- 允许新算部分：P <= j <= P + i ----
        // 上界 P + i  → [1, 1, T, 1]
        Tensor newUpper = rowIdx.add(new Scalar(P));     // [1, 1, T, 1]
        Tensor allowNew = colIdx.ge(new Scalar(P)).logical_and(colIdx.le(newUpper));
        // allowNew 形状 [1,1,T,totalLen]

        Tensor allow = allowHist.logical_or(allowNew);   // [B, 1, T, totalLen]

        // ---- 屏蔽每行右侧的 padding ----
        //
        // ★ 连续批处理里每行喂给模型的 token 数不同（prefill 行喂整个 chunk，
        //   decode 行只喂 1 个 token），矩阵是右 padding 的。
        //   padding 位置的 K/V 是垃圾（0 或者上一次 batch 残留的），
        //   如果不屏蔽，注意力会读到它们 —— 结果是 token 数不同的行
        //   会得到不同的、错误的输出。
        //
        //   对第 b 行，第 p 个位置只有在 p < rowLens[b] 时才是真实的。
        if (rowLens != null) {
            long[] rl = new long[(int) B];
            for (int b = 0; b < B; b++) {
                rl[b] = Math.max(0, Math.min((long) T, rowLens[b]));
            }
            Tensor rowLenT = torch.tensor(rl, opts).reshape(new long[]{B, 1, 1, 1});
            // valid[b, 0, i, 0] = (i < rowLens[b])
            Tensor validRow = rowIdx.lt(rowLenT);        // [B, 1, T, 1]
            allow = allow.logical_and(validRow);         // [B, 1, T, totalLen]
        }

        // ★ mask 的 dtype 必须和 att 一致（bf16 时尤其重要，
        //   fp32 mask + bf16 att 会在 MPS 上报 dtype 不匹配）
        return allow.logical_not().to(attDtype).mul(new Scalar(-1e9f));
    }

    /** 注意力打分张量的 dtype（由 forward 设定，供 buildMask 对齐）。 */
    private org.bytedeco.pytorch.global.torch.ScalarType attDtype = ScalarType.Float;

    /**
     * 便捷方法：只有 new KV、没有 past 的纯 prefill 情形。
     */
    public Tensor forwardPrefill(Tensor q, Tensor k, Tensor v) {
        long B = q.size(0);
        long[] zero = new long[(int) B];
        return forward(q, k, v, null, null, zero);
    }

    /** {@code torch.arange(n)}，返回 int64 张量 [n]。 */
    private static Tensor torchArange(long n) {
        return torch.arange(new Scalar(n));
    }

    /** {@code torch.tensor(long[])}。 */
    private static Tensor torchTensor(long[] values) {
        return torch.tensor(values);
    }
}
