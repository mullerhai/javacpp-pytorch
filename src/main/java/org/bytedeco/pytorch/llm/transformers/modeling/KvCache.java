/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, "License");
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
package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.Tensors;

import java.util.Arrays;

/**
 * <b>预分配 KV cache</b>（消除每步 {@code torch.cat} 的 O(n²) 拷贝与显存泄漏）。
 *
 * <p><b>为什么需要它</b>：早期实现每解码一步都用
 * {@code cat([past, new], dim=2)} 重建整条 KV 序列。这有两个致命问题：</p>
 * <ol>
 *   <li><b>显存泄漏 → OOM</b>：每步为全部 28 层分配一份新的 KV 张量，
 *       旧张量要等 Java GC + JavaCPP deallocator 才释放。Qwen3-0.6B 跑 256 步
 *       累计可分配 <b>~14 GiB</b>，直接撞上 MPS 的 20 GiB 上限。</li>
 *   <li><b>O(n²) 拷贝</b>：第 n 步要拷贝 n 个 token 的 KV，整体是 O(T²)，
 *       长上下文时 decode 吞吐断崖式下跌。</li>
 * </ol>
 *
 * <p><b>本类的做法</b>：一次性预分配 {@code [B, nHeads, maxLen, headDim]} 的
 * 缓冲区，每步把新的 K/V 用 {@code copy_} <b>原地写入</b>已分配槽位。
 * 显存占用恒定（不再随步数增长），拷贝量 O(T)（不再 O(T²)）。</p>
 *
 * <p><b>布局</b>：{@code [B, nHeads, maxLen, headDim]}，已写入区间为
 * {@code [0, length)}，读取时用 {@link #view} 切出 {@code [B, nHeads, length, headDim]}。</p>
 */
public final class KvCache {

    private final Tensor[] ks;
    private final Tensor[] vs;
    private final long maxLen;
    private long length;

    private KvCache(Tensor[] ks, Tensor[] vs, long maxLen) {
        this.ks = ks;
        this.vs = vs;
        this.maxLen = maxLen;
        this.length = 0;
    }

    // ------------------------------------------------------------------
    // 工厂
    // ------------------------------------------------------------------

    /**
     * 分配 KV cache。
     *
     * @param device    目标设备（必须与模型一致）
     * @param numLayers 层数
     * @param nHeads    attention head 数（GQA 已 repeat 到 nHeads）
     * @param headDim   每个 head 的维度
     * @param maxLen    最大上下文长度
     * @param dtype     K/V 的 dtype（通常与模型权重一致）
     */
    public static KvCache allocate(Device device, int numLayers, int nHeads,
                                   int headDim, long maxLen, ScalarType dtype) {
        Tensor[] ks = new Tensor[numLayers];
        Tensor[] vs = new Tensor[numLayers];
        TensorOptions opts = new TensorOptions(dtype).device(new org.bytedeco.pytorch.DeviceOptional(device));
        for (int i = 0; i < numLayers; i++) {
            ks[i] = torch.empty(new long[]{1, nHeads, maxLen, headDim}, opts, new org.bytedeco.pytorch.MemoryFormatOptional());
            vs[i] = torch.empty(new long[]{1, nHeads, maxLen, headDim}, opts, new org.bytedeco.pytorch.MemoryFormatOptional());
        }
        return new KvCache(ks, vs, maxLen);
    }

    // ------------------------------------------------------------------
    // 状态
    // ------------------------------------------------------------------

    /** 已写入的 token 数。 */
    public long length() { return length; }

    /** 最大容量。 */
    public long maxLen() { return maxLen; }

    /** 剩余容量。 */
    public long remaining() { return maxLen - length; }

    /** 底层 K 缓冲区（只读用途）。 */
    public Tensor[] keyBuffers() { return ks; }

    /** 底层 V 缓冲区（只读用途）。 */
    public Tensor[] valueBuffers() { return vs; }

    // ------------------------------------------------------------------
    // 写入
    // ------------------------------------------------------------------

    /**
     * 把本步新产生的 K/V 原地写入 cache，并推进长度。
     *
     * @param layer 层号
     * @param newK  新 K，形状 [B, nHeads, T, headDim]
     * @param newV  新 V，形状 [B, nHeads, T, headDim]
     * @return 写入后新的 cache 长度
     */
    public long append(int layer, Tensor newK, Tensor newV) {
        long T = newK.size(2);
        if (length + T > maxLen) {
            throw new IllegalStateException("KV cache 溢出: length=" + length
                    + " + T=" + T + " > maxLen=" + maxLen);
        }
        // narrow 得到目标槽位视图，copy_ 原地写入 —— 不分配新张量。
        // ★ 修复：原实现只写不推进 length，连续 append 同一层会反复覆盖 [0,T)。
        //   现语义：append 写当前游标处并推进 length（单层顺序调用请改用 writeAndView+commit）。
        Tensor kSlot = ks[layer].narrow(2, length, T);
        Tensor vSlot = vs[layer].narrow(2, length, T);
        try { kSlot.copy_(newK); vSlot.copy_(newV); }
        finally { Tensors.release(kSlot); Tensors.release(vSlot); }
        length += T;
        return length;
    }

    /**
     * 推进长度（当写入已由调用方完成时使用）。
     *
     * <p><b>注意</b>：一次 forward 会写<b>所有层</b>，但长度只应推进一次
     * —— 调用方应在所有层写完后调用一次本方法。</p>
     */
    public void advance(long t) {
        if (length + t > maxLen) {
            throw new IllegalStateException("KV cache 溢出: length=" + length
                    + " + t=" + t + " > maxLen=" + maxLen);
        }
        length += t;
    }

    /** 清空（复用已分配的显存，不重新分配）。 */
    public void reset() { length = 0; }

    // ------------------------------------------------------------------
    // 读取
    // ------------------------------------------------------------------

    /**
     * 取已写入区间的 K 视图，形状 {@code [B, nHeads, length, headDim]}。
     *
     * <p>返回的是<b>视图</b>（不拷贝），可用于 attention 的 matmul。</p>
     */
    public Tensor view(int layer) {
        return ks[layer].narrow(2, 0, length);
    }

    /** 取已写入区间的 V 视图。 */
    public Tensor viewV(int layer) {
        return vs[layer].narrow(2, 0, length);
    }

    /**
     * 供 attention 一次性拿到本层的「历史 + 新」完整序列。
     *
     * <p><b>关键优化</b>：新 K/V 先原地写入 buffer，然后直接对 buffer 的
     * {@code [0, length+T)} 区间做 attention —— <b>完全不需要 {@code cat}</b>。</p>
     *
     * <p><b>长度语义</b>：本方法<b>不</b>推进 {@link #length}。一次 forward
     * 会依次调用所有层，最后由调用方调用一次 {@link #commit(int)} 推进长度。
     * 这样避免「每层都推进一次」导致的长度错乱。</p>
     *
     * @param layer 层号
     * @param newK  新 K [B, nHeads, T, headDim]
     * @param newV  新 V [B, nHeads, T, headDim]
     * @return {@code {fullK, fullV}}，形状均为 [B, nHeads, length+T, headDim]
     */
    public Tensor[] writeAndView(int layer, Tensor newK, Tensor newV) {
        long T = newK.size(2);
        long old = length;
        if (old + T > maxLen) {
            throw new IllegalStateException("KV cache 溢出: length=" + old
                    + " + T=" + T + " > maxLen=" + maxLen);
        }
        // narrow 得到目标槽位视图，copy_ 原地写入 —— 不分配新张量。
        // 注意：narrow 的返回值也是原生张量，必须显式释放，
        // 否则每层每步会留下 2 个悬挂对象。
        Tensor kSlot = ks[layer].narrow(2, old, T);
        Tensor vSlot = vs[layer].narrow(2, old, T);
        try {
            kSlot.copy_(newK);
            vSlot.copy_(newV);
        } finally {
            Tensors.release(kSlot);
            Tensors.release(vSlot);
        }
        return new Tensor[]{
                ks[layer].narrow(2, 0, old + T),
                vs[layer].narrow(2, 0, old + T)
        };
    }

    /**
     * 提交本轮写入，推进长度。
     *
     * <p>必须在<b>所有层</b>都调用完 {@link #writeAndView} 之后调用一次。</p>
     *
     * @param t 本轮新增的 token 数
     */
    public void commit(int t) {
        advance(t);
    }

    // ------------------------------------------------------------------
    // 释放
    // ------------------------------------------------------------------

    /** 回滚长度（投机解码拒绝时用）。 */
    public void truncate(long newLength) {
        if (newLength < 0 || newLength > length) throw new IllegalArgumentException("newLength out of range: " + newLength);
        length = newLength;
    }

    /** 释放底层缓冲区。 */
    public void close() {
        for (int i = 0; i < ks.length; i++) {
            if (ks[i] != null) { ks[i].close(); ks[i] = null; }
            if (vs[i] != null) { vs[i].close(); vs[i] = null; }
        }
    }

    @Override
    public String toString() {
        return "KvCache{layers=" + ks.length + ", length=" + length
                + ", maxLen=" + maxLen + "}";
    }

    /**
     * 把「已分配但未使用」的空间清零（换 batch / 换序列时可选）。
     *
     * <p>一般不需要：{@link #reset()} 只重置长度指针，读取时永远只看
     * {@code [0, length)} 区间。</p>
     */
    public void zeroFill() {
        for (int i = 0; i < ks.length; i++) {
            ks[i].zero_();
            vs[i].zero_();
        }
    }

    /** 诊断信息：各层 buffer 的形状。 */
    public String describe() {
        if (ks.length == 0) return "KvCache{empty}";
        return "KvCache{length=" + length + "/" + maxLen
                + ", K[0].shape=" + Arrays.toString(new long[]{ks[0].size(0), ks[0].size(1), ks[0].size(2), ks[0].size(3)})
                + "}";
    }

    /** 兼容：单元素 LongOptional 视图。 */
    static LongOptional opt(long v) { return new LongOptional(v); }
}
