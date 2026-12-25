/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject of the "Classpath" exception),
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
package org.bytedeco.pytorch.distributed;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * <b>分片布局表（Shard Layout）</b> —— 分片正确性的根基。
 *
 * <h2>两种分片语义</h2>
 *
 * <p>本类提供两套互补的布局信息，对应大模型训练里的两种主流分片方式：</p>
 *
 * <table border="1">
 *   <caption>布局语义对比</caption>
 *   <tr><th></th><th>全局 flat 分片</th><th>逐参数分片</th></tr>
 *   <tr><td>切分方式</td><td>整个模型的 flat buffer 连续切</td><td>每个参数独立切</td></tr>
 *   <tr><td>优点</td><td>负载最均衡</td><td>通信可按参数独立发起，峰值显存低</td></tr>
 *   <tr><td>PyTorch 对应</td><td>DeepSpeed ZeRO-3 flat buffer</td><td>FSDP {@code FlatParameter}（推荐）</td></tr>
 *   <tr><td>本类 API</td><td>{@link #shardRange} / {@link #paddedTotalNumel}</td>
 *       <td>{@link #paramShardSize} / {@link #paramShardRange} / {@link #paramShardNumel}</td></tr>
 * </table>
 *
 * <p><b>本项目的 ZeRO-2/3 采用逐参数分片</b>，因为：</p>
 * <ol>
 *   <li>reduce-scatter 可以按参数独立发起，不需要先构造全模型梯度 buffer
 *       （100B 模型的梯度是 200 GB，全量 buffer 必然 OOM）；</li>
 *   <li>参数物化（all-gather）也可以按参数独立进行，峰值显存只与单个参数相关；</li>
 *   <li>语义与 FSDP 的 {@code FlatParameter} 一致，便于与 Python 侧对齐验证。</li>
 * </ol>
 *
 * <h2>为什么必须显式记录偏移</h2>
 *
 * <p>朴素做法是把参数压成 flat buffer 后「顺序 narrow」切分。假设参数是
 * {@code [A(10), B(10), C(10)]}，flat 是 {@code [A0..A9, B0..B9, C0..C9]}，
 * 本 rank 拿到 flat 的 {@code [0:15]}，那么这段 flat 里：</p>
 *
 * <pre>
 *   [0:10]  → A 的全部
 *   [10:15] → B 的前 5 个元素   ← 属于 B，但不在 B 的完整范围内
 * </pre>
 *
 * <p>若按「前 10 个给 A，接下来 10 个给 B」的顺序写回，B 会被写成
 * {@code [A 的 5 个残片 + B 的 5 个真实元素]} —— <b>静默的数值错误</b>。
 * 本项目的旧实现（{@code ZeroRedundancyOptimizerTrainer} /
 * {@code ShardedParameterManager}）正是这个 bug。</p>
 *
 * <p>{@link ShardLayout} 用明确的偏移表消除歧义。</p>
 *
 * @see ShardedParameterManager
 * @see org.bytedeco.pytorch.distributed.trainer.ShardedOptimizer
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class ShardLayout {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** 每个参数在全局 flat buffer 中的起始元素下标。 */
    private final long[] flatOffsets;
    /** 每个参数的元素个数。 */
    private final long[] numels;
    /** flat buffer 总元素数。 */
    private final long totalNumel;
    /** 参数张量引用（与偏移表同序）。 */
    private final List<Tensor> params;

    private ShardLayout(List<Tensor> params, long[] flatOffsets, long[] numels, long totalNumel) {
        this.params = params;
        this.flatOffsets = flatOffsets;
        this.numels = numels;
        this.totalNumel = totalNumel;
    }

    // ========================================================================
    // 构造
    // ========================================================================

    /** 从参数列表构建布局（跳过 null / 已释放的条目）。 */
    public static ShardLayout of(List<Tensor> params) {
        Objects.requireNonNull(params, "params");
        List<Tensor> live = new ArrayList<>(params.size());
        List<Long> offsets = new ArrayList<>(params.size());
        List<Long> sizes = new ArrayList<>(params.size());
        long cur = 0;
        for (Tensor p : params) {
            if (p == null || p.isNull()) continue;
            live.add(p);
            offsets.add(cur);
            long n = p.numel();
            sizes.add(n);
            cur += n;
        }
        long[] off = new long[offsets.size()];
        long[] num = new long[sizes.size()];
        for (int i = 0; i < off.length; i++) {
            off[i] = offsets.get(i);
            num[i] = sizes.get(i);
        }
        return new ShardLayout(live, off, num, cur);
    }

    /** 从 module 的参数构建布局。 */
    public static ShardLayout ofModule(org.bytedeco.pytorch.nn.Module module) {
        return of(TrainerOps.collectParameters(module));
    }

    // ========================================================================
    // 基本信息
    // ========================================================================

    /** flat buffer 总元素数。 */
    public long totalNumel() { return totalNumel; }

    /** 参数个数。 */
    public int paramCount() { return params.size(); }

    /** 参与布局的参数张量。 */
    public List<Tensor> params() { return List.copyOf(params); }

    /** 第 i 个参数在 flat buffer 中的起始下标。 */
    public long flatOffset(int i) { return flatOffsets[i]; }

    /** 第 i 个参数的元素个数。 */
    public long numel(int i) { return numels[i]; }

    /** 第 i 个参数在 flat buffer 中的结束下标（不含）。 */
    public long flatEnd(int i) { return flatOffsets[i] + numels[i]; }

    // ========================================================================
    // 全局 flat 分片
    // ========================================================================

    /**
     * 计算本 rank 在<b>全局 flat buffer</b> 中的分片区间。
     *
     * <p>连续等分 + 末尾补齐（与 DeepSpeed ZeRO-3 的 flat buffer 一致）：</p>
     * <pre>
     *   shardSize = ceil(totalNumel / worldSize)
     *   start    = rank * shardSize
     *   end      = min(start + shardSize, totalNumel)
     * </pre>
     */
    public long[] shardRange(int rank, int worldSize) {
        if (worldSize <= 1) return new long[]{0, totalNumel};
        long shardSize = (totalNumel + worldSize - 1) / worldSize;
        long start = (long) rank * shardSize;
        if (start > totalNumel) start = totalNumel;
        long end = Math.min(start + shardSize, totalNumel);
        if (end < start) end = start;
        return new long[]{start, end};
    }

    /** 本 rank 分片的元素个数。 */
    public long shardNumel(int rank, int worldSize) {
        long[] r = shardRange(rank, worldSize);
        return r[1] - r[0];
    }

    /** 补齐到 worldSize 整数倍的 flat 长度（all-gather 的 buffer 大小）。 */
    public long paddedTotalNumel(int worldSize) {
        if (worldSize <= 1) return totalNumel;
        long shardSize = (totalNumel + worldSize - 1) / worldSize;
        return shardSize * (long) worldSize;
    }

    // ========================================================================
    // 逐参数分片
    // ========================================================================

    /** 第 i 个参数切成 worldSize 份时，每份的元素数（向上取整）。 */
    public long paramShardSize(int i, int worldSize) {
        if (worldSize <= 1) return numels[i];
        return (numels[i] + worldSize - 1) / worldSize;
    }

    /**
     * 第 i 个参数中，本 rank 负责的区间（参数内局部坐标）。
     *
     * @return {@code {start, end}}；end 可能 &lt; start（当参数太小、分不到本 rank）
     */
    public long[] paramShardRange(int i, int rank, int worldSize) {
        long n = numels[i];
        if (worldSize <= 1) return new long[]{0, n};
        long shard = paramShardSize(i, worldSize);
        long start = (long) rank * shard;
        if (start > n) start = n;
        long end = Math.min(start + shard, n);
        if (end < start) end = start;
        return new long[]{start, end};
    }

    /** 第 i 个参数中，本 rank 负责的元素数。 */
    public long paramShardNumel(int i, int rank, int worldSize) {
        long[] r = paramShardRange(i, rank, worldSize);
        return r[1] - r[0];
    }

    /** 第 i 个参数分片后的对齐长度（用于 all-gather / reduce-scatter 的等长要求）。 */
    public long paramShardPaddedSize(int i, int worldSize) {
        return paramShardSize(i, worldSize) * (long) worldSize;
    }

    // ========================================================================
    // 写回
    // ========================================================================

    /**
     * 把 flat buffer 中属于本 rank 的分片内容写回对应参数。
     *
     * <p><b>语义</b>：参数在写回后<b>只包含本 rank 负责的那一段元素</b>，
     * 其余元素保留原值（不会被清零）。
     * 这是 ZeRO-3 的标准行为 —— 参数张量本身保持完整形状，
     * 但内容在 reshard 之后只有本地分片是「有效」的。</p>
     *
     * <p>如果调用方的意图是「把完整参数写回」（例如 all-gather 后），
     * 应使用 {@link #scatterFullIntoParams}。</p>
     */
    public void scatterIntoParams(Tensor flat, int rank, int worldSize) {
        long[] range = shardRange(rank, worldSize);
        writeSlice(flat, range[0], range[1]);
    }

    /**
     * 把 flat buffer（完整内容，长度 &ge; {@link #totalNumel()}）写回<b>所有</b>参数。
     *
     * <p>用于 all-gather 之后：此时 flat 里已经是全量参数，
     * 需要按参数边界精确切分回各自的张量。</p>
     */
    public void scatterFullIntoParams(Tensor flat) {
        writeSlice(flat, 0, totalNumel);
    }

    /**
     * 把 flat buffer 的 {@code [lo, hi)} 区间写回与之相交的参数。
     *
     * <p>对每个相交参数，取 flat 中的对应片段，
     * 用 {@code copy_} 写进参数张量的对应位置。
     * 参数张量形状保持不变（只改内容）。</p>
     */
    private void writeSlice(Tensor flat, long lo, long hi) {
        Objects.requireNonNull(flat, "flat");
        if (hi <= lo) return;
        long flatLen = flat.numel();
        if (flatLen < hi) {
            throw new IllegalArgumentException(
                    "flat buffer too small: numel=" + flatLen + " need at least " + hi);
        }
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard()) {
            for (int i = 0; i < params.size(); i++) {
                long pStart = flatOffsets[i];
                long pEnd = pStart + numels[i];
                long srcStart = Math.max(pStart, lo);
                long srcEnd = Math.min(pEnd, hi);
                if (srcEnd <= srcStart) continue;

                long localOff = srcStart - pStart;
                long length = srcEnd - srcStart;

                Tensor p = params.get(i);
                if (p == null || p.isNull()) continue;
                Tensor src = flat.narrow(0, srcStart, length);
                try {
                    Tensor dst = p.reshape(-1).narrow(0, localOff, length);
                    try {
                        dst.copy_(src.reshape(-1));
                    } finally {
                        try { dst.close(); } catch (Throwable ignored) { }
                    }
                } catch (Throwable t) {
                    throw new IllegalStateException(
                            "failed to write shard into param #" + i
                                    + " (numel=" + numels[i] + ", localOff=" + localOff
                                    + ", length=" + length + "): " + t, t);
                } finally {
                    try { src.close(); } catch (Throwable ignored) { }
                }
            }
        }
    }

    // ========================================================================
    // 组装 / 拆分
    // ========================================================================

    /**
     * 把参数列表压成单个 flat 1D tensor。
     *
     * <p>与 {@link TrainerOps#flatten} 的差别：本方法保证 flat 布局与
     * 本表的偏移表<b>严格一致</b>（按参数顺序、每个参数 flatten 后拼接）。</p>
     *
     * @param device 目标设备
     * @param dtype  目标 dtype
     * @return 调用方拥有返回的 tensor
     */
    public Tensor flattenTo(org.bytedeco.pytorch.Device device,
                            org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        if (params.isEmpty()) {
            return org.bytedeco.pytorch.global.torch.zeros(0L).to(device, dtype);
        }
        TensorVector vec = new TensorVector();
        for (Tensor p : params) {
            vec.push_back(p.detach().reshape(-1).to(device, dtype));
        }
        return org.bytedeco.pytorch.global.torch.cat(vec).detach();
    }

    /**
     * 直接构建<b>本 rank 的分片</b>（不经过全量 flat buffer）。
     *
     * <p>这是 100B 规模的关键优化：朴素做法是「先 flatten 全量参数（200 GB），
     * 再切片」，在万亿参数模型上必然 OOM。本方法只分配
     * {@code shardNumel(rank, worldSize)} 个元素。</p>
     *
     * @param device    目标设备
     * @param dtype     目标 dtype
     * @param rank      本 rank
     * @param worldSize 总 rank 数
     * @return 调用方拥有返回的 tensor
     */
    public Tensor buildLocalShard(org.bytedeco.pytorch.Device device,
                                  org.bytedeco.pytorch.global.torch.ScalarType dtype,
                                  int rank, int worldSize) {
        long[] range = shardRange(rank, worldSize);
        long len = range[1] - range[0];
        if (len <= 0) {
            return org.bytedeco.pytorch.global.torch.zeros(0L).to(device, dtype);
        }
        TensorVector vec = new TensorVector();
        try {
            for (int i = 0; i < params.size(); i++) {
                long pStart = flatOffsets[i];
                long pEnd = pStart + numels[i];
                long a = Math.max(pStart, range[0]);
                long b = Math.min(pEnd, range[1]);
                if (b <= a) continue;
                long localOff = a - pStart;
                long n = b - a;
                Tensor p = params.get(i);
                if (p == null || p.isNull()) {
                    vec.push_back(org.bytedeco.pytorch.global.torch.zeros(n).to(device, dtype));
                } else {
                    Tensor slice = p.detach().reshape(-1).narrow(0, localOff, n);
                    try {
                        // clone() 而非 contiguous()：contiguous() 在已连续时返回
                        // 同一个 TensorImpl，下面的 slice.close() 会把它释放掉，
                        // 导致返回的张量变成悬空指针（native SIGBUS / use-after-free）。
                        vec.push_back(slice.clone().to(device, dtype));
                    } finally {
                        try { slice.close(); } catch (Throwable ignored) { }
                    }
                }
            }
            if (vec.size() == 0) {
                return org.bytedeco.pytorch.global.torch.zeros(len).to(device, dtype);
            }
            return org.bytedeco.pytorch.global.torch.cat(vec).detach();
        } finally {
            for (long i = 0; i < vec.size(); i++) {
                try { vec.get(i).close(); } catch (Throwable ignored) { }
            }
        }
    }

    /**
     * 构建第 i 个参数中本 rank 负责的那一段（逐参数分片的核心原语）。
     *
     * @param i         参数下标
     * @param rank      本 rank
     * @param worldSize 总 rank 数
     * @param device    目标设备
     * @param dtype     目标 dtype
     * @return 调用方拥有返回的 tensor；长度 = paramShardNumel
     */
    public Tensor buildParamShard(int i, int rank, int worldSize,
                                  org.bytedeco.pytorch.Device device,
                                  org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        long[] r = paramShardRange(i, rank, worldSize);
        long len = r[1] - r[0];
        if (len <= 0) {
            return org.bytedeco.pytorch.global.torch.zeros(0L).to(device, dtype);
        }
        Tensor p = params.get(i);
        if (p == null || p.isNull()) {
            return org.bytedeco.pytorch.global.torch.zeros(len).to(device, dtype);
        }
        Tensor slice = p.detach().reshape(-1).narrow(0, r[0], len);
        try {
            // clone() 保证返回的张量拥有独立的 storage，可以安全 close()。
            // contiguous() 在输入已连续时会返回同一个 TensorImpl（use-after-free 风险）。
            return slice.clone().to(device, dtype);
        } finally {
            try { slice.close(); } catch (Throwable ignored) { }
        }
    }

    /**
     * 从 full flat buffer 中提取属于 {@code rank} 的分片（返回新 tensor）。
     *
     * @param full      全量 flat buffer
     * @param rank      目标 rank
     * @param worldSize 总 rank 数
     * @param device    目标设备
     * @param dtype     目标 dtype
     * @return 调用方拥有返回的 tensor；长度为 shardNumel
     */
    public Tensor extractShard(Tensor full, int rank, int worldSize,
                               org.bytedeco.pytorch.Device device,
                               org.bytedeco.pytorch.global.torch.ScalarType dtype) {
        long[] range = shardRange(rank, worldSize);
        long len = range[1] - range[0];
        if (len <= 0) {
            return org.bytedeco.pytorch.global.torch.zeros(0L).to(device, dtype);
        }
        Tensor out = full.narrow(0, range[0], len).clone().to(device, dtype);
        return out;
    }

    @Override
    public String toString() {
        return "ShardLayout{params=" + params.size()
                + ", totalNumel=" + totalNumel
                + ", firstOffsets=" + java.util.Arrays.toString(
                        java.util.Arrays.copyOf(flatOffsets, Math.min(4, flatOffsets.length)))
                + "...";
    }
}
