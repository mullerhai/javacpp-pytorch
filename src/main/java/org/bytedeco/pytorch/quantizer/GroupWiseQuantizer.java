/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.quantizer;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.util.Arrays;

/**
 * Group-wise 权重量化器 —— AWQ / GPTQ / GGUF 风格的分组量化。
 *
 * <p><b>分组约定</b>（对齐 AWQ / GPTQ / GGUF）：权重按 {@code [out, in]} 布局，
 * 沿 <b>输入维 (in)</b> 每 {@code groupSize} 个元素划一组，
 * <b>每个输出通道的每一组各有自己的 scale</b>。</p>
 *
 * <p>因此 scale 的形状是 {@code [out, numGroups]}：</p>
 * <pre>
 *   weight  : [out, in]
 *   groups  : numGroups = ceil(in / groupSize)
 *   scale   : [out, numGroups]
 *   q       : [out, in]  整数（值域 [0, 2^bits-1]）
 * </pre>
 *
 * <p>这正是 GPTQ 的 Hessian 分块布局，也是 GGUF 的 Q4_K/Q3_K/Q2_K 的
 * 「每块一个 scale」思想的推广。</p>
 *
 * <p><b>对称 vs 非对称</b>：</p>
 * <ul>
 *   <li>对称：scale = max(|min|,|max|) / levels，zero_point = 0（GPTQ / AWQ 默认）</li>
 *   <li>非对称：scale = (max-min) / levels，zero_point = round(-min/scale)（GGUF Q4_1 风格）</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class GroupWiseQuantizer implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** 量化结果。 */
    public static final class Result implements AutoCloseable {
        /** 反量化后的权重（浮点，形状与输入一致）。 */
        public final Tensor dequantized;
        /** 每组 scale，形状 [out, numGroups]。 */
        public final Tensor scales;
        /** 每组 zero_point，形状 [out, numGroups]。 */
        public final Tensor zeroPoints;
        /** 打包后的位流。 */
        public final byte[] packed;
        /** 位宽。 */
        public final int bits;
        /** 每组元素数。 */
        public final int groupSize;

        Result(Tensor dequantized, Tensor scales, Tensor zeroPoints, byte[] packed,
               int bits, int groupSize) {
            this.dequantized = dequantized;
            this.scales = scales;
            this.zeroPoints = zeroPoints;
            this.packed = packed;
            this.bits = bits;
            this.groupSize = groupSize;
        }

        /** 有效位宽（含 scale/zp 开销）。 */
        public double effectiveBitsPerWeight() {
            long n = dequantized.numel();
            double payload = packed.length * 8.0 / n;
            double overhead = (scales.numel() * 16 + zeroPoints.numel() * 8) / n;
            return payload + overhead;
        }

        @Override
        public void close() {
            if (dequantized != null) dequantized.close();
            if (scales != null) scales.close();
            if (zeroPoints != null) zeroPoints.close();
        }
    }

    private final int bits;
    private final int groupSize;
    private final boolean symmetric;

    public GroupWiseQuantizer(QuantDType dtype, int groupSize, boolean symmetric) {
        if (groupSize <= 0) throw new IllegalArgumentException("groupSize 必须为正，收到 " + groupSize);
        this.bits = dtype.bits();
        this.groupSize = groupSize;
        this.symmetric = symmetric;
    }

    public GroupWiseQuantizer(QuantDType dtype, int groupSize) {
        this(dtype, groupSize, true);
    }

    /**
     * 量化权重。
     *
     * @param weight 权重 [out, in] 或 [out, in, ...]
     * @return 量化结果
     */
    public Result quantize(Tensor weight) {
        if (weight == null || !weight.defined() || weight.numel() == 0) {
            throw new IllegalArgumentException("权重不能为空");
        }
        long out = weight.size(0);
        long in = weight.dim() >= 2 ? weight.size(1) : 1;
        long rest = weight.numel() / Math.max(1, out * in);
        long numGroups = (in + groupSize - 1) / groupSize;

        // [out, in, rest] → 沿 in 分组
        Tensor w3 = weight.contiguous().reshape(new long[]{out, in, rest}).to(torch.ScalarType.Float);

        // 沿 in 维补齐到 groupSize 的整数倍
        long paddedIn = numGroups * groupSize;
        Tensor padded = w3;
        if (paddedIn > in) {
            Tensor pad = torch.full(new long[]{out, paddedIn - in, rest},
                    new Scalar(0.0), w3.options());
            padded = torch.cat(new org.bytedeco.pytorch.TensorVector(w3, pad), 1);
        }

        // [out, numGroups, groupSize * rest]
        Tensor grouped = padded.reshape(new long[]{out, numGroups, groupSize * rest});

        // 每组的 min / max（沿组内维归约）
        Tensor mn = grouped.min().values();   // [out, numGroups]
        Tensor mx = grouped.max().values();   // [out, numGroups]

        int levels = (1 << bits) - 1;
        Tensor scale;
        Tensor zp;
        if (symmetric) {
            Tensor absMax = torch.maximum(mn.abs(), mx.abs());
            scale = absMax.div(new Scalar((double) levels));
            scale = torch.where(scale.eq(new Scalar(0.0)), torch.ones_like(scale), scale);
            zp = torch.zeros_like(scale);
        } else {
            Tensor range = mx.sub(mn);
            scale = range.div(new Scalar((double) levels));
            scale = torch.where(scale.eq(new Scalar(0.0)), torch.ones_like(scale), scale);
            zp = mn.div(scale).round().neg();
            zp = zp.clamp(new ScalarOptional(new Scalar(0.0)),
                          new ScalarOptional(new Scalar((double) levels)));
        }

        // 广播回 [out, numGroups, groupSize*rest]
        long[] gShape = new long[]{out, numGroups, groupSize * rest};
        Tensor sB = scale.reshape(new long[]{out, numGroups, 1}).expand(gShape);
        Tensor zB = zp.reshape(new long[]{out, numGroups, 1}).expand(gShape);

        // 量化到 [0, levels]
        Tensor q = grouped.div(sB).round().add(zB)
                .clamp(new ScalarOptional(new Scalar(0.0)),
                       new ScalarOptional(new Scalar((double) levels)))
                .to(torch.ScalarType.Int);

        // 反量化
        Tensor deq = q.to(torch.ScalarType.Float).sub(zB).mul(sB);

        // 去掉 padding，还原成原形状
        Tensor deqFlat = deq.reshape(new long[]{out, paddedIn, rest});
        if (paddedIn > in) {
            deqFlat = deqFlat.narrow(1, 0, in);
        }
        Tensor dequantized = deqFlat.reshape(weight.sizes()).clone();

        // 打包：按 [out, in] 行优先顺序（与 GGUF / GPTQ 一致）
        byte[] packed = packTensor(q, out, in, rest, paddedIn);

        return new Result(dequantized, scale.clone(), zp.clone(), packed, bits, groupSize);
    }

    /**
     * 把量化后的整数张量打包成 N-bit 位流。
     *
     * <p>元素遍历顺序：{@code (out, in)} 行优先，最后一维（rest）作为块内连续。</p>
     */
    private byte[] packTensor(Tensor q, long out, long in, long rest, long paddedIn) {
        // q: [out, numGroups, groupSize*rest] —— 需重排成 (out, in, rest) 严格行优先
        long numGroups = (in + groupSize - 1) / groupSize;
        int total = (int) (out * in * rest);
        int[] ordered = new int[total];

        // 用 int32 的裸指针批量读，避免逐元素 native 调用
        Tensor qFlat = q.contiguous().to(torch.ScalarType.Int);
        int[] raw = new int[(int) qFlat.numel()];
        qFlat.data_ptr_int().get(raw);

        long groupStride = groupSize * rest;
        int k = 0;
        for (long o = 0; o < out; o++) {
            long rowBase = o * numGroups * groupStride;
            for (long c = 0; c < in; c++) {
                long g = c / groupSize;
                long j = c % groupSize;
                long base = rowBase + g * groupStride + j * rest;
                for (long r = 0; r < rest; r++) {
                    ordered[k++] = raw[(int) (base + r)];
                }
            }
        }
        return BitPacker.pack(ordered, bits);
    }

    /**
     * 从位流反量化（用于加载验证）。
     *
     * @param packed    位流
     * @param out       输出通道数
     * @param in        输入通道数
     * @param rest      尾部连续维
     * @param scales    [out, numGroups]
     * @param zeroPoints [out, numGroups]
     * @return 反量化后的张量 [out, in, rest]
     */
    public Tensor dequantize(byte[] packed, long out, long in, long rest,
                             Tensor scales, Tensor zeroPoints) {
        int total = (int) (out * in * rest);
        int[] values = BitPacker.unpack(packed, total, bits);
        long numGroups = (in + groupSize - 1) / groupSize;

        float[] res = new float[total];
        int k = 0;
        for (long o = 0; o < out; o++) {
            for (long c = 0; c < in; c++) {
                long g = c / groupSize;
                float s = scales.select(0, o).select(0, g).item_float();
                int z = (int) zeroPoints.select(0, o).select(0, g).item_long();
                for (long r = 0; r < rest; r++) {
                    res[k++] = symmetric ? (values[k - 1] * s) : ((values[k - 1] - z) * s);
                }
            }
        }
        return fromFloats(res, new long[]{out, in, rest});
    }

    /** float 数组 → Tensor（float32）。 */
    public static Tensor fromFloats(float[] values, long[] shape) {
        Tensor t = torch.tensor(values);
        return t.reshape(shape).clone();
    }

    public int bits() { return bits; }
    public int groupSize() { return groupSize; }
    public boolean symmetric() { return symmetric; }

    @Override
    public void close() { }
}
