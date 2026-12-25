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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * 通用 N-bit 打包器 —— 支持 2 / 3 / 4 / 8 bit 的无符号整数打包。
 *
 * <p>布局：little-endian bitstream，低位先出（LSB-first），
 * 与 {@code bitsandbytes} / {@code ggml} 的 nibble 约定一致。</p>
 *
 * <p><b>打包数学</b>：</p>
 * <pre>
 *   每字节容纳 floor(8 / bits) 个值（4bit→2, 3bit→2, 2bit→4）
 *   总字节数 = ceil(n * bits / 8)
 *   值 v 的第 i 个：bitOffset = i * bits
 *                     byteIndex = bitOffset / 8
 *                     shift     = bitOffset % 8
 *   写入时可能跨字节 → 需要 shift + bits > 8 的处理
 * </pre>
 */
public final class BitPacker {

    private BitPacker() {}

    /** 每字节能放多少个值。 */
    public static int valuesPerByte(int bits) {
        return Math.max(1, 8 / bits);
    }

    /** 打包所需字节数。 */
    public static int packedSize(int n, int bits) {
        return (int) (((long) n * bits + 7) / 8);
    }

    /**
     * 把 int 值打包成 N-bit little-endian bitstream。
     *
     * @param values 值（必须非负，且 &lt; 2^bits）
     * @param bits   位宽（1..8）
     * @return 打包后的字节数组
     */
    public static byte[] pack(int[] values, int bits) {
        if (bits < 1 || bits > 8) throw new IllegalArgumentException("bits 必须在 [1,8]，收到 " + bits);
        int maxVal = (1 << bits) - 1;
        byte[] out = new byte[packedSize(values.length, bits)];
        int bitPos = 0;
        for (int v : values) {
            if (v < 0 || v > maxVal) {
                throw new IllegalArgumentException("值 " + v + " 超出 " + bits + "-bit 范围 [0," + maxVal + "]");
            }
            int byteIndex = bitPos >>> 3;
            int shift = bitPos & 7;
            // 跨字节写入：低位在前
            out[byteIndex] |= (byte) ((v << shift) & 0xFF);
            if (shift + bits > 8) {
                out[byteIndex + 1] |= (byte) ((v >>> (8 - shift)) & 0xFF);
            }
            bitPos += bits;
        }
        return out;
    }

    /**
     * 解包 N-bit little-endian bitstream。
     *
     * @param data  打包字节
     * @param n     值个数
     * @param bits  位宽
     * @return 解出的整数值
     */
    public static int[] unpack(byte[] data, int n, int bits) {
        if (bits < 1 || bits > 8) throw new IllegalArgumentException("bits 必须在 [1,8]，收到 " + bits);
        int mask = (1 << bits) - 1;
        int[] out = new int[n];
        int bitPos = 0;
        for (int i = 0; i < n; i++) {
            int byteIndex = bitPos >>> 3;
            int shift = bitPos & 7;
            int v = (data[byteIndex] >>> shift) & mask;
            if (shift + bits > 8) {
                v |= (data[byteIndex + 1] << (8 - shift)) & mask;
            }
            out[i] = v;
            bitPos += bits;
        }
        return out;
    }

    /**
     * 把 float 值按 group 量化并打包（权重量化的核心路径）。
     *
     * <p>对每个 group（沿 dim1 分组）：
     * <ol>
     *   <li>求该组的 min/max；</li>
     *   <li>算 scale = (max-min)/levels，zp = 0（对称）或 affine；</li>
     *   <li>把值映射到 [0, 2^bits-1] 并打包。</li>
     * </ol>
     *
     * <p><b>输出布局</b>（与 AWQ / GPTQ / GGUF 的 group 量化一致）：
     * <pre>
     *   [packed_values ...] | [scales (f16 per group)] | [zero_points (i8 per group)]
     * </pre>
     *
     * @param weight    权重 [rows, cols] 或更高维
     * @param bits      位宽（2/3/4/8）
     * @param groupSize 每组元素数
     * @param symmetric 是否对称量化
     * @return 打包结果
     */
    public static PackedTensor packGroupWise(float[] weight, long[] shape, int bits,
                                             int groupSize, boolean symmetric) {
        if (weight == null) throw new IllegalArgumentException("weight");
        long total = weight.length;
        long cols = shape.length >= 2 ? shape[shape.length - 1] : total;
        long rows = total / Math.max(1, cols);
        int levels = (1 << bits) - 1;

        long numGroupsPerRow = (cols + groupSize - 1) / groupSize;
        long numGroups = rows * numGroupsPerRow;

        int[] q = new int[(int) total];
        float[] scales = new float[(int) numGroups];
        int[] zeros = new int[(int) numGroups];

        for (long r = 0; r < rows; r++) {
            for (long g = 0; g < numGroupsPerRow; g++) {
                long lo = g * groupSize;
                long hi = Math.min(cols, lo + groupSize);
                int groupIdx = (int) (r * numGroupsPerRow + g);
                if (hi <= lo) { scales[groupIdx] = 1f; continue; }

                float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
                for (long c = lo; c < hi; c++) {
                    float v = weight[(int) (r * cols + c)];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                float scale;
                int zp;
                if (symmetric) {
                    float absMax = Math.max(Math.abs(mn), Math.abs(mx));
                    scale = absMax / levels;
                    if (scale == 0) scale = 1e-8f;
                    zp = 0;
                } else {
                    float range = mx - mn;
                    scale = range / levels;
                    if (scale == 0) scale = 1e-8f;
                    zp = (int) Math.round(-mn / scale);
                    if (zp < 0) zp = 0;
                    if (zp > levels) zp = levels;
                }
                scales[groupIdx] = scale;
                zeros[groupIdx] = zp;

                for (long c = lo; c < hi; c++) {
                    float v = weight[(int) (r * cols + c)];
                    int qq = (int) Math.round(v / scale) + zp;
                    if (qq < 0) qq = 0;
                    if (qq > levels) qq = levels;
                    q[(int) (r * cols + c)] = qq;
                }
            }
        }

        byte[] packed = pack(q, bits);
        return new PackedTensor(packed, scales, zeros, bits, groupSize, symmetric, shape, numGroupsPerRow);
    }

    /**
     * 打包结果：位流 + 每组 scale / zero_point。
     */
    public static final class PackedTensor {
        public final byte[] data;
        public final float[] scales;
        public final int[] zeroPoints;
        public final int bits;
        public final int groupSize;
        public final boolean symmetric;
        public final long[] shape;
        public final long groupsPerRow;

        PackedTensor(byte[] data, float[] scales, int[] zeroPoints, int bits, int groupSize,
                     boolean symmetric, long[] shape, long groupsPerRow) {
            this.data = data;
            this.scales = scales;
            this.zeroPoints = zeroPoints;
            this.bits = bits;
            this.groupSize = groupSize;
            this.symmetric = symmetric;
            this.shape = shape.clone();
            this.groupsPerRow = groupsPerRow;
        }

        /** 反量化回 float 数组。 */
        public float[] dequantize() {
            long total = 1;
            for (long s : shape) total *= s;
            int[] q = unpack(data, (int) total, bits);
            float[] out = new float[(int) total];
            long cols = shape.length >= 2 ? shape[shape.length - 1] : total;
            long rows = total / Math.max(1, cols);
            int levels = (1 << bits) - 1;
            for (long r = 0; r < rows; r++) {
                for (long g = 0; g < groupsPerRow; g++) {
                    int gi = (int) (r * groupsPerRow + g);
                    float scale = scales[gi];
                    int zp = zeroPoints[gi];
                    long lo = g * groupSize;
                    long hi = Math.min(cols, lo + groupSize);
                    for (long c = lo; c < hi; c++) {
                        int idx = (int) (r * cols + c);
                        int qq = q[idx];
                        // affine 反量化；若 symmetric，zp 已在量化时折入
                        out[idx] = symmetric ? (qq * scale) : ((qq - zp) * scale);
                    }
                }
            }
            return out;
        }

        /** 打包后的有效位宽（考虑 scale/zp 开销）。 */
        public double effectiveBitsPerWeight() {
            long total = 1;
            for (long s : shape) total *= s;
            double bitsPerWeight = (double) (data.length * 8) / total;
            double overhead = (double) (scales.length * 16 + zeroPoints.length * 8) / total;
            return bitsPerWeight + overhead;
        }
    }

    /** float → little-endian f16 字节。 */
    public static byte[] floatToFp16Bytes(float[] values) {
        ByteBuffer bb = ByteBuffer.allocate(values.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) bb.putShort(fp16(v));
        return bb.array();
    }

    /** little-endian f16 字节 → float。 */
    public static float[] fp16BytesToFloat(byte[] data) {
        ByteBuffer bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        int n = data.length / 2;
        float[] out = new float[n];
        for (int i = 0; i < n; i++) out[i] = fp16(bb.getShort() & 0xffff);
        return out;
    }

    /** float → fp16 bit pattern。 */
    public static short fp16(float v) {
        int bits = Float.floatToIntBits(v);
        int s = (bits >>> 16) & 0x8000;
        int e = ((bits >>> 23) & 0xff) - 127 + 15;
        int f = bits & 0x7fffff;
        if (e <= 0) {
            if (e < -10) return (short) s;
            f = (f | 0x800000) >> (1 - e);
            return (short) (s | (f >> 13));
        } else if (e >= 31) {
            return (short) (s | 0x7c00);
        }
        return (short) (s | (e << 10) | (f >> 13));
    }

    /** fp16 bit pattern → float。 */
    public static float fp16(int h) {
        int s = (h >>> 15) & 1;
        int e = (h >>> 10) & 0x1f;
        int f = h & 0x3ff;
        int out;
        if (e == 0) {
            if (f == 0) {
                out = s << 31;
            } else {
                while ((f & 0x400) == 0) { f <<= 1; e--; }
                e++;
                f &= 0x3ff;
                out = (s << 31) | ((e + (127 - 15)) << 23) | (f << 13);
            }
        } else if (e == 31) {
            out = (s << 31) | 0x7f800000 | (f << 13);
        } else {
            out = (s << 31) | ((e + (127 - 15)) << 23) | (f << 13);
        }
        return Float.intBitsToFloat(out);
    }
}
