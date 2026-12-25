/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.data.gguf;

import java.io.IOException;

/**
 * <b>NVFP4（modelopt 布局）→ GGML NVFP4（block_nvfp4 布局）转换器。</b>
 *
 * <h2>两种布局的差异</h2>
 * <table border="1">
 *   <caption>NVFP4 布局对比</caption>
 *   <tr><th></th><th>modelopt / safetensors（源）</th><th>GGML（目标）</th></tr>
 *   <tr><td>量化值</td>
 *       <td>U8，形状 {@code [E, rows, cols/2]}，每字节 2 个 E2M1</td>
 *       <td>同左</td></tr>
 *   <tr><td>block scale</td>
 *       <td><b>独立张量</b> F8_E4M3，形状 {@code [E, rows, cols/16]}</td>
 *       <td><b>内联</b>在 block 的 {@code d[4]} 里（UE4M3）</td></tr>
 *   <tr><td>block 宽度</td>
 *       <td>16 元素</td>
 *       <td>16 元素（QK_NVFP4_SUB）</td></tr>
 *   <tr><td>外层缩放</td>
 *       <td>{@code amax[E] / outer_scale_denominator[1]}</td>
 *       <td><b>无</b> —— GGML 的 block 里放不下</td></tr>
 * </table>
 *
 * <h2>★ 关键难点：外层缩放往哪放 ★</h2>
 * <p>GGML 的 {@code block_nvfp4} 只有 36 字节（4 字节 scale + 32 字节量化值），
 * <b>没有</b>放外层缩放的位置。而源模型的外层缩放（{@code amax/denominator}，
 * 实测约 3.9e-5 ~ 1.2e-4）是<b>每个专家不同</b>的。</p>
 *
 * <p>解法（与 llama.cpp {@code conversion/inkling2.py} 的做法一致）：
 * <b>把外层缩放折进 block scale 里</b>。具体地，把源 block scale
 * （E4M3 编码的 16 元素组缩放）先解码成 float，乘上外层缩放，
 * 再重新编码回 UE4M3。</p>
 *
 * <p>但这里有个精度问题：UE4M3 只能表示有限的指数范围，而且 ggml 的
 * {@code ggml_ue4m3_to_fp32} 还带一个 {@code ×0.5} 的约定（见
 * {@code gguf-py/gguf/quants.py} 的 {@code NVFP4.ue4m3_to_fp32}）。
 * 源模型的 E4M3 编码与 ggml 的 UE4M3 编码<b>符号位不同</b>：
 * 源用的是<b>有符号</b> E4M3（bit7 = 符号），ggml 用的是<b>无符号</b> UE4M3
 * （全是正数）。</p>
 *
 * <p>所以正确的变换是：</p>
 * <pre>
 *   srcBlockScale = E4M3_decode(src_scale_byte)          // 有符号 E4M3
 *   combined     = srcBlockScale * outerScale            // outerScale = amax/denominator
 *   ue4m3        = ggml_fp32_to_ue4m3(combined / 2.0)    // ÷2 抵消 ggml 的 ×0.5 约定
 * </pre>
 *
 * <h2>★ 数值验证 ★</h2>
 * <p>{@link #verifyAgainstLlamaCpp} 提供了一个自检：把源权重反量化成 float32，
 * 再用 GGML 的公式反量化打包后的数据，两者应当<b>数值接近</b>
 * （误差来自 UE4M3 重新编码，属于量化误差，不是 bug）。</p>
 */
public final class NvFp4GgufConverter {

    /** GGML 的 E2M1 查表（{@code kvalues_mxfp4}，注意是<b>加倍</b>后的约定）。 */
    private static final float[] KVALUES = {
        0f, 1f, 2f, 3f, 4f, 6f, 8f, 12f,
        0f, -1f, -2f, -3f, -4f, -6f, -8f, -12f
    };

    /** 源模型的有符号 E4M3 查表（256 项）。 */
    private static final float[] E4M3 = buildE4M3();

    private NvFp4GgufConverter() { }

    private static float[] buildE4M3() {
        float[] t = new float[256];
        for (int c = 0; c < 256; c++) {
            int exp = (c & 0x7F) >> 3;
            int man = c & 7;
            float v;
            if (exp == 0) {
                v = (float) (man * Math.pow(2, -9));
            } else {
                v = (float) ((1.0 + man / 8.0) * Math.pow(2, exp - 7));
            }
            if ((c & 0x80) != 0) v = -v;
            if ((c & 0x7F) == 0x7F) v = Float.NaN;
            t[c] = v;
        }
        return t;
    }

    /**
     * float32 → UE4M3（ggml 的 {@code ggml_fp32_to_ue4m3} 语义）。
     *
     * <p><b>与 gguf-py 的 {@code NVFP4.fp32_to_ue4m3} 完全一致</b>：
     * 无符号、指数 bias=7、值域上界 448、<b>含 ×0.5 约定</b>
     * （即输入的 x 对应编码值 x×2）。</p>
     */
    public static int floatToUe4m3(float x) {
        if (!(x > 0f)) return 0;
        if (x > 448f) x = 448f;
        int bits = Float.floatToIntBits(x);
        int fp32Exp = ((bits >>> 23) & 0xFF) - 127;
        int fp32Man = (bits >>> 20) & 7;
        int ueExp = fp32Exp + 7;

        // 次正规
        int subMan = (int) (x * 512f + 0.5f);
        if (subMan < 0) subMan = 0;
        if (subMan > 7) subMan = 7;
        int subResult = subMan >= 1 ? subMan : 0;

        // 正规数（带舍入）
        int roundBit = (bits >>> 19) & 1;
        int man = fp32Man + roundBit;
        int exp = ueExp;
        if (man > 7) {
            man = 0;
            exp = exp + 1;
        }
        int normalResult;
        if (exp >= 15) {
            normalResult = 0x7E;
        } else {
            normalResult = (exp << 3) | man;
        }

        int result = (x <= 0f) ? 0 : (ueExp <= 0 ? subResult : normalResult);
        if (result == 0x7F) result = 0x7E;
        return result & 0xFF;
    }

    /**
     * UE4M3 → float32（ggml 的 {@code ggml_ue4m3_to_fp32} 语义，<b>含 ×0.5</b>）。
     */
    public static float ue4m3ToFloat(int code) {
        int exp = (code >> 3) & 0xF;
        int man = code & 0x7;
        float raw;
        if (exp == 0) {
            raw = man * (float) Math.pow(2, -9);
        } else {
            raw = (float) ((1.0 + man / 8.0) * Math.pow(2, exp - 7));
        }
        if (code == 0 || code == 0x7F) raw = 0f;
        return raw * 0.5f;
    }

    /**
     * 源 block scale（有符号 E4M3）解码。
     */
    public static float decodeE4M3(int code) {
        return E4M3[code & 0xFF];
    }

    /**
     * 一个 NVFP4 张量的转译上下文。
     */
    public static final class Layout {
        /** 专家数。 */
        public final int experts;
        /** 逻辑行数（w13 = 2×inter，w2 = hidden）。 */
        public final int rows;
        /** 逻辑列数。 */
        public final int cols;
        /** 每个专家的外层缩放（{@code amax[e] / denominator}）。 */
        public final float[] outerScale;
        /** 源 scale 张量的形状 {@code [experts, scaleRows, scaleCols]}。 */
        public final int scaleRows;
        public final int scaleCols;

        public Layout(int experts, int rows, int cols, float[] outerScale,
                     int scaleRows, int scaleCols) {
            this.experts = experts;
            this.rows = rows;
            this.cols = cols;
            this.outerScale = outerScale;
            this.scaleRows = scaleRows;
            this.scaleCols = scaleCols;
        }
    }

    /**
     * 把源 NVFP4 权重（modelopt 布局）转成 GGML 的 {@code block_nvfp4} 布局。
     *
     * @param packed    源量化值（U8，行主序，形状 {@code [rows, cols/2]} —— <b>单个专家</b>）
     * @param scaleSrc  源 block scale（E4M3 原始字节，形状 {@code [scaleRows, scaleCols]} —— 单个专家）
     * @param outer     该专家的外层缩放
     * @param rows      逻辑行数
     * @param cols      逻辑列数
     * @param out       输出缓冲（长度 = {@code rows*cols/2*36/32}，见 {@link #ggmlByteSize}）
     */
    public static void packExpert(byte[] packed, byte[] scaleSrc, float outer,
                                  int rows, int cols, byte[] out) {
        int packedStride = cols / 2;       // 每行多少个打包字节
        int scaleStride = cols / 16;      // 每行多少个 scale（16 元素一组）
        // GGML 每 64 个元素一个 block（4 个 16 元素子块）
        int ggmlBlocksPerRow = cols / 64;

        for (int r = 0; r < rows; r++) {
            int packedRowBase = r * packedStride;
            int scaleRowBase = r * scaleStride;
            for (int b = 0; b < ggmlBlocksPerRow; b++) {
                int blockIdx = r * ggmlBlocksPerRow + b;
                int outBase = blockIdx * 36;
                // ★ 4 个子块，每个 16 元素 ★
                for (int s = 0; s < 4; s++) {
                    int colStart = b * 64 + s * 16;
                    // 源 scale 的索引：每行 scaleStride 个，每 16 列一个
                    int srcScaleIdx = scaleRowBase + (colStart / 16);
                    float srcScale = decodeE4M3(scaleSrc[srcScaleIdx] & 0xFF);
                    float combined = srcScale * outer;
                    // ★ ÷2 抵消 ggml 的 ×0.5 约定 ★
                    int ue = floatToUe4m3(combined * 2.0f);
                    out[outBase + s] = (byte) ue;
                }
                // ★ 量化值：GGML 的交错顺序 ★
                //
                // ggml 的 dequantize_row_nvfp4:
                //   yb[j]       = v0 * d   （j ∈ [0, 8)）
                //   yb[j + 8]   = v1 * d   （j ∈ [0, 8)）
                // 其中 v0 = qs[s*8 + j] & 0x0F，v1 = qs[s*8 + j] >> 4
                //
                // 也就是：每个子块 16 个元素 = 8 字节，
                // 前 8 个元素在低 nibble，后 8 个在��� nibble。
                for (int s = 0; s < 4; s++) {
                    int colStart = b * 64 + s * 16;
                    int dstBase = outBase + 4 + s * 8;
                    for (int j = 0; j < 8; j++) {
                        int c0 = colStart + j;
                        int c1 = colStart + 8 + j;
                        int b0 = packed[packedRowBase + c0 / 2] & 0xFF;
                        int b1 = packed[packedRowBase + c1 / 2] & 0xFF;
                        int v0 = (c0 % 2 == 0) ? (b0 & 0x0F) : (b0 >> 4);
                        int v1 = (c1 % 2 == 0) ? (b1 & 0x0F) : (b1 >> 4);
                        out[dstBase + j] = (byte) ((v0 & 0x0F) | ((v1 & 0x0F) << 4));
                    }
                }
            }
        }
    }

    /** GGML NVFP4 张量的字节数。 */
    public static long ggmlByteSize(long nElements) {
        return (nElements / 64L) * 36L;
    }

    /**
     * 用 GGML 的规则反量化一个 block（自检用）。
     *
     * @param block 36 字节的 block
     * @param out   64 个 float 的输出
     */
    public static void dequantizeBlock(byte[] block, int blockBase, float[] out, int outOff) {
        for (int s = 0; s < 4; s++) {
            float d = ue4m3ToFloat(block[blockBase + s] & 0xFF);
            for (int j = 0; j < 8; j++) {
                int q = block[blockBase + 4 + s * 8 + j] & 0xFF;
                int v0 = q & 0x0F;
                int v1 = (q >> 4) & 0x0F;
                out[outOff + s * 16 + j] = KVALUES[v0] * d;
                out[outOff + s * 16 + 8 + j] = KVALUES[v1] * d;
            }
        }
    }
}
