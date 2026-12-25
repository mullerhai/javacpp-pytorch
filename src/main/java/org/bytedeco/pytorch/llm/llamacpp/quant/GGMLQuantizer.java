/*
 * GGUF 量化器：把 float 权重真正量化成 GGML 量化格式（Q4_0 / Q8_0 / Q4_K / Q6_K）。
 *
 * <p><b>为什么这是唯一能真正提速的量化路径</b></p>
 *
 * <p>用户期望「int4 量化后 Qwen3-0.6B 能到 220~330 tok/s」。这个估算的前提是
 * <b>解码时每 token 要把整个权重读一遍</b>，所以权重字节数直接决定速度。
 * 本项目的 eager MPS 剖析结果证实了这个前提：</p>
 *
 * <pre>
 *   实测 decode:      38.57 tok/s (25.93 ms/tok)
 *   纯 matmul 带宽:   77.9 GB/s
 *   decode 隐含带宽:  54.0 GB/s  →  权重读取占 69%，非权重开销仅 31%
 * </pre>
 *
 * <p>也就是说 <b>69% 的时间花在读权重上</b>。把权重从 bf16（2 字节/元素）
 * 压到 Q4_0（0.5625 字节/元素）能省掉 ~72% 的带宽读取 → 理论上接近 3.6× 提速。</p>
 *
 * <p><b>但只有走 GGUF 量化张量才有效</b>：如果按现有
 * {@link org.bytedeco.pytorch.llm.quantization.QuantizedLinear} 的做法
 * 「先反量化成 float 再 matmul」，反量化本身要写回 float32，
 * 带宽反而变成 4 字节/元素 —— <b>比 bf16 还慢</b>。</p>
 *
 * <p>本类产出的是<b>真正的 GGML 量化字节流</b>（紧凑存储，无 float 中间态），
 * 配合 {@link org.bytedeco.pytorch.llm.llamacpp.quant.Dequantizer}
 * 或 fused dequant-matmul kernel 使用。</p>
 *
 * <p><b>实现对齐 llama.cpp</b>：块结构、缩放因子公式、舍入规则全部照
 * {@code ggml-quants.c} 写，保证与官方 llama.cpp 逐元素一致。</p>
 */
package org.bytedeco.pytorch.llm.llamacpp.quant;

import org.bytedeco.pytorch.data.gguf.GGUFConstants;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * GGML 量化器 —— float32 → GGML 量化格式。
 *
 * <p><b>支持的格式</b>：</p>
 * <ul>
 *   <li>{@code Q4_0}：每 32 元素一块，18 字节。0.5625 B/元素。
 *       权重最省，精度损失最大。适合「主打速度」的场景。</li>
 *   <li>{@code Q8_0}：每 32 元素一块，34 字节。1.0625 B/元素。
 *       几乎无损（相对 bf16），速度约为 bf16 的 2×。</li>
 *   <li>{@code Q4_K}：每 256 元素一块，144 字节。0.5625 B/元素。
 *       K-quant 的 4bit，比 Q4_0 精度好很多，同速度。</li>
 *   <li>{@code Q6_K}：每 256 元素一块，210 字节。0.82 B/元素。
 *       6bit，精度接近 Q8_0，速度约 bf16 的 2.4×。</li>
 * </ul>
 */
public final class GGMLQuantizer {

    public static final int QK4_0 = 32;
    public static final int QK8_0 = 32;
    public static final int QK_K = 256;

    private GGMLQuantizer() {}

    // ==================================================================
    // 分派
    // ==================================================================

    /**
     * 把 float32 数组量化成 GGML 量化字节流。
     *
     * @param data      float32 权重（行主序）
     * @param ggmlType  GGML 类型 id
     * @return 小端字节数组
     */
    public static byte[] quantize(float[] data, int ggmlType) {
        switch (ggmlType) {
            case GGUFConstants.GGML_TYPE_Q4_0: return quantizeQ4_0(data);
            case GGUFConstants.GGML_TYPE_Q8_0: return quantizeQ8_0(data);
            case GGUFConstants.GGML_TYPE_Q4_K: return quantizeQ4_K(data);
            case GGUFConstants.GGML_TYPE_Q6_K: return quantizeQ6_K(data);
            default:
                throw new UnsupportedOperationException(
                        "尚未实现的量化格式: ggmlType=" + ggmlType);
        }
    }

    /** 该量化类型下，每元素占多少字节（用于算权重总体积）。 */
    public static double bytesPerElement(int ggmlType) {
        switch (ggmlType) {
            case GGUFConstants.GGML_TYPE_F32:  return 4.0;
            case GGUFConstants.GGML_TYPE_F16:
            case GGUFConstants.GGML_TYPE_BF16: return 2.0;
            case GGUFConstants.GGML_TYPE_Q4_0:
            case GGUFConstants.GGML_TYPE_Q4_K: return 0.5625;
            case GGUFConstants.GGML_TYPE_Q6_K: return 0.8203125;
            case GGUFConstants.GGML_TYPE_Q8_0: return 1.0625;
            default: return 0;
        }
    }

    // ==================================================================
    // Q4_0  ——  32 元素 / 块，18 字节
    // ==================================================================
    // 布局（对齐 ggml block_q4_0）：
    //   ggml_half d;        // fp16 缩放因子
    //   uint8_t qs[QK4_0/2]; // 16 字节，每字节 2 个 4bit 量化值
    //
    // 反量化： x = (q - 8) * d
    // 量化：  找到 amax，d = amax / -8，q = round(x/d) + 8

    public static byte[] quantizeQ4_0(float[] data) {
        int n = data.length;
        int nBlocks = (n + QK4_0 - 1) / QK4_0;
        ByteBuffer bb = ByteBuffer.allocate(nBlocks * 18).order(ByteOrder.LITTLE_ENDIAN);

        for (int b = 0; b < nBlocks; b++) {
            int off = b * QK4_0;
            int cnt = Math.min(QK4_0, n - off);

            // ---- 求 amax（只统计非零方向）----
            float amax = 0f, max = 0f;
            for (int i = 0; i < cnt; i++) {
                float v = data[off + i];
                if (Math.abs(v) > amax) { amax = Math.abs(v); max = v; }
            }
            if (amax == 0f) {
                // 全零块：d=0，qs 全 8
                bb.putShort((short) 0);
                for (int i = 0; i < 16; i++) bb.put((byte) 0x88);
                continue;
            }

            float d = max / -8f;
            float id = d != 0f ? 1f / d : 0f;

            bb.putShort(floatToHalf(d));

            // upstream quantize_row_q4_0_ref: qs[j] low nibble = elem j, high nibble = elem j+16
            for (int i = 0; i < 16; i++) {
                int x0 = (i < cnt) ? quantizeNibble(data[off + i], id) : 8;
                int x1 = (i + 16 < cnt) ? quantizeNibble(data[off + i + 16], id) : 8;
                bb.put((byte) ((x0 & 0x0F) | ((x1 & 0x0F) << 4)));
            }
        }
        return bb.array();
    }

    private static int quantizeNibble(float x, float id) {
        // upstream quantize_row_q4_0_ref: MIN(15, (int8_t)(x*id + 8.5f)) — cast truncates toward zero
        int q = (int) (x * id + 8.5f);
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        return q;
    }

    // ==================================================================
    // Q8_0  ——  32 元素 / 块，34 字节
    // ==================================================================
    // 布局（对齐 ggml block_q8_0）：
    //   ggml_half d;
    //   int8_t qs[QK8_0];
    //
    // 反量化： x = q * d
    // 量化：  d = amax / 127，q = round(x / d)

    public static byte[] quantizeQ8_0(float[] data) {
        int n = data.length;
        int nBlocks = (n + QK8_0 - 1) / QK8_0;
        ByteBuffer bb = ByteBuffer.allocate(nBlocks * 34).order(ByteOrder.LITTLE_ENDIAN);

        for (int b = 0; b < nBlocks; b++) {
            int off = b * QK8_0;
            int cnt = Math.min(QK8_0, n - off);

            float amax = 0f;
            for (int i = 0; i < cnt; i++) {
                float v = Math.abs(data[off + i]);
                if (v > amax) amax = v;
            }

            if (amax == 0f) {
                bb.putShort((short) 0);
                for (int i = 0; i < 32; i++) bb.put((byte) 0);
                continue;
            }

            float d = amax / 127f;
            float id = 1f / d;
            bb.putShort(floatToHalf(d));
            for (int i = 0; i < 32; i++) {
                int q = (i < cnt) ? roundf(data[off + i] * id) : 0;
                if (q < -128) q = -128;
                if (q > 127) q = 127;
                bb.put((byte) q);
            }
        }
        return bb.array();
    }

    // ==================================================================
    // Q4_K  ——  256 元素 / 块，144 字节
    // ==================================================================
    // 布局（对齐 ggml block_q4_K）：
    //   uint8_t scales[QK_K/16];   // 12 字节：每组 32 元素的 6bit scale + min
    //   uint8_t qs[QK_K/2];        // 128 字节：4bit 量化值
    //   ggml_half d;              // fp16 超块缩放
    //   ggml_half dmin;           // fp16 超块最小值缩放
    //
    // 反量化（对齐 ggml dequantize_row_q4_K）：
    //   y = d * q + dmin * m
    //   其中 q 是 4bit 值（0..15），m 是同组的 4bit min 索引

    public static byte[] quantizeQ4_K(float[] data) {
        int n = data.length;
        int nBlocks = (n + QK_K - 1) / QK_K;
        ByteBuffer bb = ByteBuffer.allocate(nBlocks * 144).order(ByteOrder.LITTLE_ENDIAN);

        for (int b = 0; b < nBlocks; b++) {
            int off = b * QK_K;
            int cnt = Math.min(QK_K, n - off);
            // partial tail block: missing elements treated as 0 (upstream requires k % QK_K == 0)
            float[] blk = new float[QK_K];
            System.arraycopy(data, off, blk, 0, cnt);

            int[] L = new int[QK_K];
            int[] Laux = new int[32];
            float[] weights = new float[32];
            float[] mins = new float[8];
            float[] scalesF = new float[8];
            float maxScale = 0f, maxMin = 0f;
            for (int j = 0; j < 8; j++) {
                float sumX2 = 0f;
                for (int l = 0; l < 32; l++) sumX2 += blk[32 * j + l] * blk[32 * j + l];
                float avX = (float) Math.sqrt(sumX2 / 32);
                for (int l = 0; l < 32; l++) weights[l] = avX + Math.abs(blk[32 * j + l]);
                float[] minF = new float[1];
                scalesF[j] = makeQkx2Quants(blk, 32 * j, 32, 15, weights, 0, L, 32 * j, Laux,
                        minF, -1.f, 0.1f, 20);
                mins[j] = minF[0];
                if (scalesF[j] > maxScale) maxScale = scalesF[j];
                if (mins[j] > maxMin) maxMin = mins[j];
            }
            float invScale = maxScale > 0 ? 63.f / maxScale : 0f;
            float invMin = maxMin > 0 ? 63.f / maxMin : 0f;
            byte[] scales = new byte[12];
            for (int j = 0; j < 8; j++) {
                int ls = Math.min(63, nearestInt(invScale * scalesF[j]));
                int lm = Math.min(63, nearestInt(invMin * mins[j]));
                if (j < 4) {
                    scales[j] = (byte) ls;
                    scales[j + 4] = (byte) lm;
                } else {
                    scales[j + 4] = (byte) ((ls & 0xF) | ((lm & 0xF) << 4));
                    scales[j - 4] = (byte) ((scales[j - 4] & 0xFF) | ((ls >> 4) << 6));
                    scales[j] = (byte) ((scales[j] & 0xFF) | ((lm >> 4) << 6));
                }
            }
            float dSuper = maxScale / 63.f;
            float dminSuper = maxMin / 63.f;

            // upstream requantize with decoded scales; d==0 groups keep make_qkx2 L
            float dDec = halfToFloat(floatToHalf(dSuper));
            float dminDec = halfToFloat(floatToHalf(dminSuper));
            for (int j = 0; j < 8; j++) {
                int[] dm = getScaleMinK4(scales, j);
                float d = dDec * dm[0];
                if (d == 0f) continue;
                float dmv = dminDec * dm[1];
                for (int ii = 0; ii < 32; ii++) {
                    int l = nearestInt((blk[32 * j + ii] + dmv) / d);
                    L[32 * j + ii] = Math.max(0, Math.min(15, l));
                }
            }
            byte[] qs = new byte[128];
            for (int j = 0; j < QK_K; j += 64) {
                for (int l = 0; l < 32; l++) qs[j / 2 + l] = (byte) (L[j + l] | (L[j + l + 32] << 4));
            }
            // upstream block_q4_K field order: d, dmin, scales[12], qs[128]
            bb.putShort(floatToHalf(dSuper));
            bb.putShort(floatToHalf(dminSuper));
            bb.put(scales);
            bb.put(qs);
        }
        return bb.array();
    }

    // ==================================================================
    // Q6_K  ——  256 元素 / 块，210 字节
    // ==================================================================
    // 布局（对齐 ggml block_q6_K）：
    //   uint8_t ql[QK_K/2];      // 128 字节：4bit 高位
    //   uint8_t qh[QK_K/4];      // 64 字节：2bit 高位
    //   int8_t  scales[QK_K/16]; // 16 字节：每 16 元素一个 scale
    //   ggml_half d;             // fp16 超块缩放

    public static byte[] quantizeQ6_K(float[] data) {
        int n = data.length;
        int nBlocks = (n + QK_K - 1) / QK_K;
        ByteBuffer bb = ByteBuffer.allocate(nBlocks * 210).order(ByteOrder.LITTLE_ENDIAN);

        for (int b = 0; b < nBlocks; b++) {
            int off = b * QK_K;
            int cnt = Math.min(QK_K, n - off);
            float[] blk = new float[QK_K];
            System.arraycopy(data, off, blk, 0, cnt);

            int[] L = new int[QK_K]; // make_qx_quants stores l+nmax
            float[] scalesF = new float[16];
            float maxScale = 0f, maxAbsScale = 0f;
            for (int ib = 0; ib < 16; ib++) {
                float scale = makeQxQuants(blk, 16 * ib, 16, 32, L, 16 * ib);
                scalesF[ib] = scale;
                float absScale = Math.abs(scale);
                if (absScale > maxAbsScale) {
                    maxAbsScale = absScale;
                    maxScale = scale;
                }
            }
            if (maxAbsScale < GROUP_MAX_EPS) {
                // upstream: memset block 0, d = 0
                bb.put(new byte[210]);
                continue;
            }
            float iscale = -128.f / maxScale;
            float dSuper = 1f / iscale;
            byte[] sc = new byte[16];
            for (int ib = 0; ib < 16; ib++) {
                sc[ib] = (byte) Math.min(127, nearestInt(iscale * scalesF[ib]));
            }
            float dDec = halfToFloat(floatToHalf(dSuper));
            for (int j = 0; j < 16; j++) {
                float d = dDec * sc[j]; // signed int8 scale
                if (d == 0f) continue;
                for (int ii = 0; ii < 16; ii++) {
                    int l = nearestInt(blk[16 * j + ii] / d);
                    l = Math.max(-32, Math.min(31, l));
                    L[16 * j + ii] = l + 32;
                }
            }
            byte[] ql = new byte[128];
            byte[] qh = new byte[64];
            for (int j = 0; j < QK_K; j += 128) {
                for (int l = 0; l < 32; l++) {
                    int q1 = L[j + l] & 0xF, q2 = L[j + l + 32] & 0xF;
                    int q3 = L[j + l + 64] & 0xF, q4 = L[j + l + 96] & 0xF;
                    ql[j / 2 + l] = (byte) (q1 | (q3 << 4));
                    ql[j / 2 + l + 32] = (byte) (q2 | (q4 << 4));
                    qh[j / 4 + l] = (byte) ((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2)
                            | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
                }
            }
            // upstream block_q6_K field order: ql[128], qh[64], scales[16] (int8), d
            bb.put(ql);
            bb.put(qh);
            bb.put(sc);
            bb.putShort(floatToHalf(dSuper));
        }
        return bb.array();
    }

    // ==================================================================
    // 上游 ggml-quants.c 辅助（逐行移植：nearest_int / make_qx_quants /
    // make_qkx2_quants），保证与 llama.cpp 参考量化逐元素一致。
    // ==================================================================

    private static final float GROUP_MAX_EPS = 1e-15f;

    /** upstream nearest_int: float->int round-half-to-even (magic-number trick 理论等价). */
    static int nearestInt(float f) {
        return (int) Math.rint(f);
    }

    /** C roundf: half away from zero. */
    static int roundf(float f) {
        return f >= 0 ? (int) Math.floor(f + 0.5f) : -(int) Math.floor(-f + 0.5f);
    }

    /**
     * make_qx_quants(n, nmax, x, L, rmse_type=1, qw=null)：
     * L[i] 存 l+nmax（0..2*nmax-1）；返回 scale。含 is=-9..9 的 RMSE 搜索。
     */
    static float makeQxQuants(float[] x, int off, int n, int nmax, int[] L, int lOff) {
        float max = 0f, amax = 0f;
        for (int i = 0; i < n; i++) {
            float ax = Math.abs(x[off + i]);
            if (ax > amax) { amax = ax; max = x[off + i]; }
        }
        if (amax < GROUP_MAX_EPS) {
            for (int i = 0; i < n; i++) L[lOff + i] = 0;
            return 0f;
        }
        float iscale = -nmax / max;
        float sumlx = 0f, suml2 = 0f;
        for (int i = 0; i < n; i++) {
            int l = nearestInt(iscale * x[off + i]);
            l = Math.max(-nmax, Math.min(nmax - 1, l));
            L[lOff + i] = l + nmax;
            float w = x[off + i] * x[off + i]; // rmse_type==1, qw==null
            sumlx += w * x[off + i] * l;
            suml2 += w * l * l;
        }
        float scale = suml2 != 0f ? sumlx / suml2 : 0f;
        float best = scale * sumlx;
        for (int is = -9; is <= 9; is++) {
            if (is == 0) continue;
            iscale = -(nmax + 0.1f * is) / max;
            sumlx = 0f; suml2 = 0f;
            for (int i = 0; i < n; i++) {
                int l = nearestInt(iscale * x[off + i]);
                l = Math.max(-nmax, Math.min(nmax - 1, l));
                float w = x[off + i] * x[off + i];
                sumlx += w * x[off + i] * l;
                suml2 += w * l * l;
            }
            if (suml2 > 0 && sumlx * sumlx > best * suml2) {
                for (int i = 0; i < n; i++) {
                    int l = nearestInt(iscale * x[off + i]);
                    L[lOff + i] = nmax + Math.max(-nmax, Math.min(nmax - 1, l));
                }
                scale = sumlx / suml2;
                best = scale * sumlx;
            }
        }
        return scale;
    }

    /**
     * make_qkx2_quants(n, nmax, x, weights, L, the_min, Laux,
     *                  rmin, rdelta, nstep, use_mad=false)：
     * the_min 返回值经 minOut[0] 给出（= -min >= 0）。
     */
    static float makeQkx2Quants(float[] x, int off, int n, int nmax, float[] weights, int wOff,
                                int[] L, int lOff, int[] Laux, float[] minOut,
                                float rmin, float rdelta, int nstep) {
        float min = x[off], max = x[off];
        float sumW = weights[wOff];
        float sumX = sumW * x[off];
        for (int i = 1; i < n; i++) {
            float v = x[off + i];
            if (v < min) min = v;
            if (v > max) max = v;
            float w = weights[wOff + i];
            sumW += w;
            sumX += w * v;
        }
        if (min > 0) min = 0f;
        if (max == min) {
            for (int i = 0; i < n; i++) L[lOff + i] = 0;
            minOut[0] = -min;
            return 0f;
        }
        float iscale = nmax / (max - min);
        float scale = 1f / iscale;
        float bestError = 0f;
        for (int i = 0; i < n; i++) {
            int l = nearestInt(iscale * (x[off + i] - min));
            L[lOff + i] = Math.max(0, Math.min(nmax, l));
            float diff = scale * L[lOff + i] + min - x[off + i];
            diff = diff * diff; // use_mad == false
            bestError += weights[wOff + i] * diff;
        }
        if (nstep < 1) {
            minOut[0] = -min;
            return scale;
        }
        for (int is = 0; is <= nstep; is++) {
            iscale = (rmin + rdelta * is + nmax) / (max - min);
            float sumL = 0f, sumL2 = 0f, sumXl = 0f;
            for (int i = 0; i < n; i++) {
                int l = nearestInt(iscale * (x[off + i] - min));
                l = Math.max(0, Math.min(nmax, l));
                Laux[i] = l;
                float w = weights[wOff + i];
                sumL += w * l;
                sumL2 += w * l * l;
                sumXl += w * l * x[off + i];
            }
            float D = sumW * sumL2 - sumL * sumL;
            if (D > 0) {
                float thisScale = (sumW * sumXl - sumX * sumL) / D;
                float thisMin = (sumL2 * sumX - sumL * sumXl) / D;
                if (thisMin > 0) {
                    thisMin = 0f;
                    thisScale = sumXl / sumL2;
                }
                float curError = 0f;
                for (int i = 0; i < n; i++) {
                    float diff = thisScale * Laux[i] + thisMin - x[off + i];
                    diff = diff * diff; // use_mad == false
                    curError += weights[wOff + i] * diff;
                }
                if (curError < bestError) {
                    for (int i = 0; i < n; i++) L[lOff + i] = Laux[i];
                    bestError = curError;
                    scale = thisScale;
                    min = thisMin;
                }
            }
        }
        minOut[0] = -min;
        return scale;
    }

    /** get_scale_min_k4：从已打包的 12 字节 scales 解出第 j 组的 6bit (d, m)。 */
    static int[] getScaleMinK4(byte[] scales, int j) {
        int d, m;
        if (j < 4) {
            d = scales[j] & 63;
            m = scales[j + 4] & 63;
        } else {
            d = (scales[j + 4] & 0xF) | (((scales[j - 4] & 0xFF) >> 6) << 4);
            m = ((scales[j + 4] & 0xFF) >> 4) | (((scales[j] & 0xFF) >> 6) << 4);
        }
        return new int[]{d & 63, m & 63};
    }

    // ==================================================================
    // fp16 辅助
    // ==================================================================

    /** float → IEEE754 half（round-to-nearest-even）。 */
    public static short floatToHalf(float f) {
        int bits = Float.floatToIntBits(f);
        int sign = (bits >>> 16) & 0x8000;
        int exp = (bits >>> 23) & 0xFF;
        int mant = bits & 0x7FFFFF;

        if (exp == 0xFF) {                       // Inf / NaN
            return (short) (sign | 0x7C00 | (mant != 0 ? 0x0200 : 0));
        }
        int newExp = exp - 127 + 15;
        if (newExp >= 0x1F) {                    // 溢出 → Inf
            return (short) (sign | 0x7C00);
        }
        if (newExp <= 0) {                       // 下溢 / 渐进下溢
            if (newExp < -10) return (short) sign;
            mant |= 0x800000;
            int shift = 14 - newExp;
            int round = 1 << (shift - 1);
            int half = (mant + round) >>> shift;
            return (short) (sign | half);
        }
        int halfMant = mant >>> 13;
        int rem = mant & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (halfMant & 1) != 0)) {
            halfMant++;
            if (halfMant == 0x400) {             // 进位到指数
                halfMant = 0;
                newExp++;
                if (newExp >= 0x1F) return (short) (sign | 0x7C00);
            }
        }
        return (short) (sign | (newExp << 10) | halfMant);
    }

    /** IEEE754 half → float。 */
    public static float halfToFloat(short h) {
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x03FF;

        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(sign);
            // 次正规数: value = mant/1024 * 2^-14 = mant * 2^-24
            // (旧实现漏了 2^-14 因子, 解码值偏大 16384 倍 -> Q6_K 小尺度块全归零)
            float f = (float) mant * 0x1.0p-24f;
            return sign != 0 ? -f : f;
        }
        if (exp == 0x1F) {
            return Float.intBitsToFloat(sign | 0x7F800000 | (mant << 13));
        }
        return Float.intBitsToFloat(sign | ((exp - 15 + 127) << 23) | (mant << 13));
    }
}
