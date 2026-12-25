package org.bytedeco.pytorch.data.gguf;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * GGML 量化格式的反量化器。
 *
 * <p><b>为什么必须有</b>：现代开源大模型的官方 GGUF 绝大多数是量化版本
 * （Q4_K_M / Q5_K_M / Q6_K / Q8_0 …）。如果不实现反量化，
 * Java 侧读外部 GGUF 只能拿到「原始字节」，
 * 既无法推理，也无法与 python / ollama 对齐数值 —— 不满足工业级标准。</p>
 *
 * <p>本实现严格对齐 llama.cpp 的 {@code ggml-quants.c}：
 * 相同的块结构、相同的缩放因子计算式、相同的量化/反量化舍入。
 * 因此同一份 GGUF，Java 反量化出来的权重与 llama.cpp 应逐元素一致。</p>
 *
 * <p><b>支持的格式</b>：</p>
 * <ul>
 *   <li>legacy：Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0</li>
 *   <li>k-quant：Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K</li>
 * </ul>
 */
public final class GGMLQuant {

    private GGMLQuant() {}

    // =====================================================================
    // 块尺寸（每块的元素数）
    // =====================================================================
    private static final int QK4_0 = 32;
    private static final int QK4_1 = 32;
    private static final int QK5_0 = 32;
    private static final int QK5_1 = 32;
    private static final int QK8_0 = 32;
    private static final int QK_K  = 256;

    /** E2M1 值表（×2，上游 kvalues_fp4 / kvalues_mxfp4 共用）。 */
    private static final int[] KVALUES_FP4 = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    private static final int[] POW3 = {1, 3, 9, 27, 81, 243};

    // =====================================================================
    // 类型分派
    // =====================================================================

    /** 该量化类型下，每个块的字节数。 */
    public static long blockSize(int ggmlType) {
        // 上游 ggml.c traits：明文/FP8 的 blck_size=1、type_size=元素字节数；量化为块字节数。
        switch (ggmlType) {
            case GGUFConstants.GGML_TYPE_F32:
            case GGUFConstants.GGML_TYPE_I32: return 4L;
            case GGUFConstants.GGML_TYPE_F16:
            case GGUFConstants.GGML_TYPE_BF16:
            case GGUFConstants.GGML_TYPE_I16: return 2L;
            case GGUFConstants.GGML_TYPE_F64:
            case GGUFConstants.GGML_TYPE_I64: return 8L;
            case GGUFConstants.GGML_TYPE_I8:
            case GGUFConstants.GGML_TYPE_F8_E4M3:
            // 本地兼容类型（上游不存在）：1 字节/元素
            case GGUFConstants.GGML_TYPE_F8_E5M2: return 1L;
            case GGUFConstants.GGML_TYPE_Q4_0: return 18L;
            case GGUFConstants.GGML_TYPE_Q4_1: return 20L;
            case GGUFConstants.GGML_TYPE_Q5_0: return 22L;
            case GGUFConstants.GGML_TYPE_Q5_1: return 24L;
            case GGUFConstants.GGML_TYPE_Q8_0: return 34L;
            case GGUFConstants.GGML_TYPE_Q8_1: return 36L;
            case GGUFConstants.GGML_TYPE_Q2_0: return 18L;
            case GGUFConstants.GGML_TYPE_PTQ1_0: return 28L;
            case GGUFConstants.GGML_TYPE_Q2_K: return 84L;
            case GGUFConstants.GGML_TYPE_Q3_K: return 110L;
            case GGUFConstants.GGML_TYPE_Q4_K: return 144L;
            case GGUFConstants.GGML_TYPE_Q5_K: return 176L;
            case GGUFConstants.GGML_TYPE_Q6_K: return 210L;
            case GGUFConstants.GGML_TYPE_Q8_K: return 292L;
            case GGUFConstants.GGML_TYPE_IQ2_XXS: return 66L;
            case GGUFConstants.GGML_TYPE_IQ2_XS:  return 74L;
            case GGUFConstants.GGML_TYPE_IQ3_XXS: return 98L;
            case GGUFConstants.GGML_TYPE_IQ1_S:   return 50L;
            case GGUFConstants.GGML_TYPE_IQ4_NL:  return 18L;
            case GGUFConstants.GGML_TYPE_IQ3_S:   return 110L;
            case GGUFConstants.GGML_TYPE_IQ2_S:   return 82L;
            case GGUFConstants.GGML_TYPE_IQ4_XS:  return 136L;
            case GGUFConstants.GGML_TYPE_IQ1_M:   return 56L;
            case GGUFConstants.GGML_TYPE_TQ1_0: return 54L;
            case GGUFConstants.GGML_TYPE_TQ2_0: return 66L;
            case GGUFConstants.GGML_TYPE_MXFP4:  return 17L;
            case GGUFConstants.GGML_TYPE_NVFP4:  return 36L;
            case GGUFConstants.GGML_TYPE_Q1_0:   return 18L;
            default: return 0L;
        }
    }

    /** 该量化类型下的块元素数（K-quant 一律 256）。 */
    public static int blockElements(int ggmlType) {
        // 上游 blck_size：明文/FP8 为 1，量化为块元素数，已移除/未知为 0。
        switch (ggmlType) {
            case GGUFConstants.GGML_TYPE_F32:
            case GGUFConstants.GGML_TYPE_F16:
            case GGUFConstants.GGML_TYPE_BF16:
            case GGUFConstants.GGML_TYPE_F64:
            case GGUFConstants.GGML_TYPE_I8:
            case GGUFConstants.GGML_TYPE_I16:
            case GGUFConstants.GGML_TYPE_I32:
            case GGUFConstants.GGML_TYPE_I64:
            case GGUFConstants.GGML_TYPE_F8_E4M3:
            case GGUFConstants.GGML_TYPE_F8_E5M2: return 1;
            case GGUFConstants.GGML_TYPE_Q4_0:
            case GGUFConstants.GGML_TYPE_Q4_1:
            case GGUFConstants.GGML_TYPE_Q5_0:
            case GGUFConstants.GGML_TYPE_Q5_1:
            case GGUFConstants.GGML_TYPE_Q8_0:
            case GGUFConstants.GGML_TYPE_Q8_1: return 32;
            case GGUFConstants.GGML_TYPE_Q2_0: return 64;
            case GGUFConstants.GGML_TYPE_PTQ1_0: return 128;
            case GGUFConstants.GGML_TYPE_Q2_K:
            case GGUFConstants.GGML_TYPE_Q3_K:
            case GGUFConstants.GGML_TYPE_Q4_K:
            case GGUFConstants.GGML_TYPE_Q5_K:
            case GGUFConstants.GGML_TYPE_Q6_K:
            case GGUFConstants.GGML_TYPE_Q8_K: return 256;
            case GGUFConstants.GGML_TYPE_IQ2_XXS:
            case GGUFConstants.GGML_TYPE_IQ2_XS:
            case GGUFConstants.GGML_TYPE_IQ3_XXS:
            case GGUFConstants.GGML_TYPE_IQ1_S:
            case GGUFConstants.GGML_TYPE_IQ3_S:
            case GGUFConstants.GGML_TYPE_IQ2_S:
            case GGUFConstants.GGML_TYPE_IQ4_XS:
            case GGUFConstants.GGML_TYPE_IQ1_M:
            case GGUFConstants.GGML_TYPE_TQ1_0:
            case GGUFConstants.GGML_TYPE_TQ2_0: return 256;
            case GGUFConstants.GGML_TYPE_IQ4_NL: return 32;
            case GGUFConstants.GGML_TYPE_MXFP4:  return 32;
            case GGUFConstants.GGML_TYPE_NVFP4:  return 64;
            case GGUFConstants.GGML_TYPE_Q1_0:   return 128;
            default: return 0;
        }
    }

    /** 该类型是否需要反量化（true 表示已是明文数值）。 */
    public static boolean isPlain(int ggmlType) {
        switch (ggmlType) {
            case GGUFConstants.GGML_TYPE_F32:
            case GGUFConstants.GGML_TYPE_F16:
            case GGUFConstants.GGML_TYPE_BF16:
            case GGUFConstants.GGML_TYPE_F64:
            case GGUFConstants.GGML_TYPE_I8:
            case GGUFConstants.GGML_TYPE_I16:
            case GGUFConstants.GGML_TYPE_I32:
            case GGUFConstants.GGML_TYPE_I64: return true;
            case GGUFConstants.GGML_TYPE_F8_E4M3:
            case GGUFConstants.GGML_TYPE_F8_E5M2: return true; // FP8: 明文位模式, blck_size=1
            default: return false;
        }
    }

    /**
     * 反量化整块数据。
     *
     * @param buf      字节缓冲（小端），位置已在数据起点
     * @param ggmlType GGML 类型
     * @param nElements 总元素数（必须是块大小的整数倍）
     * @return 反量化后的 float 数组
     */
    public static float[] dequantize(ByteBuffer buf, int ggmlType, long nElements) {
        float[] out = new float[(int) nElements];
        int qk = blockElements(ggmlType);
        if (qk == 0) {
            throw new IllegalArgumentException("unsupported ggml type: " + ggmlType);
        }
        if (nElements < 0 || (nElements % qk) != 0) {
            throw new IllegalArgumentException("element count " + nElements
                    + " is not a multiple of block elements " + qk + " for type " + ggmlType);
        }
        if (nElements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("tensor too large to dequantize in one array: " + nElements);
        }
        long bs = blockSize(ggmlType);
        if (bs > 0 && buf.remaining() < (nElements / qk) * bs) {
            throw new IllegalArgumentException("buffer too small for type " + ggmlType
                    + ": need " + (nElements / qk) * bs + " bytes, have " + buf.remaining());
        }
        long nBlocks = nElements / qk;
        for (long b = 0; b < nBlocks; b++) {
            int off = (int) (b * qk);
            switch (ggmlType) {
                case GGUFConstants.GGML_TYPE_Q4_0: dequantQ4_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q4_1: dequantQ4_1(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q5_0: dequantQ5_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q5_1: dequantQ5_1(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q8_0: dequantQ8_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q8_1: dequantQ8_1(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q2_0: dequantQ2_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_PTQ1_0: dequantPTQ1_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_TQ1_0: dequantTQ1_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q2_K: dequantQ2_K(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q3_K: dequantQ3_K(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q4_K: dequantQ4_K(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q5_K: dequantQ5_K(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q6_K: dequantQ6_K(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q8_K: dequantQ8_K(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_TQ2_0: dequantTQ2_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_MXFP4: dequantMXFP4(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_NVFP4: dequantNVFP4(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_Q1_0:  dequantQ1_0(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_F8_E4M3: dequantF8_E4M3(buf, out, off); break;
                case GGUFConstants.GGML_TYPE_F8_E5M2: dequantF8_E5M2(buf, out, off); break;
                default:
                    throw new IllegalArgumentException("unsupported ggml type: " + ggmlType);
            }
        }
        return out;
    }

    // =====================================================================
    // legacy 量化
    // =====================================================================

    /** Q4_0: fp16 d + 16 个 int8 打包成 32 个 4bit。 */
    private static void dequantQ4_0(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        // 上游 dequantize_row_q4_0：低 nibble -> 前半 16 元素，高 nibble -> 后半 16 元素（非逐字节交错）
        for (int j = 0; j < QK4_0 / 2; j++) {
            int b = buf.get() & 0xff;
            out[off + j]          = ((b & 0x0F) - 8) * d;
            out[off + j + QK4_0 / 2] = ((b >> 4) - 8) * d;
        }
    }

    /** Q4_1: fp16 d + fp16 m + 16 个 int8 打包成 32 个 4bit。 */
    private static void dequantQ4_1(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        float m = halfToFloat(buf.getShort());
        for (int j = 0; j < QK4_1 / 2; j++) {
            int b = buf.get() & 0xff;
            out[off + j]          = (b & 0x0F) * d + m;
            out[off + j + QK4_1 / 2] = (b >> 4) * d + m;
        }
    }

    /** Q5_0: fp16 d + 4bit 高位掩码 + 16 个 int8 打包成 32 个 4bit。 */
    private static void dequantQ5_0(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        int qh = buf.getInt();
        // 上游：前半高位取 qh bit j，后半取 bit j+16（原文 ((qh>>(j+12))&0x10)）
        for (int j = 0; j < QK5_0 / 2; j++) {
            int b = buf.get() & 0xff;
            int x0 = ((b & 0x0F) | (((qh >> j) & 1) << 4)) - 16;
            int x1 = ((b >> 4)   | (((qh >> (j + QK5_0 / 2)) & 1) << 4)) - 16;
            out[off + j]            = x0 * d;
            out[off + j + QK5_0 / 2] = x1 * d;
        }
    }

    /** Q5_1: fp16 d + fp16 m + 4bit 高位掩码 + 16 个 int8 打包成 32 个 4bit。 */
    private static void dequantQ5_1(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        float m = halfToFloat(buf.getShort());
        int qh = buf.getInt();
        for (int j = 0; j < QK5_1 / 2; j++) {
            int b = buf.get() & 0xff;
            int x0 = (b & 0x0F) | (((qh >> j) & 1) << 4);
            int x1 = (b >> 4)   | (((qh >> (j + QK5_1 / 2)) & 1) << 4);
            out[off + j]            = x0 * d + m;
            out[off + j + QK5_1 / 2] = x1 * d + m;
        }
    }

    /** Q8_0: fp16 d + 32 个 int8。 */
    private static void dequantQ8_0(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        for (int j = 0; j < QK8_0; j++) {
            int q = buf.get() & 0xff;
            out[off + j] = d * ((byte) q);
        }
    }

    /** Q8_1: fp16 d + fp16 s（= d*sum(qs)，反量化不用）+ 32 个 int8。 */
    private static void dequantQ8_1(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        buf.getShort(); // s: 仅用于 matvec 求和，反量化逐元素不需要
        for (int j = 0; j < 32; j++) {
            out[off + j] = d * (buf.get());
        }
    }

    /** Q2_0: fp16 d + 16 字节，每字节 4 个 2bit 值（代码 - 1）* d。 */
    private static void dequantQ2_0(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        byte[] qs = new byte[16];
        buf.get(qs);
        for (int j = 0; j < 64; j++) {
            int q = ((qs[j / 4] & 0xff) >> ((j % 4) * 2)) & 0x03;
            out[off + j] = (q - 1) * d;
        }
    }

    // =====================================================================
    // K-quant
    // =====================================================================

    /**
     * Q2_K: 每块 256 元素（严格对齐 dequantize_row_q2_K）。
     * <pre>
     *   uint8_t scales[16]; uint8_t qs[64]; ggml_half d; ggml_half dmin;
     * </pre>
     * 每 128 元素分 4 组 × 2 个 16 元素子组，scale 低 4bit、min 高 4bit，
     * 2bit 量化值按平面 shift=0,2,4,6 取（不是逐字节顺序展开）。
     */
    private static void dequantQ2_K(ByteBuffer buf, float[] out, int off) {
        byte[] scales = new byte[QK_K / 16];
        buf.get(scales);
        byte[] qs = new byte[QK_K / 4];
        buf.get(qs);
        float d = halfToFloat(buf.getShort());
        float dmin = halfToFloat(buf.getShort());
        int y = off;
        int is = 0;
        int qBase = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int sc = scales[is++] & 0xff;
                float dl = d * (sc & 0x0F);
                float ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; l++) {
                    out[y++] = dl * (((qs[qBase + l] & 0xff) >> shift) & 0x03) - ml;
                }
                sc = scales[is++] & 0xff;
                dl = d * (sc & 0x0F);
                ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; l++) {
                    out[y++] = dl * (((qs[qBase + l + 16] & 0xff) >> shift) & 0x03) - ml;
                }
                shift += 2;
            }
            qBase += 32;
        }
    }

    /**
     * Q3_K: 每块 256 元素（严格对齐 dequantize_row_q3_K）。
     * <pre>
     *   uint8_t hmask[32]; uint8_t qs[64]; int8_t scales[12]; ggml_half d;
     * </pre>
     * 12 字节 scales 经 aux 掩码重排成 16 个有符号 8bit scale（减 32）；
     * 量化值 = 2bit 平面值 -（hmask 对应位为 0 时 4）；hmask 位在第二个
     * 128 元素段继续用高 4 位（m 持续左移、hm 不前进）。
     */
    private static void dequantQ3_K(ByteBuffer buf, float[] out, int off) {
        byte[] hm = new byte[QK_K / 8];
        buf.get(hm);
        byte[] qs = new byte[QK_K / 4];
        buf.get(qs);
        byte[] scRaw = new byte[12];
        buf.get(scRaw);
        float dAll = halfToFloat(buf.getShort());

        int[] aux = new int[4];
        for (int i = 0; i < 12; i++) aux[i / 4] |= (scRaw[i] & 0xff) << (8 * (i % 4));
        final int kmask1 = 0x03030303;
        final int kmask2 = 0x0f0f0f0f;
        int tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int[] scales = new int[16];
        for (int i = 0; i < 16; i++) {
            scales[i] = (byte) ((aux[i / 4] >> (8 * (i % 4))) & 0xff); // int8_t，有符号
        }

        int y = off;
        int is = 0;
        int m = 1;
        int qBase = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = dAll * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int q = ((qs[qBase + l] & 0xff) >> shift) & 0x03;
                    out[y++] = dl * (q - ((hm[l] & m) != 0 ? 0 : 4));
                }
                dl = dAll * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int q = ((qs[qBase + l + 16] & 0xff) >> shift) & 0x03;
                    out[y++] = dl * (q - ((hm[l + 16] & m) != 0 ? 0 : 4));
                }
                shift += 2;
                m <<= 1;
            }
            qBase += 32;
        }
    }

    /**
     * Q4_K: 每块 256 元素。
     *
     * <p>★ 块内字段顺序（llama.cpp {@code block_q4_K}）★：</p>
     * <pre>
     *   ggml_half d;            // 2 字节，在最前
     *   ggml_half dmin;         // 2 字节
     *   uint8_t scales[12];     // 12 字节
     *   uint8_t qs[QK_K/2];     // 128 字节
     * </pre>
     * <p>顺序写成「scales → qs → d → dmin」会读到完全错误的缩放因子，
     * 表现为反量化结果差几倍甚至出现 NaN。</p>
     */
    private static void dequantQ4_K(ByteBuffer buf, float[] out, int off) {
        float d    = halfToFloat(buf.getShort());
        float dmin = halfToFloat(buf.getShort());
        byte[] scRaw = new byte[12];
        buf.get(scRaw);
        // ★ 转成无符号：Java 的 byte 是有符号的 ★
        // sc 里的值常常 >= 0x80（如 255、235、190），若直接用 byte 做
        // `>> 6` 会被当成算术右移（补 1），得到 0xFF... 而不是 0x03，
        // 表现为部分分组的权重整体偏大 4 倍。
        int[] sc = new int[12];
        for (int i = 0; i < 12; i++) sc[i] = scRaw[i] & 0xff;
        byte[] qs = new byte[QK_K / 2];
        buf.get(qs);

        // ---- 6bit scale + min 解码 ----
        //
        // ★ 严格对齐 llama.cpp 的 get_scale_min_k4() ★
        //     if (j < 4) {
        //         d = q[j] & 63;   m = q[j + 4] & 63;
        //     } else {
        //         d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        //         m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
        //     }
        // 注意后半段取的是「高 2 位」（>> 6），不是「高 4 位」。
        // 取错会导致整块权重系统性偏差（实测偏差 4 倍）。
        // ---- 4bit 解包 ----
        //
        // ★ 布局严格对齐 llama.cpp 的 dequantize_row_q4_K ★
        //     for (l = 0; l < QK_K; l += 64) {
        //         get_scale_min_k4(is+0, ...) -> d1, m1
        //         get_scale_min_k4(is+1, ...) -> d2, m2
        //         for (l2 = 0; l2 < 32; ++l2) y[l2]    = d1 * (q[l2] & 0xF) - m1;
        //         for (l2 = 0; l2 < 32; ++l2) y[l2+32] = d2 * (q[l2] >> 4)  - m2;
        //         q += 32; is += 2;
        //     }
        //
        // 即：每 64 个元素为一组，<b>前 32 个取低 4bit、后 32 个取高 4bit</b>，
        // <b>不是</b>逐字节交错。交错解包会导致整块权重错位。
        for (int g = 0; g < 4; g++) {
            int d6a, m6a, d6b, m6b;
            int isIdx = g * 2;
            if (isIdx < 4) {
                d6a = sc[isIdx] & 0x3f;
                m6a = sc[4 + isIdx] & 0x3f;
                d6b = sc[isIdx + 1] & 0x3f;
                m6b = sc[4 + isIdx + 1] & 0x3f;
            } else {
                d6a = (sc[isIdx + 4] & 0x0f) | ((sc[isIdx - 4] >> 6) << 4);
                m6a = (sc[isIdx + 4] >> 4)     | ((sc[isIdx]     >> 6) << 4);
                d6b = (sc[isIdx + 5] & 0x0f) | ((sc[isIdx - 3] >> 6) << 4);
                m6b = (sc[isIdx + 5] >> 4)     | ((sc[isIdx + 1] >> 6) << 4);
            }
            float d1 = d * (d6a & 0x3f);
            float m1 = dmin * (m6a & 0x3f);
            float d2 = d * (d6b & 0x3f);
            float m2 = dmin * (m6b & 0x3f);

            int qBase = g * 32;          // 每组 32 字节 qs
            int yBase = g * 64;          // 每组 64 个输出元素
            for (int l = 0; l < 32; l++) {
                int b = qs[qBase + l] & 0xff;
                out[off + yBase + l]      = d1 * (b & 0x0f) - m1;
                out[off + yBase + 32 + l] = d2 * (b >> 4)   - m2;
            }
        }
    }

    /**
     * Q5_K: 每块 256 元素（严格对齐 dequantize_row_q5_K）。
     * <pre>
     *   ggml_half d; ggml_half dmin; uint8_t scales[12];
     *   uint8_t qh[32]; uint8_t qs[128];
     * </pre>
     * 高位掩码：每组 64 元素，前半取 qh[l] 的 u1 位、后半取 u2 位，
     * u1/u2 每组左移 2 位（1,2 → 4,8 → 16,32 → 64,128）。
     */
    private static void dequantQ5_K(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        float dmin = halfToFloat(buf.getShort());
        int[] sc = new int[12];
        for (int i = 0; i < 12; i++) sc[i] = buf.get() & 0xff;
        byte[] qh = new byte[QK_K / 8];
        buf.get(qh);
        byte[] qs = new byte[QK_K / 2];
        buf.get(qs);

        int u1 = 1, u2 = 2;
        for (int g = 0; g < 4; g++) {
            int isIdx = g * 2;
            int d6a, m6a, d6b, m6b;
            if (isIdx < 4) {
                d6a = sc[isIdx] & 0x3f;     m6a = sc[4 + isIdx] & 0x3f;
                d6b = sc[isIdx + 1] & 0x3f; m6b = sc[4 + isIdx + 1] & 0x3f;
            } else {
                d6a = (sc[isIdx + 4] & 0x0f) | ((sc[isIdx - 4] >> 6) << 4);
                m6a = (sc[isIdx + 4] >> 4)   | ((sc[isIdx] >> 6) << 4);
                d6b = (sc[isIdx + 5] & 0x0f) | ((sc[isIdx - 3] >> 6) << 4);
                m6b = (sc[isIdx + 5] >> 4)   | ((sc[isIdx + 1] >> 6) << 4);
            }
            float d1 = d * (d6a & 0x3f), m1 = dmin * (m6a & 0x3f);
            float d2 = d * (d6b & 0x3f), m2 = dmin * (m6b & 0x3f);
            int qBase = g * 32, yBase = g * 64;
            for (int l = 0; l < 32; l++) {
                int b = qs[qBase + l] & 0xff;
                int hv = qh[l] & 0xff; // 上游 qh 指针不前进，同一字节按 u1/u2 位在 4 组间复用
                out[off + yBase + l]      = d1 * ((b & 0x0f) + ((hv & u1) != 0 ? 16 : 0)) - m1;
                out[off + yBase + 32 + l] = d2 * ((b >> 4)   + ((hv & u2) != 0 ? 16 : 0)) - m2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    /**
     * Q6_K: 每块 256 元素（严格对齐 dequantize_row_q6_K）。
     * <pre>
     *   uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; ggml_half d;
     * </pre>
     * scales 是有符号 int8；每 128 元素产出顺序为 q1,q2,q3,q4 四段各 32。
     */
    private static void dequantQ6_K(ByteBuffer buf, float[] out, int off) {
        byte[] ql = new byte[QK_K / 2];
        buf.get(ql);
        byte[] qh = new byte[QK_K / 4];
        buf.get(qh);
        byte[] sc = new byte[QK_K / 16]; // 有符号，保持 byte 语义
        buf.get(sc);
        float d = halfToFloat(buf.getShort());

        int y = off;
        int qlBase = 0, qhBase = 0, scBase = 0;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int h = qh[qhBase + l] & 0xff;
                int q1 = ((ql[qlBase + l] & 0x0f) | (((h >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[qlBase + l + 32] & 0x0f) | (((h >> 2) & 3) << 4)) - 32;
                int q3 = (((ql[qlBase + l] & 0xff) >> 4) | (((h >> 4) & 3) << 4)) - 32; // byte 须先 &0xff，否则 >>4 符号扩展
                int q4 = (((ql[qlBase + l + 32] & 0xff) >> 4) | (((h >> 6) & 3) << 4)) - 32;
                out[y + l]       = d * sc[scBase + is + 0] * q1;
                out[y + l + 32]  = d * sc[scBase + is + 2] * q2;
                out[y + l + 64]  = d * sc[scBase + is + 4] * q3;
                out[y + l + 96]  = d * sc[scBase + is + 6] * q4;
            }
            y += 128; qlBase += 64; qhBase += 32; scBase += 8;
        }
    }

    /**
     * Q8_K: 每块 256 元素。
     * <pre>
     *   float d; int8_t qs[256]; int16_t bsums[16];
     * </pre>
     * ★ 必须跳过尾部 32 字节 bsums，否则下一块整体错位 32 字节 ★
     */
    private static void dequantQ8_K(ByteBuffer buf, float[] out, int off) {
        float d = buf.getFloat();
        for (int i = 0; i < QK_K; i++) {
            out[off + i] = d * buf.get();
        }
        for (int i = 0; i < QK_K / 16 * 2; i++) buf.get(); // bsums[16]，共 32 字节
    }

    // =====================================================================
    // 新一代格式：T-quant / micro-scaling / 1-bit
    // =====================================================================

    /**
     * TQ2_0: 每块 256 元素，三值量化 {-1, 0, +1}。
     * <pre>
     *   uint8_t qs[QK_K/4];  // 64 字节，每字节 4 个 2bit 三值
     *   ggml_half d;         // 缩放因子
     * </pre>
     * <p>三值编码：0 → -1，1 → 0，2 → +1（llama.cpp 的 ternary 约定）。</p>
     */
    private static void dequantTQ2_0(ByteBuffer buf, float[] out, int off) {
        byte[] qs = new byte[QK_K / 4];
        buf.get(qs);
        float d = halfToFloat(buf.getShort());
        // 上游 dequantize_row_tq2_0：按 32 字节一段、每段 4 个 2bit 平面顺序产出
        int y = off;
        for (int j = 0; j < QK_K / 4; j += 32) {
            for (int l = 0; l < 4; l++) {
                for (int m = 0; m < 32; m++) {
                    int q = (qs[j + m] >> (l * 2)) & 0x03;
                    out[y++] = (q - 1) * d;
                }
            }
        }
    }

    /** TQ1_0: 256 元素，qs[48] + qh[4] + half d；三 trit 打包（pow3）。 */
    private static void dequantTQ1_0(ByteBuffer buf, float[] out, int off) {
        byte[] qs = new byte[48];
        buf.get(qs);
        byte[] qh = new byte[4];
        buf.get(qh);
        float d = halfToFloat(buf.getShort());
        int y = off;
        for (int j = 0; j < 48 - 48 % 32; j += 32) {
            for (int n = 0; n < 5; n++) {
                for (int m = 0; m < 32; m++) {
                    int q = (qs[j + m] & 0xff) * POW3[n] & 0xff;
                    int xi = ((q * 3) >> 8);
                    out[y++] = (xi - 1) * d;
                }
            }
        }
        for (int j = 48 - 48 % 32; j < 48; j += 16) {
            for (int n = 0; n < 5; n++) {
                for (int m = 0; m < 16; m++) {
                    int q = (qs[j + m] & 0xff) * POW3[n] & 0xff;
                    int xi = ((q * 3) >> 8);
                    out[y++] = (xi - 1) * d;
                }
            }
        }
        for (int n = 0; n < 4; n++) {
            for (int j = 0; j < qh.length; j++) {
                int q = (qh[j] & 0xff) * POW3[n] & 0xff;
                int xi = ((q * 3) >> 8);
                out[y++] = (xi - 1) * d;
            }
        }
    }

    /** PTQ1_0: 128 元素，qs[24] + qh[2] + half d（块 28 字节）；阶段 16/8。 */
    private static void dequantPTQ1_0(ByteBuffer buf, float[] out, int off) {
        byte[] qs = new byte[24];
        buf.get(qs);
        byte[] qh = new byte[2];
        buf.get(qh);
        float d = halfToFloat(buf.getShort());
        int y = off;
        int[] stages = {32, 16, 8};
        int j = 0;
        for (int c : stages) {
            for (; j + c <= qs.length; j += c) {
                for (int n = 0; n < 5; n++) {
                    for (int m = 0; m < c; m++) {
                        int q = (qs[j + m] & 0xff) * POW3[n] & 0xff;
                        int xi = ((q * 3) >> 8);
                        out[y++] = (xi - 1) * d;
                    }
                }
            }
        }
        for (int n = 0; n < 4; n++) {
            for (int h = 0; h < qh.length; h++) {
                int q = (qh[h] & 0xff) * POW3[n] & 0xff;
                int xi = ((q * 3) >> 8);
                out[y++] = (xi - 1) * d;
            }
        }
    }

    /** 三值编码：0 → -1、1 → 0、2 → +1。 */
    private static float ternary(int code) {
        return code == 0 ? -1.0f : (code == 1 ? 0.0f : 1.0f);
    }

    /**
     * MXFP4: 每块 32 元素（严格对齐 dequantize_row_mxfp4）。
     * <pre>
     *   uint8_t e; uint8_t qs[16];
     * </pre>
     * 低 nibble -> 前 16 元素，高 nibble -> 后 16 元素；值取 kvalues_fp4 表。
     * E8M0（HALF 语义）：2^(e-128)（e=0 为 2^-128 次正规值，非 0；e=255 为 2^127）。
     */
    private static void dequantMXFP4(ByteBuffer buf, float[] out, int off) {
        int e = buf.get() & 0xff;
        float scale = e8m0ToFloat(e);
        for (int j = 0; j < 16; j++) {
            int b = buf.get() & 0xff;
            out[off + j]      = KVALUES_FP4[b & 0x0F] * scale;
            out[off + j + 16] = KVALUES_FP4[b >> 4] * scale;
        }
    }

    private static float e8m0ToFloat(int e) {
        // 上游 GGML_E8M0_TO_FP32_HALF：所有码值均为 2^(e-128)（e=0 是次正规 2^-128，非 0；255 为 2^127）
        return fp8Pow2(e - 128);
    }

    /**
     * NVFP4: 每块 64 元素（严格对齐 dequantize_row_nvfp4）。
     * <pre>
     *   uint8_t d[4]; uint8_t qs[32];
     * </pre>
     * 4 个 UE4M3 子块缩放各管 16 元素；子块内低 nibble -> 前 8、高 nibble -> 后 8。
     */
    private static void dequantNVFP4(ByteBuffer buf, float[] out, int off) {
        byte[] dRaw = new byte[4];
        buf.get(dRaw);
        byte[] qs = new byte[32];
        buf.get(qs);
        for (int s = 0; s < 4; s++) {
            float scale = ue4m3ToFloat(dRaw[s] & 0xff);
            int base = off + s * 16;
            for (int j = 0; j < 8; j++) {
                int b = qs[s * 8 + j] & 0xff;
                out[base + j]     = KVALUES_FP4[b & 0x0F] * scale;
                out[base + j + 8] = KVALUES_FP4[b >> 4] * scale;
            }
        }
    }

    /** UE4M3（无符号 E4M3，ggml_ue4m3_to_fp32 语义，含 ×0.5；码 0 与 0x7F 为 0）。 */
    private static float ue4m3ToFloat(int code) {
        int exp = (code >> 3) & 0x0F;
        int man = code & 0x07;
        float raw;
        if (code == 0 || code == 0x7F) {
            raw = 0.0f;
        } else if (exp == 0) {
            raw = man * (1.0f / 512.0f);
        } else {
            raw = (1.0f + man / 8.0f) * fp8Pow2(exp - 7);
        }
        return raw * 0.5f;
    }

    // =====================================================================
    // FP8 张量类型（GGML_TYPE_F8_E4M3 / GGML_TYPE_F8_E5M2）
    // =====================================================================

    /**
     * FP8 E4M3FN（1+4+3，bias 7）解码为 float。
     *
     * <p>与 torch 的 {@code torch.float8_e4m3fn} 位布局一致：
     * <ul>
     *   <li>{@code exp == 0} → 次正规：{@code (-1)^s * (man/8) * 2^-9}</li>
     *   <li>{@code exp == 0xF && man == 7} → NaN</li>
     *   <li>其余 → 正规：{@code (-1)^s * (1 + man/8) * 2^(exp-7)}</li>
     * </ul>
     * <p>E4M3FN <b>没有无穷大</b>：{@code exp == 0xF} 且 {@code man < 7} 时
     * 仍是正规数。</p>
     */
    public static float fp8E4M3fnToFloat(byte b) {
        int v = b & 0xff;
        int sign = (v & 0x80) != 0 ? -1 : 1;
        int exp = (v >> 3) & 0x0f;
        int man = v & 0x07;
        if (exp == 0x0f && man == 0x07) {
            return Float.NaN;
        }
        if (exp == 0) {
            // 次正规：man * 2^-9
            return sign * man * (1.0f / 512.0f);
        }
        return sign * (1.0f + man / 8.0f) * fp8Pow2(exp - 7);
    }

    /**
     * FP8 E5M2（1+5+2，bias 15）解码为 float。
     *
     * <p>与 torch 的 {@code torch.float8_e5m2} 位布局一致：
     * <ul>
     *   <li>{@code exp == 0} → 次正规：{@code (-1)^s * (man/4) * 2^-16}</li>
     *   <li>{@code exp == 0x1F && man == 0} → ±Inf</li>
     *   <li>{@code exp == 0x1F && man != 0} → NaN</li>
     *   <li>其余 → 正规：{@code (-1)^s * (1 + man/4) * 2^(exp-15)}</li>
     * </ul>
     */
    public static float fp8E5M2ToFloat(byte b) {
        int v = b & 0xff;
        int sign = (v & 0x80) != 0 ? -1 : 1;
        int exp = (v >> 2) & 0x1f;
        int man = v & 0x03;
        if (exp == 0x1f) {
            if (man == 0) {
                return sign * Float.POSITIVE_INFINITY;
            }
            return Float.NaN;
        }
        if (exp == 0) {
            // 次正规：man * 2^-16
            return sign * man * (1.0f / 65536.0f);
        }
        return sign * (1.0f + man / 4.0f) * fp8Pow2(exp - 15);
    }

    /** 2 的整数次幂（用查表避免 {@code Math.pow} 的精度与开销）。 */
    private static float fp8Pow2(int e) {
        if (e >= -126 && e <= 127) {
            return Float.intBitsToFloat((e + 127) << 23);
        }
        return (float) Math.pow(2.0, e);
    }

    /** FP8 E4M3 张量：连续 32 个 1 字节元素。 */
    private static void dequantF8_E4M3(ByteBuffer buf, float[] out, int off) {
        out[off] = fp8E4M3fnToFloat(buf.get());
    }

    /** FP8 E5M2 张量：连续 32 个 1 字节元素。 */
    private static void dequantF8_E5M2(ByteBuffer buf, float[] out, int off) {
        out[off] = fp8E5M2ToFloat(buf.get());
    }

    /**
     * Q1_0: 每块 128 元素，1-bit 符号量化。
     * <pre>
     *   ggml_half d;    // 2 字节，幅值
     *   uint8_t qs[16]; // 16 字节，每字节 8 个符号位（LSB 先出）
     * </pre>
     */
    private static void dequantQ1_0(ByteBuffer buf, float[] out, int off) {
        float d = halfToFloat(buf.getShort());
        byte[] qs = new byte[16];
        buf.get(qs);
        for (int i = 0; i < 16; i++) {
            int b = qs[i] & 0xff;
            for (int j = 0; j < 8; j++) {
                boolean positive = ((b >> j) & 1) != 0;
                out[off + i * 8 + j] = positive ? d : -d;
            }
        }
    }

    // =====================================================================
    // 工具
    // =====================================================================

    /** IEEE 754 half → float。 */
    public static float halfToFloat(short h) {
        int bits = h & 0xffff;
        int sign = (bits & 0x8000) << 16;
        int exp  = (bits >> 10) & 0x1f;
        int mant = bits & 0x3ff;
        int f;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                // subnormal
                int e = -1;
                int m = mant;
                do { m <<= 1; e++; } while ((m & 0x400) == 0);
                m &= 0x3ff;
                f = sign | ((127 - 15 - e) << 23) | (m << 13);
            }
        } else if (exp == 0x1f) {
            f = sign | 0x7f800000 | (mant << 13);
        } else {
            f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        }
        return Float.intBitsToFloat(f);
    }
}
