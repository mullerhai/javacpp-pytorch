package org.bytedeco.pytorch.data.gguf;

/**
 * GGUF (GPT-Generated Unified Format) constants and metadata keys.
 *
 * <p>File layout (v3+):
 * <pre>
 *   magic u32 ("GGUF") | version u32 | n_tensors u64 | n_kv u64
 *   | metadata KVs | tensor infos | pad-to-alignment | tensor payloads
 * </pre>
 *
 * @see <a href="https://github.com/ggerganov/ggml/blob/master/docs/gguf.md">GGUF spec</a>
 */
public final class GGUFConstants {
    private GGUFConstants() {}

    /** Little-endian "GGUF". */
    public static final int GGUF_MAGIC = 0x46554747;

    public static final int GGUF_VERSION_2 = 2;
    public static final int GGUF_VERSION_3 = 3;
    /** 历史保留常量：上游从未发布过 GGUF v4/v5，禁止读写。 */
    public static final int GGUF_VERSION_4 = 4;
    public static final int GGUF_VERSION_5 = 5;
    /** 上游 {@code GGUF_VERSION}（gguf.h）：当前写入版本。 */
    public static final int GGUF_VERSION_LATEST = GGUF_VERSION_3;
    /** 上游 ggml.h 的类型总数（含已移除类型占位）。 */
    public static final int GGML_TYPE_COUNT = 144;
    /** 上游 GGML_MAX_DIMS：标准 GGUF 张量最大维度数。 */
    public static final int GGML_MAX_DIMS = 4;
    /** 上游 gguf.cpp 的硬上限。 */
    public static final long GGUF_MAX_STRING_LENGTH = 1024L * 1024 * 1024;
    public static final long GGUF_MAX_ARRAY_ELEMENTS = 1024L * 1024 * 1024;

    /** Default tensor-data alignment in bytes. */
    public static final int ALIGNMENT = 32;

    // ---- GGML type ids (subset used for float/int tensors) -------------------
    public static final int GGML_TYPE_F32  = 0;
    public static final int GGML_TYPE_F16  = 1;
    public static final int GGML_TYPE_Q4_0 = 2;
    public static final int GGML_TYPE_Q4_1 = 3;
    public static final int GGML_TYPE_Q5_0 = 6;
    public static final int GGML_TYPE_Q5_1 = 7;
    public static final int GGML_TYPE_Q8_0 = 8;
    public static final int GGML_TYPE_Q8_1 = 9;
    public static final int GGML_TYPE_I8   = 24;
    public static final int GGML_TYPE_I16  = 25;
    public static final int GGML_TYPE_I32  = 26;
    public static final int GGML_TYPE_I64  = 27;
    public static final int GGML_TYPE_F64  = 28;
    public static final int GGML_TYPE_BF16 = 30;

    // ---- K-quant（llama.cpp ggml_type 枚举）----
    public static final int GGML_TYPE_Q2_K = 10;
    public static final int GGML_TYPE_Q3_K = 11;
    public static final int GGML_TYPE_Q4_K = 12;
    public static final int GGML_TYPE_Q5_K = 13;
    public static final int GGML_TYPE_Q6_K = 14;
    public static final int GGML_TYPE_Q8_K = 15;

    // ---- I-quant（Inference-Optimized Quantization）----
    // 块大小与 ggml 官方保持一致，取自参考实现 qxoticai/qxotic/gguf
    public static final int GGML_TYPE_IQ2_XXS = 16;
    public static final int GGML_TYPE_IQ2_XS  = 17;
    public static final int GGML_TYPE_IQ3_XXS = 18;
    public static final int GGML_TYPE_IQ1_S   = 19;
    public static final int GGML_TYPE_IQ4_NL  = 20;
    public static final int GGML_TYPE_IQ3_S   = 21;
    public static final int GGML_TYPE_IQ2_S   = 22;
    public static final int GGML_TYPE_IQ4_XS  = 23;
    public static final int GGML_TYPE_IQ1_M   = 29;

    // ---- T-quant（ternary quantization）----
    public static final int GGML_TYPE_TQ1_0 = 34;
    public static final int GGML_TYPE_TQ2_0 = 35;

    // ---- 新一代微缩放（micro-scaling）格式 ----
    public static final int GGML_TYPE_MXFP4 = 39;
    public static final int GGML_TYPE_NVFP4 = 40;

    // ---- 1-bit 量化 ----
    public static final int GGML_TYPE_Q1_0  = 41;
    public static final int GGML_TYPE_Q2_0  = 42;
    /** 上游 ggml.h：PTQ1_0 = 143（COUNT=144）。 */
    public static final int GGML_TYPE_PTQ1_0 = 143;
    /** @deprecated 上游不存在的本地扩展 id（llama.cpp 会拒绝 type=44 的文件）；仅为兼容本库历史写出的文件而保留，禁止新写。 */
    public static final int GGML_TYPE_Q8_1_LEGACY = 44;
    public static final int GGML_TYPE_F8_E5M2_LEGACY = 44;

    // ---- FP8（8-bit 浮点）----
    /**
     * FP8 E4M3（4-bit 指数 / 3-bit 尾数），1 字节/元素。
     *
     * <p>GGML 的 {@code F8_E4M3} = ggml type id <b>43</b>，与 upstream
     * llama.cpp 的 {@code ggml_type::GGML_TYPE_F8_E4M3} 一致。
     * 布局：1 字节/元素，小端，原样存 E4M3 位模式。</p>
     */
    public static final int GGML_TYPE_F8_E4M3 = 43;

    /**
     * FP8 E5M2（5-bit 指数 / 2-bit 尾数），1 字节/元素。
     *
     * <p>本地兼容类型（id 44）：上游 llama.cpp 的枚举在 43（F8_E4M3）之后直接跳到
     * 143（PTQ1_0），<b>不存在</b> F8_E5M2。保留该常量仅为兼容本库历史文件，
     * 写出的文件 llama.cpp 会拒绝加载。</p>
     */
    public static final int GGML_TYPE_F8_E5M2 = 44;

    // ---- GGUF value types ----------------------------------------------------
    public static final int VALUE_UINT8   = 0;
    public static final int VALUE_INT8    = 1;
    public static final int VALUE_UINT16  = 2;
    public static final int VALUE_INT16   = 3;
    public static final int VALUE_UINT32  = 4;
    public static final int VALUE_INT32   = 5;
    public static final int VALUE_FLOAT32 = 6;
    public static final int VALUE_BOOL    = 7;
    public static final int VALUE_STRING  = 8;
    public static final int VALUE_ARRAY   = 9;
    public static final int VALUE_UINT64  = 10;
    public static final int VALUE_INT64   = 11;
    public static final int VALUE_FLOAT64 = 12;

    /**
     * 上游 gguf.cpp 只接受版本 2 与 3：v1 已移除、v0 非法、&gt;3 拒绝；
     * 历史常量 4/5 从未发布，禁止读写（否则 llama.cpp 会拒绝整个文件）。
     */
    public static boolean isSupportedVersion(int version) {
        return version == GGUF_VERSION_2 || version == GGUF_VERSION_3;
    }

    public static int[] getSupportedVersions() {
        return new int[]{GGUF_VERSION_2, GGUF_VERSION_3};
    }

    /** Bytes-per-element for non-quantized GGML types; -1 if quantized/unknown. */
    public static int bytesPerElement(int ggmlType) {
        switch (ggmlType) {
            case GGML_TYPE_F32:
            case GGML_TYPE_I32: return 4;
            case GGML_TYPE_F16:
            case GGML_TYPE_BF16:
            case GGML_TYPE_I16: return 2;
            case GGML_TYPE_F64:
            case GGML_TYPE_I64: return 8;
            case GGML_TYPE_I8:  return 1;
            case GGML_TYPE_F8_E4M3: return 1;
            default: return -1;
        }
    }

    /**
     * Byte size of a tensor payload for the given GGML type and element count.
     * Quantized block sizes follow the ggml reference layout.
     */
    public static long nbytes(int ggmlType, long nElements) {
        if (nElements < 0) {
            throw new IllegalArgumentException("negative element count: " + nElements);
        }
        int bpe = bytesPerElement(ggmlType);
        if (bpe > 0) return Math.multiplyExact(nElements, (long) bpe);
        // 本地兼容的 F8_E5M2（id 44）：1 字节/元素（上游无此类型）
        if (ggmlType == GGML_TYPE_F8_E5M2) return nElements;
        // Quantized block layouts (elements per block / bytes per block)
        switch (ggmlType) {
            case GGML_TYPE_Q4_0: return blocks(nElements, 32L, 18L, ggmlType);
            case GGML_TYPE_Q4_1: return blocks(nElements, 32L, 20L, ggmlType);
            case GGML_TYPE_Q5_0: return blocks(nElements, 32L, 22L, ggmlType);
            case GGML_TYPE_Q5_1: return blocks(nElements, 32L, 24L, ggmlType);
            case GGML_TYPE_Q8_0: return blocks(nElements, 32L, 34L, ggmlType);
            case GGML_TYPE_Q8_1: return blocks(nElements, 32L, 36L, ggmlType);
            case GGML_TYPE_Q2_0: return blocks(nElements, 64L, 18L, ggmlType);
            case GGML_TYPE_PTQ1_0: return blocks(nElements, 128L, 28L, ggmlType);
            // ---- K-quant：每块 256 元素 ----
            case GGML_TYPE_Q2_K: return blocks(nElements, 256L, 84L, ggmlType);
            case GGML_TYPE_Q3_K: return blocks(nElements, 256L, 110L, ggmlType);
            case GGML_TYPE_Q4_K: return blocks(nElements, 256L, 144L, ggmlType);
            case GGML_TYPE_Q5_K: return blocks(nElements, 256L, 176L, ggmlType);
            case GGML_TYPE_Q6_K: return blocks(nElements, 256L, 210L, ggmlType);
            case GGML_TYPE_Q8_K: return blocks(nElements, 256L, 292L, ggmlType);

            // ---- I-quant ----
            case GGML_TYPE_IQ2_XXS: return blocks(nElements, 256L, 66L, ggmlType);
            case GGML_TYPE_IQ2_XS:  return blocks(nElements, 256L, 74L, ggmlType);
            case GGML_TYPE_IQ3_XXS: return blocks(nElements, 256L, 98L, ggmlType);
            case GGML_TYPE_IQ1_S:   return blocks(nElements, 256L, 50L, ggmlType);
            case GGML_TYPE_IQ4_NL:  return blocks(nElements, 32L, 18L, ggmlType);
            case GGML_TYPE_IQ3_S:   return blocks(nElements, 256L, 110L, ggmlType);
            case GGML_TYPE_IQ2_S:   return blocks(nElements, 256L, 82L, ggmlType);
            case GGML_TYPE_IQ4_XS:  return blocks(nElements, 256L, 136L, ggmlType);
            case GGML_TYPE_IQ1_M:   return blocks(nElements, 256L, 56L, ggmlType);

            // ---- T-quant ----
            case GGML_TYPE_TQ1_0: return blocks(nElements, 256L, 54L, ggmlType);
            case GGML_TYPE_TQ2_0: return blocks(nElements, 256L, 66L, ggmlType);

            // ---- micro-scaling ----
            case GGML_TYPE_MXFP4:  return blocks(nElements, 32L, 17L, ggmlType);
            case GGML_TYPE_NVFP4:  return blocks(nElements, 64L, 36L, ggmlType);

            // ---- 1-bit ----
            case GGML_TYPE_Q1_0:   return blocks(nElements, 128L, 18L, ggmlType);

            default:
                throw new IllegalArgumentException(
                        "unknown GGML type " + ggmlType + " (" + typeName(ggmlType) + ")");
        }
    }

    private static long blocks(long nElements, long perBlock, long bytesPerBlock, int ggmlType) {
        if (nElements % perBlock != 0) {
            throw new IllegalArgumentException("GGML type " + typeName(ggmlType)
                    + " element count " + nElements + " is not a multiple of block size " + perBlock);
        }
        return Math.multiplyExact(nElements / perBlock, bytesPerBlock);
    }

    /** alignment 必须为正的 2 的幂；向上对齐并做溢出检查。 */
    public static long alignUp(long value, long alignment) {
        long rem = value % alignment;
        if (rem == 0) return value;
        return Math.addExact(value, alignment - rem);
    }

    /** 把 GGML 类型 id 转成可读名称（用于错误信息）。 */
    public static String typeName(int ggmlType) {
        switch (ggmlType) {
            case GGML_TYPE_F32:    return "F32";
            case GGML_TYPE_F16:    return "F16";
            case GGML_TYPE_Q4_0:   return "Q4_0";
            case GGML_TYPE_Q4_1:   return "Q4_1";
            case GGML_TYPE_Q5_0:   return "Q5_0";
            case GGML_TYPE_Q5_1:   return "Q5_1";
            case GGML_TYPE_Q8_0:   return "Q8_0";
            case GGML_TYPE_Q8_1:   return "Q8_1";
            case GGML_TYPE_Q2_K:   return "Q2_K";
            case GGML_TYPE_Q3_K:   return "Q3_K";
            case GGML_TYPE_Q4_K:   return "Q4_K";
            case GGML_TYPE_Q5_K:   return "Q5_K";
            case GGML_TYPE_Q6_K:   return "Q6_K";
            case GGML_TYPE_Q8_K:   return "Q8_K";
            case GGML_TYPE_IQ2_XXS:return "IQ2_XXS";
            case GGML_TYPE_IQ2_XS: return "IQ2_XS";
            case GGML_TYPE_IQ3_XXS:return "IQ3_XXS";
            case GGML_TYPE_IQ1_S:  return "IQ1_S";
            case GGML_TYPE_IQ4_NL: return "IQ4_NL";
            case GGML_TYPE_IQ3_S:  return "IQ3_S";
            case GGML_TYPE_IQ2_S:  return "IQ2_S";
            case GGML_TYPE_IQ4_XS: return "IQ4_XS";
            case GGML_TYPE_IQ1_M:  return "IQ1_M";
            case GGML_TYPE_TQ1_0:  return "TQ1_0";
            case GGML_TYPE_TQ2_0:  return "TQ2_0";
            case GGML_TYPE_MXFP4:  return "MXFP4";
            case GGML_TYPE_NVFP4:  return "NVFP4";
            case GGML_TYPE_Q1_0:   return "Q1_0";
            case GGML_TYPE_I8:     return "I8";
            case GGML_TYPE_I16:    return "I16";
            case GGML_TYPE_I32:    return "I32";
            case GGML_TYPE_I64:    return "I64";
            case GGML_TYPE_F64:    return "F64";
            case GGML_TYPE_BF16:   return "BF16";
            case GGML_TYPE_F8_E4M3: return "F8_E4M3";
            case GGML_TYPE_F8_E5M2: return "F8_E5M2";
            default:               return "UNKNOWN(" + ggmlType + ")";
        }
    }

    /** Common GGUF metadata keys. */
    public static final class MetadataKeys {        public static final String GENERAL_ALIGNMENT = "general.alignment";
        public static final String MODEL_NAME = "general.name";
        public static final String MODEL_ARCHITECTURE = "general.architecture";
        public static final String MODEL_FILE_TYPE = "general.file_type";
        public static final String CONTEXT_LENGTH = "llama.context_length";
        public static final String EMBEDDING_LENGTH = "llama.embedding_length";
        public static final String BLOCK_COUNT = "llama.block_count";
        public static final String FEED_FORWARD_LENGTH = "llama.feed_forward_length";
        public static final String ROPE_DIMENSION_COUNT = "llama.rope.dimension_count";
        public static final String ROPE_FREQ_BASE = "llama.rope.freq_base";
        public static final String ROPE_FREQ_SCALE = "llama.rope.freq_scale";
        public static final String ATTENTION_HEAD_COUNT = "llama.attention.head_count";
        public static final String ATTENTION_HEAD_COUNT_KV = "llama.attention.head_count_kv";
        private MetadataKeys() {}
    }
}
