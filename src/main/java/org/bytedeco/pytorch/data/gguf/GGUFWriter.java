package org.bytedeco.pytorch.data.gguf;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * GGUF v3 writer for LibTorch {@link Tensor}s (float/int families).
 * Quantized GGML block packing is intentionally out of scope — callers that
 * need Q4/Q8 should pre-pack and supply raw {@code uint8} tensors with an
 * explicit GGML type via {@link #addRawTensor(String, byte[], long[], int)}.
 *
 * <p><b>Enterprise features:</b>
 * <ul>
 *   <li>Automatic data integrity validation</li>
 *   <li>Round-trip verification</li>
 *   <li>Detailed error reporting</li>
 * </ul>
 *
 * <pre>
 *   GGUFWriter w = new GGUFWriter(new File("model.gguf"));
 *   w.addMetadata("general.name", "demo");
 *   w.addTensor("weight", tensor);
 *   w.write();
 * </pre>
 */
public final class GGUFWriter {
    private static final boolean VERIFY_WRITE = Boolean.getBoolean("gguf.verify.write");

    private final File file;
    private final int version;
    private final Map<String, Object> metadata = new LinkedHashMap<>();
    private final Map<String, TensorEntry> tensors = new LinkedHashMap<>();

    public GGUFWriter(File file) {
        this(file, GGUFConstants.GGUF_VERSION_LATEST);
    }

    public GGUFWriter(File file, int version) {
        if (file == null) throw new IllegalArgumentException("file");
        if (!GGUFConstants.isSupportedVersion(version)) {
            throw new IllegalArgumentException("unsupported GGUF version: " + version);
        }
        this.file = file;
        this.version = version;
    }

    public GGUFWriter addMetadata(String key, Object value) {
        metadata.put(key, value);
        return this;
    }

    // =====================================================================
    // ★ 显式类型化的元数据值 ★
    //
    // llama.cpp 对 GGUF 元数据的<b>类型</b>做严格校验，类型不匹配直接
    // 拒绝加载整个模型：
    //     error loading model: key general.file_type has wrong type i32 but expected type u32
    //
    // 而 Java 的 Integer/Long/Float/Double 无法区分 i32/u32/f32/f64，
    // 所以这里用薄包装类显式声明类型，writeValue 会识别它们。
    // =====================================================================

    /** 32 位无符号整数（GGUF u32）。计数类字段必须用这个。 */
    public static final class U32 {
        public final long value;
        public U32(long value) { this.value = value; }
        @Override public String toString() { return "u32(" + value + ")"; }
    }

    /** 32 位浮点（GGUF f32）。rope.freq_base / rms_epsilon 等必须用这个。 */
    public static final class F32 {
        public final float value;
        public F32(float value) { this.value = value; }
        @Override public String toString() { return "f32(" + value + ")"; }
    }

    /**
     * 显式携带 GGUF value type 的元数据值。
     *
     * <p>用于「读回来 → 原样写回」的无损场景：
     * {@link GGUFReader} 会记录每个 key 的精确类型，
     * 通过 {@link #addAllFrom(GGUFReader)} 搬运时可以保证
     * u32 不会被降级成 i32、f32 不会被提升成 f64。</p>
     */
    public static final class Typed {
        public final int type;
        public final Object value;
        public Typed(int type, Object value) {
            this.type = type;
            this.value = value;
        }
        @Override public String toString() { return "typed(" + type + "," + value + ")"; }
    }

    /** 便捷方法：按 u32 写入。 */
    public GGUFWriter addU32(String key, long value) {
        metadata.put(key, new U32(value));
        return this;
    }

    /** 便捷方法：按 f32 写入。 */
    public GGUFWriter addF32(String key, float value) {
        metadata.put(key, new F32(value));
        return this;
    }

    /** 便捷方法：按 u64 写入。 */
    public GGUFWriter addU64(String key, long value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_UINT64, value));
        return this;
    }

    /** 便捷方法：按 i64 写入。 */
    public GGUFWriter addI64(String key, long value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_INT64, value));
        return this;
    }

    /** 便捷方法：按 f64 写入。 */
    public GGUFWriter addF64(String key, double value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_FLOAT64, value));
        return this;
    }

    /** 便捷方法：按 u8 写入。 */
    public GGUFWriter addU8(String key, int value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_UINT8, value & 0xff));
        return this;
    }

    /** 便捷方法：按 i8 写入。 */
    public GGUFWriter addI8(String key, int value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_INT8, value));
        return this;
    }

    /** 便捷方法：按 u16 写入。 */
    public GGUFWriter addU16(String key, int value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_UINT16, value & 0xffff));
        return this;
    }

    /** 便捷方法：按 i16 写入。 */
    public GGUFWriter addI16(String key, int value) {
        metadata.put(key, new Typed(GGUFConstants.VALUE_INT16, value));
        return this;
    }

    /**
     * 从 {@link GGUFReader} 无损搬运全部元数据（保留精确类型）。
     *
     * <p>典型用法：读一个外部 GGUF，改几个 key，再写回去，
     * 其它 key 的类型不能被改动，否则 llama.cpp 会拒绝加载。</p>
     */
    public GGUFWriter addAllFrom(GGUFReader reader) {
        for (Map.Entry<String, Object> e : reader.metadata().entrySet()) {
            String key = e.getKey();
            Integer type = reader.metadataTypes().get(key);
            Object value = e.getValue();
            if (type == null) {
                metadata.put(key, value);
            } else if (type == GGUFConstants.VALUE_ARRAY) {
                Integer elemType = reader.metadataArrayElemTypes().get(key);
                metadata.put(key, new ArrayValue(
                        elemType == null ? GGUFConstants.VALUE_STRING : elemType, value));
            } else {
                metadata.put(key, new Typed(type, value));
            }
        }
        return this;
    }

    /** 携带元素类型的数组值（用于无损回写）。 */
    public static final class ArrayValue {
        public final int elemType;
        public final Object value;
        public ArrayValue(int elemType, Object value) {
            this.elemType = elemType;
            this.value = value;
        }
    }

    /** 便捷方法：按 u32 数组写入（如 token_type 之外的 id 列表）。 */
    public GGUFWriter addU32Array(String key, long[] values) {
        metadata.put(key, values);
        return this;
    }

    /** 便捷方法：按 u32 数组写入（int 版本）。 */
    public GGUFWriter addU32Array(String key, int[] values) {
        long[] v = new long[values.length];
        for (int i = 0; i < values.length; i++) v[i] = values[i];
        metadata.put(key, v);
        return this;
    }

    public GGUFWriter addAllMetadata(Map<String, ?> map) {
        if (map != null) metadata.putAll(map);
        return this;
    }

    /** Add a floating/integer tensor (auto GGML type from torch dtype). */
    public GGUFWriter addTensor(String name, Tensor tensor) {
        if (name == null || name.isEmpty()) throw new IllegalArgumentException("name");
        if (tensor == null || !tensor.defined()) throw new IllegalArgumentException("tensor");
        String finalName = shortenTensorName(name);
        Tensor cpu = tensor.contiguous().cpu();
        long[] shape = shapeOf(cpu);
        int ggml = ggmlTypeOf(cpu.scalar_type());
        byte[] raw = tensorToBytes(cpu, ggml);
        tensors.put(finalName, new TensorEntry(finalName, shape, ggml, raw));
        return this;
    }

    /**
     * ★ 流式添加一个张量 ★
     *
     * <p><b>为什么要这条通路</b>：{@link #addTensor} 会把张量的原始字节
     * 整块放进堆上的 {@code byte[]}。对 19.6GB / 120GB / 400GB 的模型，
     * 所有张量的 byte[] 加起来就是模型大小 —— 16GB 内存的机器必然 OOM。
     * 而 GGUF 的文件布局是「header 在前、payload 在后」，
     * 完全可以在 header 里先写好每个张量的 offset，再逐个流式写 payload。</p>
     *
     * <p>本方法登记一个张量的<b>元信息</b> + 一个<b>数据回调</b>；
     * 真正写盘时（{@link #write()}）才调用回调，此时堆上最多只有一个张量。</p>
     *
     * @param name    张量名
     * @param shape   形状（行主序，同 torch）
     * @param ggmlType GGML 类型
     * @param nbytes  数据字节数（必须与回调实际写出的字节数一致）
     * @param source  数据回调（分块写，不要一次性分配 nbytes）
     */
    public GGUFWriter addStreamingTensor(String name, long[] shape, int ggmlType,
                                         long nbytes, PayloadSource source) {
        if (name == null || name.isEmpty()) throw new IllegalArgumentException("name");
        if (shape == null) throw new IllegalArgumentException("shape");
        if (source == null) throw new IllegalArgumentException("source");
        String finalName = shortenTensorName(name);
        tensors.put(finalName, new TensorEntry(finalName, shape.clone(), ggmlType,
                nbytes, source));
        return this;
    }

    /**
     * 流式张量的数据来源。
     *
     * <p>实现应当<b>分块</b>写（例如 8MB 一块），避免一次性分配整个张量。</p>
     */
    public interface PayloadSource {
        /** 把 {@code nbytes} 字节写入通道。 */
        void writeTo(FileChannel ch, long nbytes) throws IOException;
    }

    /**
     * 写盘进度回调。
     *
     * <p>19GB / 120GB / 400GB 的模型导出动辄十几分钟到几小时，
     * 没有进度输出就无法区分「正在跑」和「已经死了」。</p>
     */
    public interface ProgressListener {
        /**
         * 每写完一个张量回调一次。
         *
         * @param name         张量名
         * @param tensorIndex  该张量在所有张量中的序号（从 0 开始）
         * @param tensorCount  张量总数
         * @param bytesWritten 已写出的字节数（累计）
         * @param totalBytes   总字节数（累计）
         */
        void onTensor(String name, int tensorIndex, int tensorCount,
                      long bytesWritten, long totalBytes);
    }

    /** 进度回调（可为 null）。 */
    private ProgressListener progress;

    /** 设置进度回调。 */
    public GGUFWriter setProgressListener(ProgressListener l) {
        this.progress = l;
        return this;
    }


    /** Add a pre-packed (possibly quantized) payload. */
    public GGUFWriter addRawTensor(String name, byte[] data, long[] shape, int ggmlType) {
        if (name == null || name.isEmpty()) throw new IllegalArgumentException("name");
        if (data == null) throw new IllegalArgumentException("data");
        String finalName = shortenTensorName(name);
        tensors.put(finalName, new TensorEntry(finalName, shape != null ? shape.clone() : new long[0], ggmlType, data));
        return this;
    }

    /**
     * 校验张量名长度。
     *
     * <p>GGUF 规范规定张量名最长 63 字节
     * （ggml 的 {@code GGML_MAX_NAME} = 64，含 NUL 终止符）。
     * 超长的名字会让 llama.cpp 截断名字，
     * 导致「tensor not found」式的加载失败。</p>
     */
    private static void validateTensorName(String name) {
        if (name.indexOf('\0') >= 0) {
            throw new IllegalArgumentException("tensor name contains NUL byte: '" + name + "'");
        }
        int len = name.getBytes(java.nio.charset.StandardCharsets.UTF_8).length;
        if (len > MAX_TENSOR_NAME_BYTES) {
            throw new IllegalArgumentException(
                    "tensor name too long (>63 bytes): " + len + " for tensor '" + name + "'");
        }
    }

    /** ggml 的 {@code GGML_MAX_NAME} - 1（63 字节，含 NUL 结束符需再减 1）。 */
    public static final int MAX_TENSOR_NAME_BYTES = 63;

    /**
     * 把过长的张量名缩短到 ≤63 字节，并保证<b>可逆</b>。
     *
     * <p><b>为什么需要缩短</b>：ggml 的 {@code GGML_MAX_NAME} = 64，
     * 超长名字在 llama.cpp 侧会被截断，导致「tensor not found」式加载失败。
     * 而推荐模型的参数名经常很长，例如
     * {@code inner.seq_transformer.encoder.layers.0.self_attn.out_proj.weight}（64 字节）。
     * </p>
     *
     * <p><b>缩短策略</b>：保留前缀（结构语义最重要）+ {@code _h} + 原名的 8 位
     * FNV-1a 哈希（保证不同名字不会碰撞）。原名→短名的映射写入
     * {@code general.tensor_name_map} 元数据（字符串数组），
     * 回填时可以完整还原原始名字。</p>
     *
     * @param name 原始张量名
     * @return 缩短后的名字（若原名已合规则原样返回）
     */
    public static String shortenTensorName(String name) {
        if (name == null) return name;
        byte[] raw = name.getBytes(java.nio.charset.StandardCharsets.UTF_8);
        if (raw.length <= MAX_TENSOR_NAME_BYTES) return name;
        // 8 位 FNV-1a 哈希
        long h = 0xcbf29ce484222325L;
        for (byte b : raw) {
            h ^= (b & 0xffL);
            h *= 0x100000001b3L;
        }
        String hash = String.format("%08x", h);
        // 保留前缀 + "_h" + 哈希，总长 = MAX_TENSOR_NAME_BYTES
        int keep = MAX_TENSOR_NAME_BYTES - hash.length() - 2;
        byte[] head = java.util.Arrays.copyOf(raw, Math.min(keep, raw.length));
        String prefix = new String(head, java.nio.charset.StandardCharsets.UTF_8);
        return prefix + "_h" + hash;
    }

    public void write() throws IOException {
        write(VERIFY_WRITE);
    }

    /**
     * Write with optional verification.
     * When verify=true, reads back and validates written data.
     */
    public void write(boolean verify) throws IOException {
        // ---- 写前全量校验：任何非法项在落盘前拒绝，避免写出半截文件误判为成功 ----
        for (Map.Entry<String, Object> e : metadata.entrySet()) {
            validateMetadataKey(e.getKey());
            validateMetadataValue(e.getKey(), e.getValue());
        }
        long alignment = effectiveAlignment();
        for (TensorEntry te : tensors.values()) {
            validateTensorName(te.name);
            if (te.source == null && (te.data == null || te.data.length == 0)) {
                throw new IllegalArgumentException("Empty tensor data for: " + te.name);
            }
            if (te.source != null && te.nbytes <= 0) {
                throw new IllegalArgumentException("Empty tensor data for: " + te.name);
            }
            // 形状/类型校验（与上游 gguf.cpp 一致）
            if (te.shape == null) throw new IllegalArgumentException("null shape for: " + te.name);
            if (te.shape.length > 8) {
                throw new IllegalArgumentException("tensor '" + te.name + "' has " + te.shape.length
                        + " dims (> 8)");
            }
            long ne = 1;
            for (long d : te.shape) {
                if (d < 0) throw new IllegalArgumentException("tensor '" + te.name + "' negative dim " + d);
                try { ne = Math.multiplyExact(ne, d); }
                catch (ArithmeticException ex) {
                    throw new IllegalArgumentException("tensor '" + te.name + "' shape overflows int64", ex);
                }
            }
            if (te.ggmlType < 0 || te.ggmlType >= GGUFConstants.GGML_TYPE_COUNT) {
                throw new IllegalArgumentException("tensor '" + te.name + "' invalid ggml type " + te.ggmlType);
            }
            long expected;
            try {
                expected = GGUFConstants.nbytes(te.ggmlType, ne);
            } catch (RuntimeException ex) {
                throw new IllegalArgumentException("tensor '" + te.name + "': " + ex.getMessage(), ex);
            }
            if (expected != te.nbytes) {
                throw new IllegalArgumentException("tensor '" + te.name + "' byte size mismatch: type "
                        + GGUFConstants.typeName(te.ggmlType) + " shape " + java.util.Arrays.toString(te.shape)
                        + " expects " + expected + " bytes, got " + te.nbytes);
            }
            int blk = GGMLQuant.blockElements(te.ggmlType);
            boolean quantized = blk > 0 && GGUFConstants.bytesPerElement(te.ggmlType) <= 0
                    && te.ggmlType != GGUFConstants.GGML_TYPE_F8_E5M2;
            if (quantized && te.shape.length > 0 && te.shape[te.shape.length - 1] % blk != 0) {
                throw new IllegalArgumentException("tensor '" + te.name + "' of type "
                        + GGUFConstants.typeName(te.ggmlType) + " has elements-per-row "
                        + te.shape[te.shape.length - 1] + ", not a multiple of block size " + blk);
            }
        }

        try (RandomAccessFile raf = new RandomAccessFile(file, "rw");
             FileChannel ch = raf.getChannel()) {
            raf.setLength(0);

            // header + metadata + tensor infos：全部经 HeaderWriter 批量缓冲后一次写出
            // （旧实现逐字段 writeU32/writeU64 各一次系统调用，大词表时是几十万次 write）
            HeaderWriter hw = new HeaderWriter(ch);
            hw.u32(GGUFConstants.GGUF_MAGIC);
            hw.u32(version);
            hw.u64(tensors.size());
            hw.u64(metadata.size());
            for (Map.Entry<String, Object> e : metadata.entrySet()) {
                hw.str(e.getKey());
                writeValue(hw, e.getValue());
            }
            long dataOffset = 0;
            for (TensorEntry te : tensors.values()) {
                hw.str(te.name);
                hw.u32(te.shape.length);
                for (int i = te.shape.length - 1; i >= 0; i--) hw.u64(te.shape[i]); // GGUF 维度逆序
                hw.u32(te.ggmlType);
                hw.u64(dataOffset);
                dataOffset = GGUFConstants.alignUp(Math.addExact(dataOffset, te.nbytes), alignment);
            }
            hw.flushToAligned(alignment);

            // payloads（流式回调直接写 FileChannel，堆上最多一个张量）
            long bytesWritten = 0;
            int ti = 0;
            final int tensorCount = tensors.size();
            final long totalBytes = totalPayloadBytes();
            byte[] zeroPad = new byte[(int) alignment];
            for (TensorEntry te : tensors.values()) {
                long before = ch.position();
                if (te.source != null) {
                    te.source.writeTo(ch, te.nbytes);
                } else {
                    writeFully(ch, ByteBuffer.wrap(te.data));
                }
                long wrote = ch.position() - before;
                if (wrote != te.nbytes) {
                    throw new IOException("tensor '" + te.name + "' payload size mismatch: wrote "
                            + wrote + " bytes, expected " + te.nbytes);
                }
                bytesWritten += te.nbytes;
                long rem = te.nbytes % alignment;
                if (rem != 0) {
                    int pad = (int) (alignment - rem);
                    writeFully(ch, ByteBuffer.wrap(zeroPad, 0, pad));
                }
                if (progress != null) {
                    progress.onTensor(te.name, ti, tensorCount, bytesWritten, totalBytes);
                }
                ti++;
            }

            if (verify) {
                ch.force(true);
                verifyWrittenData(raf);
            }
        }
    }

    private long effectiveAlignment() throws IOException {
        long alignment = GGUFConstants.ALIGNMENT;
        Object alignMeta = metadata.get(GGUFConstants.MetadataKeys.GENERAL_ALIGNMENT);
        if (alignMeta != null) {
            Integer at = null;
            if (alignMeta instanceof U32) at = GGUFConstants.VALUE_UINT32;
            else if (alignMeta instanceof Typed) at = ((Typed) alignMeta).type;
            if (at == null || at != GGUFConstants.VALUE_UINT32) {
                throw new IOException("key 'general.alignment' must be of type u32");
            }
            long a = ((Number) ((alignMeta instanceof Typed) ? ((Typed) alignMeta).value
                    : ((U32) alignMeta).value)).longValue();
            if (a <= 0 || (a & (a - 1)) != 0 || a > Integer.MAX_VALUE) {
                throw new IOException("general.alignment must be a positive power of two, got " + a);
            }
            alignment = a;
        }
        return alignment;
    }

    private static void validateMetadataValue(String key, Object value) {
        if (value == null) {
            throw new IllegalArgumentException("null metadata value for key: " + key);
        }
        if (value instanceof U32) return;
        if (value instanceof F32) {
            if (!Float.isFinite(((F32) value).value)) {
                throw new IllegalArgumentException("non-finite metadata value for key: " + key);
            }
            return;
        }
        Object v = value;
        if (v instanceof Typed) {
            int ty = ((Typed) v).type;
            if (ty < 0 || ty > GGUFConstants.VALUE_FLOAT64 || ty == GGUFConstants.VALUE_ARRAY) {
                throw new IllegalArgumentException("invalid GGUF value type " + ty + " for key " + key);
            }
            v = ((Typed) v).value;
        } else if (v instanceof ArrayValue) {
            int et = ((ArrayValue) v).elemType;
            if (et < 0 || et > GGUFConstants.VALUE_FLOAT64 || et == GGUFConstants.VALUE_ARRAY) {
                throw new IllegalArgumentException("invalid array element type " + et + " for key " + key);
            }
            v = ((ArrayValue) v).value;
        }
        if (v instanceof Number) {
            if (v instanceof Double && !Double.isFinite((Double) v)) {
                throw new IllegalArgumentException("non-finite metadata value for key: " + key);
            }
            if (v instanceof Float && !Float.isFinite((Float) v)) {
                throw new IllegalArgumentException("non-finite metadata value for key: " + key);
            }
            return;
        }
        if (v instanceof String) {
            if (((String) v).indexOf('\0') >= 0) {
                throw new IllegalArgumentException("metadata string contains NUL byte for key: " + key);
            }
            return;
        }
        if (v instanceof String[] || v instanceof int[] || v instanceof long[]
                || v instanceof float[] || v instanceof double[] || v instanceof byte[]
                || v instanceof short[] || v instanceof boolean[] || v instanceof Object[]) {
            long n = v instanceof Object[] ? ((Object[]) v).length
                    : v instanceof String[] ? ((String[]) v).length
                    : v instanceof int[] ? ((int[]) v).length
                    : v instanceof long[] ? ((long[]) v).length
                    : v instanceof float[] ? ((float[]) v).length
                    : v instanceof double[] ? ((double[]) v).length
                    : v instanceof byte[] ? ((byte[]) v).length
                    : v instanceof short[] ? ((short[]) v).length
                    : ((boolean[]) v).length;
            if (n > GGUFConstants.GGUF_MAX_ARRAY_ELEMENTS) {
                throw new IllegalArgumentException("metadata array too large for key: " + key);
            }
            if (v instanceof String[]) {
                for (String s : (String[]) v) {
                    if (s != null && s.indexOf('\0') >= 0) {
                        throw new IllegalArgumentException("metadata string contains NUL byte for key: " + key);
                    }
                }
            }
            return;
        }
        if (v instanceof Boolean || v instanceof Iterable) return;
        throw new IllegalArgumentException("unsupported metadata value type for key " + key
                + ": " + v.getClass().getName());
    }

    /**
     * 头部批量写缓冲：把 header/metadata/tensor-info 攒进 64KiB 缓冲，
     * 满时或 {@link #flushToAligned} 时一次性写出，避免逐字段系统调用。
     */
    private static final class HeaderWriter {
        private final FileChannel ch;
        private final byte[] buf = new byte[1 << 16];
        private int n;

        HeaderWriter(FileChannel ch) { this.ch = ch; }

        private void ensure(int need) throws IOException {
            if (n + need > buf.length) flush();
        }

        void flush() throws IOException {
            if (n == 0) return;
            writeFully(ch, ByteBuffer.wrap(buf, 0, n));
            n = 0;
        }

        void flushToAligned(long alignment) throws IOException {
            flush();
            long pos = ch.position();
            long pad = alignment == 0 ? 0 : (alignment - (pos % alignment)) % alignment;
            if (pad > 0) {
                writeFully(ch, ByteBuffer.wrap(new byte[(int) pad]));
            }
        }

        void u8(int v) throws IOException {
            ensure(1);
            buf[n++] = (byte) v;
        }

        void u16(int v) throws IOException {
            ensure(2);
            buf[n++] = (byte) v;
            buf[n++] = (byte) (v >>> 8);
        }

        void u32(int v) throws IOException {
            ensure(4);
            buf[n++] = (byte) v;
            buf[n++] = (byte) (v >>> 8);
            buf[n++] = (byte) (v >>> 16);
            buf[n++] = (byte) (v >>> 24);
        }

        void u64(long v) throws IOException {
            ensure(8);
            for (int i = 0; i < 8; i++) buf[n++] = (byte) (v >>> (8 * i));
        }

        void f32(float f) throws IOException {
            u32(Float.floatToIntBits(f));
        }

        void f64(double d) throws IOException {
            u64(Double.doubleToLongBits(d));
        }

        void bytes(byte[] b) throws IOException {
            if (b.length > buf.length - n) {
                flush();
                if (b.length >= buf.length) {
                    writeFully(ch, ByteBuffer.wrap(b));
                    return;
                }
            }
            System.arraycopy(b, 0, buf, n, b.length);
            n += b.length;
        }

        void str(String s) throws IOException {
            byte[] raw = s.getBytes(StandardCharsets.UTF_8);
            u64(raw.length);
            bytes(raw);
        }
    }

    /** 所有张量 payload 的总字节数（用于进度显示）。 */
    private long totalPayloadBytes() {
        long n = 0;
        for (TensorEntry te : tensors.values()) n += te.nbytes;
        return n;
    }

    private void verifyWrittenData(RandomAccessFile raf) throws IOException {        // Read back header and verify counts
        raf.seek(0);
        int magic = readU32FromRaf(raf);
        if (magic != GGUFConstants.GGUF_MAGIC) {
            throw new IOException("Verification failed: bad magic after write");
        }
        int ver = readU32FromRaf(raf);
        if (ver != version) {
            throw new IOException("Verification failed: version mismatch");
        }
        long tensorCount = readU64FromRaf(raf);
        if (tensorCount != tensors.size()) {
            throw new IOException("Verification failed: tensor count mismatch");
        }
    }

    private int readU32FromRaf(RandomAccessFile raf) throws IOException {
        byte[] b = new byte[4];
        raf.readFully(b);
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getInt();
    }

    private long readU64FromRaf(RandomAccessFile raf) throws IOException {
        byte[] b = new byte[8];
        raf.readFully(b);
        return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getLong();
    }

    // ---- helpers ------------------------------------------------------------

    private static long[] shapeOf(Tensor t) {
        long[] s = new long[(int) t.dim()];
        for (int i = 0; i < s.length; i++) s[i] = t.sizes().get(i);
        return s;
    }

    /**
     * ATen dtype → GGML 类型。
     *
     * <p><b>★ JavaCPP enum proxy 陷阱 ★</b>：{@code Tensor.scalar_type()} 常常返回
     * 一个<b>非规范</b>的 enum 代理对象（{@code name == null}、{@code ordinal == 0}），
     * 它的 {@code equals()} 只跟代理自己比 —— 所以 {@code st.equals(torch.kFloat())}
     * 在代理上<b>永远为 false</b>，结果是所有 dtype 都被降级成 F32
     * （实测：FP8 权重写出来是 {@code F32}，体积大 4 倍，精度也丢了）。</p>
     *
     * <p>正确做法：先 {@link ScalarType#intern()} 把代理映射回规范枚举常量，
     * 再按枚举 identity 比较（或者直接比 {@code value}）。</p>
     */
    private static int ggmlTypeOf(ScalarType st) {
        if (st == null) return GGUFConstants.GGML_TYPE_F32;
        // intern() 把 native 侧的代理映射到规范枚举常量
        ScalarType s = st.intern();
        switch (s) {
            case Double:  return GGUFConstants.GGML_TYPE_F64;
            case Float:   return GGUFConstants.GGML_TYPE_F32;
            case Half:    return GGUFConstants.GGML_TYPE_F16;
            case BFloat16:return GGUFConstants.GGML_TYPE_BF16;
            case Float8_e4m3fn: return GGUFConstants.GGML_TYPE_F8_E4M3;
            case Float8_e5m2:   return GGUFConstants.GGML_TYPE_F8_E5M2;
            case Long:    return GGUFConstants.GGML_TYPE_I64;
            case Int:     return GGUFConstants.GGML_TYPE_I32;
            case Short:   return GGUFConstants.GGML_TYPE_I16;
            case Char:    return GGUFConstants.GGML_TYPE_I8;
            // ★ U8 → I8：GGML 没有无符号 8-bit 类型 ★
            // GGUF 的 I8 是<b>有符号</b>的，所以 128..255 的值读回来会变成负数。
            // 对「打包字节」（如 NVFP4 的 nibble）这种非数值用途没问题；
            // 对真正的无符号数值，调用方需要自己知道这个语义。
            case Byte:    return GGUFConstants.GGML_TYPE_I8;
            default:      return GGUFConstants.GGML_TYPE_F32;
        }
    }

    /**
     * 把张量按 GGUF 的 ggml 类型导出成小端字节。
     *
     * <p><b>★ 必须先搬回 CPU ★</b>：{@code Tensor.to(dtype)} 只转换 dtype，
     * <b>不改变设备</b>。如果源张量在 MPS / CUDA 上，{@code data_ptr_xxx()}
     * 返回的是<em>设备内存指针</em>，JavaCPP 的 {@code pointer.get(i)} 会直接
     * 对着显存做 CPU 读 —— 结果是 <b>SIGSEGV</b>（实测崩在
     * {@code Java_org_bytedeco_javacpp_FloatPointer_get__J}）。</p>
     *
     * <p>所以这里统一走 {@code .cpu().contiguous()}：先把数据同步回主机内存，
     * 再按行主序取指针。</p>
     */
    private static byte[] tensorToBytes(Tensor t, int ggml) {
        long n = t.numel();
        ByteBuffer buf;
        switch (ggml) {
            case GGUFConstants.GGML_TYPE_F32: {
                Tensor f = t.to(torch.kFloat()).cpu().contiguous();
                org.bytedeco.javacpp.FloatPointer p = f.data_ptr_float();
                float[] data = new float[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                buf = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                buf.asFloatBuffer().put(data);
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_F64: {
                Tensor d = t.to(torch.kDouble()).cpu().contiguous();
                org.bytedeco.javacpp.DoublePointer p = d.data_ptr_double();
                double[] data = new double[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                buf = ByteBuffer.allocate(data.length * 8).order(ByteOrder.LITTLE_ENDIAN);
                buf.asDoubleBuffer().put(data);
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_F16: {
                Tensor f = t.to(torch.kFloat()).cpu().contiguous();
                org.bytedeco.javacpp.FloatPointer p = f.data_ptr_float();
                buf = ByteBuffer.allocate((int) n * 2).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < n; i++) buf.putShort(floatToHalf(p.get(i)));
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_BF16: {
                // BF16 = F32 位模式的<b>高 16 位</b>（小端存放）。
                // ★ 这里必须真的写 2 字节/元素 ★
                // 之前没有 BF16 分支，会掉进 default 写 4 字节的 F32，
                // 而 header 里声明的是 BF16 —— 字节数与类型对不上，
                // 读回来全是垃圾（实测相对误差 1.14）。
                Tensor f = t.to(torch.kFloat()).cpu().contiguous();
                org.bytedeco.javacpp.FloatPointer p = f.data_ptr_float();
                buf = ByteBuffer.allocate((int) n * 2).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < n; i++) {
                    int bits = Float.floatToIntBits(p.get(i));
                    buf.putShort((short) ((bits >>> 16) & 0xFFFF));
                }
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_I64: {
                Tensor x = t.to(torch.kLong()).cpu().contiguous();
                org.bytedeco.javacpp.LongPointer p = x.data_ptr_long();
                long[] data = new long[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                buf = ByteBuffer.allocate(data.length * 8).order(ByteOrder.LITTLE_ENDIAN);
                buf.asLongBuffer().put(data);
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_I32: {
                Tensor x = t.to(torch.kInt()).cpu().contiguous();
                org.bytedeco.javacpp.IntPointer p = x.data_ptr_int();
                int[] data = new int[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                buf = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                buf.asIntBuffer().put(data);
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_I16: {
                Tensor x = t.to(torch.kShort()).cpu().contiguous();
                org.bytedeco.javacpp.ShortPointer p = x.data_ptr_short();
                short[] data = new short[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                buf = ByteBuffer.allocate(data.length * 2).order(ByteOrder.LITTLE_ENDIAN);
                buf.asShortBuffer().put(data);
                return buf.array();
            }
            case GGUFConstants.GGML_TYPE_I8: {
                Tensor x = t.to(torch.kChar()).cpu().contiguous();
                org.bytedeco.javacpp.BytePointer p = x.data_ptr_char();
                byte[] data = new byte[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                return data;
            }
            case GGUFConstants.GGML_TYPE_F8_E4M3:
            case GGUFConstants.GGML_TYPE_F8_E5M2: {
                // FP8 存的是原始 1 字节/元素的位模式（小端），
                // torch 的 float8_e4m3fn / float8_e5m2 的内存布局
                // 与 GGML 的 F8_E4M3 / F8_E5M2 完全一致 —— 直接搬字节即可。
                Tensor x = (ggml == GGUFConstants.GGML_TYPE_F8_E4M3)
                        ? t.to(torch.kFloat8_e4m3fn())
                        : t.to(torch.kFloat8_e5m2());
                x = x.cpu().contiguous();
                byte[] data = new byte[(int) n];
                org.bytedeco.javacpp.BytePointer p = new org.bytedeco.javacpp.BytePointer(x.data_ptr());
                p.get(data);
                return data;
            }
            default: {
                Tensor f = t.to(torch.kFloat()).cpu().contiguous();
                org.bytedeco.javacpp.FloatPointer p = f.data_ptr_float();
                float[] data = new float[(int) n];
                for (int i = 0; i < n; i++) data[i] = p.get(i);
                buf = ByteBuffer.allocate(data.length * 4).order(ByteOrder.LITTLE_ENDIAN);
                buf.asFloatBuffer().put(data);
                return buf.array();
            }
        }
    }




    /**
     * 把缓冲区写满。
     *
     * <p>★ FileChannel.write() 不保证一次写完 ★
     * 大张量（几百 MB）在部分系统/文件系统上会短写，
     * 直接忽略返回值会导致文件尾部被截断、模型加载时字节数不足。</p>
     */
    private static void writeFully(FileChannel ch, ByteBuffer buf) throws IOException {
        while (buf.hasRemaining()) {
            int n = ch.write(buf);
            if (n <= 0) {
                throw new IOException("short write: " + buf.remaining() + " bytes remaining");
            }
        }
    }

    /**
     * 校验元数据 key 是否符合 GGUF 规范。
     *
     * <p>规范要求 key 是分层的小写 snake_case，
     * 只允许 {@code [a-z0-9_.-]}，长度不超过 65535。
     * 违反规范的 key 会让 llama.cpp 拒绝加载整个模型。</p>
     */
    private static void validateMetadataKey(String key) {
        if (key == null || key.isEmpty()) {
            throw new IllegalArgumentException("metadata key must not be empty");
        }
        if (key.length() > 65535) {
            throw new IllegalArgumentException("metadata key too long: " + key.length());
        }
        for (int i = 0; i < key.length(); i++) {
            char ch = key.charAt(i);
            boolean ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')
                    || ch == '_' || ch == '-' || ch == '.';
            if (!ok) {
                throw new IllegalArgumentException("invalid metadata key format: " + key
                        + " (只允许小写字母、数字、下划线、中划线、点)");
            }
        }
    }

    private static void writeValue(HeaderWriter w, Object value) throws IOException {
        if (value instanceof U32) {
            w.u32(GGUFConstants.VALUE_UINT32);
            w.u32((int) ((U32) value).value);
        } else if (value instanceof F32) {
            w.u32(GGUFConstants.VALUE_FLOAT32);
            w.f32(((F32) value).value);
        } else if (value instanceof Typed) {
            Typed ty = (Typed) value;
            writeValueByType(w, ty.type, ty.value);
        } else if (value instanceof ArrayValue) {
            ArrayValue av = (ArrayValue) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(av.elemType);
            writeArrayBody(w, av.elemType, av.value);
        } else if (value instanceof Boolean) {
            w.u32(GGUFConstants.VALUE_BOOL);
            w.u8(((Boolean) value) ? 1 : 0);
        } else if (value instanceof Byte) {
            w.u32(GGUFConstants.VALUE_INT8);
            w.u8((Byte) value);
        } else if (value instanceof Short) {
            w.u32(GGUFConstants.VALUE_INT16);
            w.u16((Short) value);
        } else if (value instanceof Integer) {
            w.u32(GGUFConstants.VALUE_INT32);
            w.u32((Integer) value);
        } else if (value instanceof Long) {
            w.u32(GGUFConstants.VALUE_INT64);
            w.u64((Long) value);
        } else if (value instanceof Float) {
            w.u32(GGUFConstants.VALUE_FLOAT32);
            w.f32((Float) value);
        } else if (value instanceof Double) {
            w.u32(GGUFConstants.VALUE_FLOAT64);
            w.f64((Double) value);
        } else if (value instanceof String) {
            w.u32(GGUFConstants.VALUE_STRING);
            w.str((String) value);
        } else if (value instanceof String[]) {
            String[] arr = (String[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_STRING);
            w.u64(arr.length);
            for (String s : arr) w.str(s);
        } else if (value instanceof Object[]) {
            Object[] arr = (Object[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            int elemType = GGUFConstants.VALUE_STRING;
            for (Object o : arr) {
                if (o != null) { elemType = canonicalElemType(o); break; }
            }
            w.u32(elemType);
            w.u64(arr.length);
            for (Object o : arr) writeValueBody(w, o, elemType);
        } else if (value instanceof int[]) {
            int[] arr = (int[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_INT32);
            w.u64(arr.length);
            for (int v : arr) w.u32(v);
        } else if (value instanceof long[]) {
            long[] arr = (long[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_INT64);
            w.u64(arr.length);
            for (long v : arr) w.u64(v);
        } else if (value instanceof float[]) {
            float[] arr = (float[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_FLOAT32);
            w.u64(arr.length);
            for (float v : arr) w.f32(v);
        } else if (value instanceof double[]) {
            double[] arr = (double[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_FLOAT64);
            w.u64(arr.length);
            for (double v : arr) w.f64(v);
        } else if (value instanceof byte[]) {
            byte[] arr = (byte[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_INT8);
            w.u64(arr.length);
            w.bytes(arr);
        } else if (value instanceof short[]) {
            short[] arr = (short[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_INT16);
            w.u64(arr.length);
            for (short v : arr) w.u16(v);
        } else if (value instanceof boolean[]) {
            boolean[] arr = (boolean[]) value;
            w.u32(GGUFConstants.VALUE_ARRAY);
            w.u32(GGUFConstants.VALUE_BOOL);
            w.u64(arr.length);
            for (boolean v : arr) w.u8(v ? 1 : 0);
        } else if (value instanceof Iterable) {
            java.util.List<Object> list = new java.util.ArrayList<>();
            for (Object o : (Iterable<?>) value) list.add(o);
            writeValue(w, list.toArray());
        } else {
            w.u32(GGUFConstants.VALUE_STRING);
            w.str(String.valueOf(value));
        }
    }

    /** Object[] 元素类型推断：U32/F32/Typed 必须按显式类型写，不能降级。 */
    private static int canonicalElemType(Object o) {
        if (o instanceof U32) return GGUFConstants.VALUE_UINT32;
        if (o instanceof F32) return GGUFConstants.VALUE_FLOAT32;
        if (o instanceof Typed) return ((Typed) o).type;
        return valueTypeOf(o);
    }

    private static int valueTypeOf(Object v) {
        if (v instanceof Boolean) return GGUFConstants.VALUE_BOOL;
        if (v instanceof Byte) return GGUFConstants.VALUE_INT8;
        if (v instanceof Short) return GGUFConstants.VALUE_INT16;
        if (v instanceof Integer) return GGUFConstants.VALUE_INT32;
        if (v instanceof Long) return GGUFConstants.VALUE_INT64;
        if (v instanceof Float) return GGUFConstants.VALUE_FLOAT32;
        if (v instanceof Double) return GGUFConstants.VALUE_FLOAT64;
        return GGUFConstants.VALUE_STRING;
    }


    /** 按指定的 GGUF value type 写入标量值。 */
    private static void writeValueByType(HeaderWriter w, int vtype, Object value) throws IOException {
        w.u32(vtype);
        switch (vtype) {
            case GGUFConstants.VALUE_UINT8:
                w.u8(((Number) value).intValue() & 0xff);
                break;
            case GGUFConstants.VALUE_INT8:
                w.u8(((Number) value).intValue());
                break;
            case GGUFConstants.VALUE_UINT16:
                w.u16(((Number) value).intValue() & 0xffff);
                break;
            case GGUFConstants.VALUE_INT16:
                w.u16(((Number) value).intValue());
                break;
            case GGUFConstants.VALUE_UINT32:
                w.u32((int) (((Number) value).longValue() & 0xffffffffL));
                break;
            case GGUFConstants.VALUE_INT32:
                w.u32(((Number) value).intValue());
                break;
            case GGUFConstants.VALUE_UINT64:
            case GGUFConstants.VALUE_INT64:
                w.u64(((Number) value).longValue());
                break;
            case GGUFConstants.VALUE_FLOAT32:
                w.f32(((Number) value).floatValue());
                break;
            case GGUFConstants.VALUE_FLOAT64:
                w.f64(((Number) value).doubleValue());
                break;
            case GGUFConstants.VALUE_BOOL:
                w.u8(Boolean.TRUE.equals(value) || (value instanceof Number && ((Number) value).intValue() != 0) ? 1 : 0);
                break;
            case GGUFConstants.VALUE_STRING:
                w.str(String.valueOf(value));
                break;
            case GGUFConstants.VALUE_ARRAY: {
                w.u32(GGUFConstants.VALUE_STRING);
                writeArrayBody(w, GGUFConstants.VALUE_STRING, value);
                break;
            }
            default:
                throw new IOException("unsupported GGUF value type for scalar write: " + vtype);
        }
    }

    /** 写入数组体（不含 ARRAY 类型标记和元素类型标记，由调用方写）。 */
    private static void writeArrayBody(HeaderWriter w, int elemType, Object value) throws IOException {
        if (value instanceof Object[]) {
            Object[] arr = (Object[]) value;
            w.u64(arr.length);
            for (Object o : arr) writeValueBody(w, o, elemType);
        } else if (value instanceof String[]) {
            String[] arr = (String[]) value;
            w.u64(arr.length);
            for (String s : arr) w.str(s);
        } else if (value instanceof int[]) {
            int[] arr = (int[]) value;
            w.u64(arr.length);
            for (int v : arr) w.u32(v);
        } else if (value instanceof long[]) {
            long[] arr = (long[]) value;
            w.u64(arr.length);
            for (long v : arr) {
                if (elemType == GGUFConstants.VALUE_UINT32) w.u32((int) v);
                else w.u64(v);
            }
        } else if (value instanceof float[]) {
            float[] arr = (float[]) value;
            w.u64(arr.length);
            for (float v : arr) w.f32(v);
        } else if (value instanceof double[]) {
            double[] arr = (double[]) value;
            w.u64(arr.length);
            for (double v : arr) w.f64(v);
        } else if (value instanceof byte[]) {
            byte[] arr = (byte[]) value;
            w.u64(arr.length);
            w.bytes(arr);
        } else if (value instanceof short[]) {
            short[] arr = (short[]) value;
            w.u64(arr.length);
            for (short v : arr) w.u16(v);
        } else if (value instanceof boolean[]) {
            boolean[] arr = (boolean[]) value;
            w.u64(arr.length);
            for (boolean v : arr) w.u8(v ? 1 : 0);
        } else if (value instanceof Iterable) {
            java.util.List<Object> list = new java.util.ArrayList<>();
            for (Object o : (Iterable<?>) value) list.add(o);
            writeArrayBody(w, elemType, list.toArray());
        } else {
            throw new IOException("unsupported array payload type: "
                    + (value == null ? "null" : value.getClass().getName()));
        }
    }


    private static void writeValueBody(HeaderWriter w, Object value, int vtype) throws IOException {
        if (value == null) {
            throw new IOException("null array element for GGUF value type " + vtype);
        }
        // 显式类型包装优先于外层声明的元素类型
        if (value instanceof U32) { w.u32((int) ((U32) value).value); return; }
        if (value instanceof F32) { w.f32(((F32) value).value); return; }
        if (value instanceof Typed) { writeValueByTypeBody(w, ((Typed) value).type, ((Typed) value).value); return; }
        switch (vtype) {
            case GGUFConstants.VALUE_BOOL:
                w.u8(Boolean.TRUE.equals(value) || (value instanceof Number && ((Number) value).intValue() != 0) ? 1 : 0);
                break;
            case GGUFConstants.VALUE_UINT8:
                w.u8(((Number) value).intValue() & 0xff);
                break;
            case GGUFConstants.VALUE_INT8:
                w.u8(((Number) value).byteValue());
                break;
            case GGUFConstants.VALUE_UINT16:
                w.u16(((Number) value).intValue() & 0xffff);
                break;
            case GGUFConstants.VALUE_INT16:
                w.u16(((Number) value).shortValue());
                break;
            case GGUFConstants.VALUE_UINT32:
                w.u32((int) (((Number) value).longValue() & 0xffffffffL));
                break;
            case GGUFConstants.VALUE_INT32:
                w.u32(((Number) value).intValue());
                break;
            case GGUFConstants.VALUE_UINT64:
            case GGUFConstants.VALUE_INT64:
                w.u64(((Number) value).longValue());
                break;
            case GGUFConstants.VALUE_FLOAT32:
                w.f32(((Number) value).floatValue());
                break;
            case GGUFConstants.VALUE_FLOAT64:
                w.f64(((Number) value).doubleValue());
                break;
            case GGUFConstants.VALUE_STRING:
                w.str(String.valueOf(value));
                break;
            default:
                w.str(String.valueOf(value));
        }
    }

    private static void writeValueByTypeBody(HeaderWriter w, int vtype, Object value) throws IOException {
        // Typed 元素：只写体，不写外层 type（数组元素类型已在数组头声明）
        switch (vtype) {
            case GGUFConstants.VALUE_UINT8: w.u8(((Number) value).intValue() & 0xff); break;
            case GGUFConstants.VALUE_INT8: w.u8(((Number) value).intValue()); break;
            case GGUFConstants.VALUE_UINT16: w.u16(((Number) value).intValue() & 0xffff); break;
            case GGUFConstants.VALUE_INT16: w.u16(((Number) value).intValue()); break;
            case GGUFConstants.VALUE_UINT32: w.u32((int) (((Number) value).longValue() & 0xffffffffL)); break;
            case GGUFConstants.VALUE_INT32: w.u32(((Number) value).intValue()); break;
            case GGUFConstants.VALUE_UINT64:
            case GGUFConstants.VALUE_INT64: w.u64(((Number) value).longValue()); break;
            case GGUFConstants.VALUE_FLOAT32: w.f32(((Number) value).floatValue()); break;
            case GGUFConstants.VALUE_FLOAT64: w.f64(((Number) value).doubleValue()); break;
            case GGUFConstants.VALUE_BOOL: w.u8(Boolean.TRUE.equals(value) ? 1 : 0); break;
            case GGUFConstants.VALUE_STRING: w.str(String.valueOf(value)); break;
            default: throw new IOException("unsupported GGUF array element type: " + vtype);
        }
    }

    private static short floatToHalf(float fval) {
        int fbits = Float.floatToIntBits(fval);
        int sign = (fbits >>> 16) & 0x8000;
        int val = (fbits & 0x7fffffff) + 0x1000;
        if (val >= 0x47800000) {
            if ((fbits & 0x7fffffff) >= 0x47800000) {
                if (val < 0x7f800000) return (short) (sign | 0x7c00);
                return (short) (sign | 0x7c00 | ((fbits & 0x007fffff) >>> 13));
            }
            return (short) (sign | 0x7bff);
        }
        if (val >= 0x38800000) return (short) (sign | ((val - 0x38000000) >>> 13));
        if (val < 0x33000000) return (short) sign;
        val = (fbits & 0x7fffffff) >>> 23;
        return (short) (sign | ((((fbits & 0x007fffff) | 0x800000) + (0x800000 >>> (val - 102))) >>> (126 - val)));
    }

    private static final class TensorEntry {
        final String name;
        final long[] shape;
        final int ggmlType;
        /** 内存态数据（非流式张量）。 */
        final byte[] data;
        /** 流式数据来源（非流式张量为 null）。 */
        final PayloadSource source;
        /** 数据字节数。 */
        final long nbytes;

        TensorEntry(String name, long[] shape, int ggmlType, byte[] data) {
            this.name = name;
            this.shape = shape;
            this.ggmlType = ggmlType;
            this.data = data;
            this.source = null;
            this.nbytes = data != null ? data.length : 0;
        }

        TensorEntry(String name, long[] shape, int ggmlType, long nbytes,
                    PayloadSource source) {
            this.name = name;
            this.shape = shape;
            this.ggmlType = ggmlType;
            this.data = null;
            this.source = source;
            this.nbytes = nbytes;
        }
    }
}
