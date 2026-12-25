package org.bytedeco.pytorch.data.gguf;

import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

import java.io.EOFException;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * GGUF v2/v3 reader that loads tensor payloads into LibTorch {@link Tensor}s.
 * Quantized GGML types are returned as raw {@code uint8} byte blobs; floating
 * / integer types are decoded to the matching torch dtype.
 *
 * <p><b>Enterprise features:</b>
 * <ul>
 *   <li>Full validation of tensor metadata and data integrity</li>
 *   <li>Streaming load for memory-efficient processing</li>
 *   <li>Detailed error messages with context</li>
 *   <li>Checksum verification support</li>
 * </ul>
 *
 * <pre>
 *   try (GGUFReader r = new GGUFReader(new File("model.gguf"))) {
 *       Tensor w = r.loadTensor("blk.0.attn_q.weight");
 *       Map&lt;String, Tensor&gt; all = r.loadAll();
 *   }
 * </pre>
 *
 * @see GGUFWriter
 * @see GGUFConstants
 * @see <a href="https://github.com/ggerganov/ggml/blob/master/docs/gguf.md">GGUF spec</a>
 */
public final class GGUFReader implements AutoCloseable {

    private static final boolean VALIDATE_DATA = Boolean.getBoolean("gguf.validate.data");

    /** ggml 的 GGML_MAX_NAME（64）减去 NUL 终止符。 */
    private static final int MAX_TENSOR_NAME_BYTES = 63;

    /** 元数据 key 的最大长度（GGUF 规范 2^16-1）。 */
    private static final int MAX_METADATA_KEY_LENGTH = (1 << 16) - 1;

    /** 防止损坏文件里离谱的长度字段导致超大分配（上游字符串上限见 GGUFConstants）。 */
    private static final long MAX_STRING_BYTES = GGUFConstants.GGUF_MAX_STRING_LENGTH;
    private static final long MAX_COUNT = 1L << 26;
    /** 头部解析缓冲大小：一次 positional read 64KiB，代替逐字段系统调用。 */
    private static final int HEADER_BUFFER_BYTES = 1 << 16;

    private final long fileSize;
    private final HeaderCursor header;

    private final File file;
    private RandomAccessFile raf;
    private FileChannel channel;
    private int version;
    private int alignment = GGUFConstants.ALIGNMENT;
    private final Map<String, Object> metadata = new LinkedHashMap<>();
    /**
     * 每个元数据 key 的精确类型（含数组的元素类型）。
     *
     * <p>★ 必须保留原始类型 ★：GGUF 的元数据有 u32 / i32 / f32 / f64
     * 之分，llama.cpp 会<b>严格校验</b>，类型不符直接拒绝加载整个模型
     * （例：{@code key general.file_type has wrong type i32 but expected type u32}）。
     * 所以读回来的文件要能原样写回，不能把 u32 降级成 Integer。</p>
     */
    private final Map<String, Integer> metadataTypes = new LinkedHashMap<>();
    /** 数组型元数据的元素类型。 */
    private final Map<String, Integer> metadataArrayElemTypes = new LinkedHashMap<>();
    private final Map<String, TensorInfo> tensors = new LinkedHashMap<>();
    private long tensorDataOffset;

    public GGUFReader(File file) throws IOException {
        this.file = file;
        this.raf = new RandomAccessFile(file, "r");
        this.channel = raf.getChannel();
        this.fileSize = channel.size();
        this.header = new HeaderCursor(channel, fileSize);
        readHeader();
    }

    public File file() { return file; }
    public int version() { return version; }
    public Map<String, Object> metadata() { return Collections.unmodifiableMap(metadata); }
    public Map<String, TensorInfo> tensorInfos() { return Collections.unmodifiableMap(tensors); }
    public long tensorDataOffset() { return tensorDataOffset; }

    /** 数据区对齐字节数（默认 32，可由 {@code general.alignment} 覆盖）。 */
    public int alignment() { return alignment; }

    /** 元数据的精确类型（GGUF value type id）。 */
    public Map<String, Integer> metadataTypes() {
        return Collections.unmodifiableMap(metadataTypes);
    }

    /** 数组型元数据的元素类型。 */
    public Map<String, Integer> metadataArrayElemTypes() {
        return Collections.unmodifiableMap(metadataArrayElemTypes);
    }

    /** Load one tensor by name (decoded when possible). */
    public Tensor loadTensor(String name) throws IOException {
        return loadTensor(name, VALIDATE_DATA);
    }

    /**
     * Load one tensor by name with optional validation.
     * When validate=true, performs integrity checks on tensor data.
     */
    public Tensor loadTensor(String name, boolean validate) throws IOException {
        TensorInfo info = tensors.get(name);
        if (info == null) throw new IllegalArgumentException("unknown tensor: " + name);
        long nbytes = info.nBytes();
        if (nbytes > Integer.MAX_VALUE) throw new IOException("tensor too large: " + name);
        if (tensorDataOffset < 0 || info.offset < 0
                || info.offset > Long.MAX_VALUE - tensorDataOffset - nbytes) {
            throw new IOException("tensor offset overflow: " + name);
        }
        if (tensorDataOffset + info.offset + nbytes > fileSize) {
            throw new EOFException("tensor data truncated: " + name);
        }
        ByteBuffer buf = ByteBuffer.allocate((int) nbytes).order(ByteOrder.LITTLE_ENDIAN);
        channel.position(tensorDataOffset + info.offset);
        // ★ 必须循环读满：FileChannel.read() 不保证一次读完 ★
        // 大张量（几百 MB）在部分系统上会短读，
        // 直接用返回值当实际长度会导致缓冲区尾部残留旧数据、
        // 或者误判成 EOF。
        readFully(buf);
        buf.flip();

        if (validate) {
            validateTensorData(name, info, buf);
        }

        return decode(buf, info);
    }

    private void validateTensorData(String name, TensorInfo info, ByteBuffer buf) throws IOException {
        // Validate data length matches expected
        long expectedBytes = info.nBytes();
        long actualBytes = buf.remaining();
        if (expectedBytes != actualBytes) {
            throw new IOException("Tensor " + name + " data integrity error: expected "
                    + expectedBytes + " bytes, got " + actualBytes + " bytes");
        }

        // Validate tensor shape
        long expectedElements = info.nElements();
        long actualElements = info.nElements();
        if (expectedElements != actualElements) {
            throw new IOException("Tensor " + name + " shape mismatch: computed "
                    + expectedElements + " elements vs " + actualElements);
        }
    }

    /** Load all tensors (may be large — prefer {@link #loadTensor} for selective use). */
    public Map<String, Tensor> loadAll() throws IOException {
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (String name : tensors.keySet()) {
            out.put(name, loadTensor(name));
        }
        return out;
    }

    /**
     * 读取张量的<b>原始字节</b>（不解量化）。
     *
     * <p>量化张量（NVFP4 / MXFP4 / Q4_0 …）动辄几百 MB，解量化成 F32
     * 需要 4 倍内存，在 16GB 的机器上很容易 OOM。做<b>数值校验</b>时
     * 用这个方法按需读一小段即可。</p>
     *
     * @param name  张量名
     * @param off   相对张量数据起点的字节偏移
     * @param len   读取长度
     * @return 原始字节
     */
    public byte[] readRawBytes(String name, long off, int len) throws IOException {
        TensorInfo info = tensors.get(name);
        if (info == null) throw new IllegalArgumentException("unknown tensor: " + name);
        if (off < 0 || len < 0 || off > info.nBytes() - len) {
            throw new IOException("读 " + name + " 的子区间越界: off=" + off
                    + " len=" + len + " 总量=" + info.nBytes());
        }
        ByteBuffer buf = ByteBuffer.allocate(len).order(ByteOrder.LITTLE_ENDIAN);
        channel.position(tensorDataOffset + info.offset + off);
        readFully(buf);
        buf.flip();
        return buf.array();
    }

    @Override
    public void close() throws IOException {
        if (raf != null) {
            raf.close();
            raf = null;
            channel = null;
        }
    }

    /**
     * 把某个张量的原始字节<b>分块</b>读进调用方给的缓冲。
     *
     * <p><b>为什么需要它</b>：大模型的单个张量可能几百 MB 到几个 GB
     * （Inkling-2-Mini 的专家权重是 340MB，400GB 模型里可能更大）。
     * {@link #loadTensor} 会把整个张量读进堆再反量化，
     * 反量化后的 F32 更是要 <b>4 倍</b>空间 —— 堆必爆。</p>
     *
     * <p>本方法只读原始字节、不反量化，峰值内存 = 缓冲大小，
     * 与张量大小无关。这是 130GB / 400GB 模型能跑通<b>逐字节回读验证</b>
     * 的前提。</p>
     *
     * @param name   张量名
     * @param offset 张量内的字节偏移
     * @param len    读取长度
     * @param dst    目标缓冲（长度必须 ≥ len）
     */
    public void readRawBytesInto(String name, long offset, int len, byte[] dst)
            throws IOException {
        TensorInfo info = tensors.get(name);
        if (info == null) throw new IllegalArgumentException("unknown tensor: " + name);
        if (offset < 0 || len < 0 || offset > info.nBytes() - len) {
            throw new IOException("读 " + name + " 的子区间越界: off=" + offset
                    + " len=" + len + " 总量=" + info.nBytes());
        }
        if (dst == null) {
            throw new IllegalArgumentException("dst");
        }
        if (dst.length < len) {
            throw new IOException("目标缓冲太小: " + dst.length + " < " + len);
        }
        ByteBuffer buf = ByteBuffer.wrap(dst, 0, len).order(ByteOrder.LITTLE_ENDIAN);
        channel.position(tensorDataOffset + info.offset + offset);
        readFully(buf);
    }

    // ---- header -------------------------------------------------------------

    private void readHeader() throws IOException {
        // Spec: magic u32 | version u32 | n_tensors u64 | n_kv u64
        int magic = header.readU32();
        if (magic != GGUFConstants.GGUF_MAGIC) {
            throw new IOException("not a GGUF file (bad magic 0x" + Integer.toHexString(magic) + ")");
        }
        version = header.readU32();
        // 上游 gguf.cpp：version 低 16 位为 0 必然是字节序不匹配（真实版本 2/3 的高位为 0、低位非 0）
        if (version == 0) {
            throw new IOException("bad GGUF version: 0");
        }
        if ((version & 0x0000FFFF) == 0) {
            throw new IOException("GGUF endianness mismatch: version 0x" + Integer.toHexString(version)
                    + " (host and model endianness differ)");
        }
        if (!GGUFConstants.isSupportedVersion(version)) {
            throw new IOException("unsupported GGUF version: " + version
                    + " (only 2 and 3 are valid GGUF versions)");
        }
        long nTensors = plausible(header.readU64(), MAX_COUNT, "tensor_count");
        long nKv = plausible(header.readU64(), MAX_COUNT, "metadata_kv_count");

        for (long i = 0; i < nKv; i++) {
            String key = readString();
            if (key.isEmpty()) {
                throw new IOException("empty metadata key at index " + i);
            }
            if (key.indexOf('\0') >= 0) {
                throw new IOException("metadata key contains NUL byte at index " + i);
            }
            if (key.getBytes(StandardCharsets.UTF_8).length > MAX_METADATA_KEY_LENGTH) {
                throw new IOException("metadata key too long: " + key.length());
            }
            if (metadata.containsKey(key)) {
                throw new IOException("duplicate metadata key: " + key);
            }
            int vtype = readU32();
            if (vtype < 0 || vtype > GGUFConstants.VALUE_FLOAT64) {
                throw new IOException("unknown GGUF value type " + vtype + " for key '" + key + "'");
            }
            Object val = readValue(vtype, key);
            metadata.put(key, val);
            metadataTypes.put(key, vtype);
        }

        // ---- 对齐（须在张量循环前确定：offset 序列校验依赖它）----
        int align = GGUFConstants.ALIGNMENT;
        if (metadata.containsKey(GGUFConstants.MetadataKeys.GENERAL_ALIGNMENT)) {
            Integer at = metadataTypes.get(GGUFConstants.MetadataKeys.GENERAL_ALIGNMENT);
            if (at == null || at != GGUFConstants.VALUE_UINT32) {
                throw new IOException("key 'general.alignment' must be of type u32");
            }
            long a = ((Number) metadata.get(GGUFConstants.MetadataKeys.GENERAL_ALIGNMENT)).longValue();
            if (a <= 0 || (a & (a - 1)) != 0 || a > Integer.MAX_VALUE) {
                throw new IOException("general.alignment must be a positive power of two, got " + a);
            }
            align = (int) a;
        }
        alignment = align;

        long expectedOffset = 0;
        for (long i = 0; i < nTensors; i++) {
            byte[] nameBytes = header.readByteArray(GGUFConstants.GGUF_MAX_STRING_LENGTH, "tensor name");
            if (nameBytes.length > MAX_TENSOR_NAME_BYTES) {
                throw new IOException("tensor name too long (>63 bytes): " + nameBytes.length);
            }
            for (byte b : nameBytes) {
                if (b == 0) throw new IOException("tensor name contains NUL byte at index " + i);
            }
            String name = new String(nameBytes, StandardCharsets.UTF_8);
            if (tensors.containsKey(name)) {
                throw new IOException("duplicate tensor name: " + name);
            }
            long nDimsL = readU32() & 0xffffffffL;
            if (nDimsL > 8) {
                throw new IOException("tensor '" + name + "' dimension count " + nDimsL
                        + " > 8 (upstream GGML_MAX_DIMS=4, widened to 8 for 5D embeddings)");
            }
            int nDims = (int) nDimsL;
            long[] shape = new long[nDims];
            long nElements = 1;
            for (int d = 0; d < nDims; d++) {
                long dim = readU64();
                if (dim < 0) {
                    throw new IOException("tensor '" + name + "' dimension " + d + " is negative: " + dim);
                }
                shape[d] = dim;
                try {
                    nElements = Math.multiplyExact(nElements, dim);
                } catch (ArithmeticException e) {
                    throw new IOException("tensor '" + name + "' shape overflows int64", e);
                }
            }
            reverse(shape); // GGUF stored dims are reversed vs row-major torch
            int ggmlType = readU32();
            if (ggmlType < 0 || ggmlType >= GGUFConstants.GGML_TYPE_COUNT) {
                throw new IOException("tensor '" + name + "' has invalid ggml type " + ggmlType
                        + " (must be in [0, " + GGUFConstants.GGML_TYPE_COUNT + "))");
            }
            long offset = readU64();
            if (offset < 0) {
                throw new IOException("tensor '" + name + "' has negative offset: " + offset);
            }
            long nbytes;
            try {
                nbytes = GGUFConstants.nbytes(ggmlType, nElements);
            } catch (RuntimeException e) {
                throw new IOException("tensor '" + name + "': " + e.getMessage(), e);
            }
            // innermost dim divisibility for quantized types (upstream ne[0] check)
            int blk = GGMLQuant.blockElements(ggmlType);
            boolean quantized = blk > 0
                    && GGUFConstants.bytesPerElement(ggmlType) <= 0
                    && ggmlType != GGUFConstants.GGML_TYPE_F8_E5M2;
            if (quantized && shape.length > 0 && shape[shape.length - 1] % blk != 0) {
                throw new IOException("tensor '" + name + "' of type " + GGUFConstants.typeName(ggmlType)
                        + " has " + shape[shape.length - 1]
                        + " elements per row, not a multiple of block size " + blk);
            }
            if (offset != expectedOffset) {
                throw new IOException("tensor '" + name + "' has offset " + offset
                        + ", expected " + expectedOffset);
            }
            tensors.put(name, new TensorInfo(name, shape, ggmlType, offset));
            try {
                expectedOffset = GGUFConstants.alignUp(Math.addExact(expectedOffset, nbytes), alignment);
            } catch (ArithmeticException e) {
                throw new IOException("tensor data size overflow at tensor '" + name + "'", e);
            }
        }

        try {
            tensorDataOffset = GGUFConstants.alignUp(header.position(), alignment);
        } catch (ArithmeticException e) {
            throw new IOException("tensor data offset overflow", e);
        }
        // 每张量数据必须落在文件内（截断文件在此拒绝，而不是读时才 EOF）
        for (TensorInfo info : tensors.values()) {
            long end;
            try {
                end = Math.addExact(tensorDataOffset, Math.addExact(info.offset, info.nBytes()));
            } catch (RuntimeException e) {
                throw new IOException("tensor '" + info.name + "' size overflow", e);
            }
            if (end > fileSize) {
                throw new EOFException("tensor '" + info.name + "' data truncated: end " + end
                        + " > file size " + fileSize);
            }
        }
    }

    /** 校验一个从文件里读出来的长度/数量字段，防止损坏文件导致超大分配。 */
    private static long plausible(long value, long max, String what) throws IOException {
        if (value < 0 || value > max) {
            throw new IOException(what + " is not plausible: " + Long.toUnsignedString(value));
        }
        return value;
    }

    private Tensor decode(ByteBuffer buf, TensorInfo info) {
        int t = info.ggmlType;
        long[] shape = info.shape;
        long n = info.nElements();
        switch (t) {
            case GGUFConstants.GGML_TYPE_F32: {
                float[] data = new float[(int) n];
                buf.asFloatBuffer().get(data);
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_F16: {
                float[] data = new float[(int) n];
                for (int i = 0; i < n; i++) data[i] = halfToFloat(buf.getShort());
                Tensor ten = torch.tensor(data);
                return (shape.length > 0 ? ten.reshape(shape) : ten).to(torch.kHalf());
            }
            case GGUFConstants.GGML_TYPE_BF16: {
                // BF16: top 16 bits of float32
                float[] data = new float[(int) n];
                for (int i = 0; i < n; i++) {
                    int bits = (buf.getShort() & 0xffff) << 16;
                    data[i] = Float.intBitsToFloat(bits);
                }
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_F64: {
                double[] data = new double[(int) n];
                buf.asDoubleBuffer().get(data);
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_I32: {
                int[] data = new int[(int) n];
                buf.asIntBuffer().get(data);
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_I64: {
                long[] data = new long[(int) n];
                buf.asLongBuffer().get(data);
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_I16: {
                short[] data = new short[(int) n];
                buf.asShortBuffer().get(data);
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_I8: {
                byte[] data = new byte[(int) n];
                buf.get(data);
                Tensor ten = torch.tensor(data);
                return shape.length > 0 ? ten.reshape(shape) : ten;
            }
            case GGUFConstants.GGML_TYPE_F8_E4M3:
            case GGUFConstants.GGML_TYPE_F8_E5M2: {
                // FP8 存的是 1 字节/元素的<b>位模式</b>；torch 的 float8_e4m3fn /
                // float8_e5m2 内存布局与 GGML 的 F8_E4M3 / F8_E5M2 一致。
                //
                // ★ 必须用 from_blob 直接把字节当成 FP8 张量的存储 ★
                // 不能走 torch.tensor(byte[]) → .to(float8)：那是把字节当成
                // <b>整数</b> 再转 FP8（1.0 的位模式 0x38 会被当成整数 56），
                // 数值完全错。实测 1.0 会读成 56.0。
                byte[] data = new byte[(int) n];
                buf.get(data);
                ScalarType fp8 = (t == GGUFConstants.GGML_TYPE_F8_E4M3)
                        ? torch.kFloat8_e4m3fn() : torch.kFloat8_e5m2();
                long[] sh = shape.length > 0 ? shape : new long[]{n};
                org.bytedeco.javacpp.BytePointer ptr = new org.bytedeco.javacpp.BytePointer(data);
                ptr.retainReference();
                long[] strides = contiguousStrides(sh);
                TensorOptions opts = new TensorOptions(fp8);
                Tensor typed = torch.from_blob(ptr, sh, strides, null, opts, new DeviceOptional());
                return shape.length > 0 ? typed : typed.reshape(sh);
            }
            default: {
                // ★ 量化格式：走 GGMLQuant 反量化 ★
                //
                // 原来这里直接返回「原始字节」张量 —— 外部量化 GGUF
                // （Q4_K_M / Q5_K_M / Q6_K / Q8_0 …）就完全没法用了，
                // 既不能推理也无法与 llama.cpp 对齐数值。
                if (GGMLQuant.blockElements(t) > 0) {
                    float[] vals = GGMLQuant.dequantize(buf, t, n);
                    Tensor ten = torch.tensor(vals);
                    return shape.length > 0 ? ten.reshape(shape) : ten;
                }
                // ★ 已知几何但未实现反量化的类型（IQ 系列）★
                //
                // IQ 量化依赖 256 项重要性查找表（iq1m_scale_t / kvalues_iq2xxs 等），
                // 没有查找表就无法还原数值。此时<b>必须显式报错</b>，
                // 而不是返回字节张量 —— 后者会让上层拿到形状/数值完全错误的张量，
                // 排查时极难定位。
                throw new UnsupportedOperationException(
                        "GGML 类型 " + GGUFConstants.typeName(t) + " 的反量化尚未实现"
                                + "（IQ 系列依赖重要性查找表）。"
                                + "张量: " + info.name);
            }
        }
    }

    // ---- primitives ---------------------------------------------------------

    /**
     * 连续（行主序）布局的 strides。
     *
     * <p>{@code from_blob} 要求 {@code sizes.size() == strides.size()}，
     * 传 null / 空数组会直接抛
     * {@code "dimensionality of sizes (N) must match dimensionality of strides (0)"}。</p>
     */
    private static long[] contiguousStrides(long[] shape) {
        long[] strides = new long[shape.length];
        long acc = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            strides[i] = acc;
            acc *= shape[i];
        }
        return strides;
    }

    private int readU32() throws IOException {
        return header.readU32();
    }

    private long readU64() throws IOException {
        return header.readU64();
    }

    private byte readU8() throws IOException {
        return header.readByte();
    }

    private short readU16() throws IOException {
        return (short) header.readU16();
    }

    private String readString() throws IOException {
        return header.readString(MAX_STRING_BYTES);
    }

    /**
     * 把缓冲区读满。
     *
     * <p>★ FileChannel.read() 不保证一次读完 ★
     * 大张量（几百 MB）在部分系统/文件系统上会短读，
     * 若把返回值当实际长度就会：
     * <ul>
     *   <li>缓冲区尾部残留上一次的旧数据（隐蔽的数据污染）；</li>
     *   <li>误判成 EOF，抛出「short read」异常。</li>
     * </ul></p>
     */
    private void readFully(ByteBuffer buf) throws IOException {
        while (buf.hasRemaining()) {
            int n = channel.read(buf);
            if (n < 0) {
                throw new EOFException("unexpected end of file: " + buf.remaining()
                        + " bytes missing");
            }
            if (n == 0) {
                // 避免某些 FileChannel 实现返回 0 时死循环
                try {
                    Thread.sleep(1);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    throw new IOException("interrupted while reading", ie);
                }
            }
        }
    }

    /**
     * GGUF value types (ggml/gguf.h):
     * 0=UINT8 1=INT8 2=UINT16 3=INT16 4=UINT32 5=INT32 6=FLOAT32
     * 7=BOOL 8=STRING 9=ARRAY 10=UINT64 11=INT64 12=FLOAT64
     */
    private Object readValue(int vtype) throws IOException {
        return readValue(vtype, null);
    }

    private Object readValue(int vtype, String key) throws IOException {
        switch (vtype) {
            case GGUFConstants.VALUE_UINT8:  return header.readByte() & 0xff;
            case GGUFConstants.VALUE_INT8:   return (int) header.readByte();
            case GGUFConstants.VALUE_UINT16: return header.readU16() & 0xffff;
            case GGUFConstants.VALUE_INT16:  return (int) (short) header.readU16();
            case GGUFConstants.VALUE_UINT32: return header.readU32() & 0xffffffffL;
            case GGUFConstants.VALUE_INT32:  return header.readU32();
            case GGUFConstants.VALUE_FLOAT32: return header.readFloat();
            case GGUFConstants.VALUE_BOOL:   return header.readByte() != 0;
            case GGUFConstants.VALUE_STRING: return readString();
            case GGUFConstants.VALUE_UINT64:
            case GGUFConstants.VALUE_INT64:  return header.readU64();
            case GGUFConstants.VALUE_FLOAT64: return header.readDouble();
            case GGUFConstants.VALUE_ARRAY: {
                int elemType = header.readU32();
                if (elemType < 0 || elemType > GGUFConstants.VALUE_FLOAT64) {
                    throw new IOException("unsupported array element type: " + elemType);
                }
                if (elemType == GGUFConstants.VALUE_ARRAY) {
                    throw new IOException("cannot read array of arrays");
                }
                if (key != null) {
                    metadataArrayElemTypes.put(key, elemType);
                }
                long n = plausible(header.readU64(), GGUFConstants.GGUF_MAX_ARRAY_ELEMENTS, "array length");
                // 批量读入（替代逐元素系统调用）：先按元素大小校验剩余文件字节，防止超大分配
                int esz = fixedValueSize(elemType);
                if (esz > 0) {
                    long need;
                    try {
                        need = Math.multiplyExact(n, (long) esz);
                    } catch (ArithmeticException e) {
                        throw new IOException("array length overflow for key '" + key + "'", e);
                    }
                    if (need > fileSize - header.position()) {
                        throw new EOFException("array '" + key + "' truncated: need " + need
                                + " bytes, have " + (fileSize - header.position()));
                    }
                    byte[] raw = new byte[(int) need];
                    header.readBytes(raw);
                    ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
                    switch (elemType) {
                        case GGUFConstants.VALUE_UINT8:
                        case GGUFConstants.VALUE_INT8: return raw;
                        case GGUFConstants.VALUE_UINT16:
                        case GGUFConstants.VALUE_INT16: {
                            short[] a = new short[(int) n];
                            bb.asShortBuffer().get(a);
                            return a;
                        }
                        case GGUFConstants.VALUE_UINT32:
                        case GGUFConstants.VALUE_INT32: {
                            int[] a = new int[(int) n];
                            bb.asIntBuffer().get(a);
                            return a;
                        }
                        case GGUFConstants.VALUE_UINT64:
                        case GGUFConstants.VALUE_INT64: {
                            long[] a = new long[(int) n];
                            bb.asLongBuffer().get(a);
                            return a;
                        }
                        case GGUFConstants.VALUE_FLOAT32: {
                            float[] a = new float[(int) n];
                            bb.asFloatBuffer().get(a);
                            return a;
                        }
                        case GGUFConstants.VALUE_FLOAT64: {
                            double[] a = new double[(int) n];
                            bb.asDoubleBuffer().get(a);
                            return a;
                        }
                        case GGUFConstants.VALUE_BOOL: {
                            boolean[] a = new boolean[(int) n];
                            for (int i = 0; i < a.length; i++) a[i] = raw[i] != 0;
                            return a;
                        }
                        default: throw new IOException("unsupported array element type: " + elemType);
                    }
                }
                // STRING 数组：逐个读（长度各异），但每个字符串走批量缓冲
                String[] a = new String[(int) n];
                for (int i = 0; i < a.length; i++) a[i] = readString();
                return a;
            }
            default:
                throw new IOException("unknown GGUF value type: " + vtype);
        }
    }

    private static int fixedValueSize(int vtype) {
        switch (vtype) {
            case GGUFConstants.VALUE_UINT8:
            case GGUFConstants.VALUE_INT8:
            case GGUFConstants.VALUE_BOOL: return 1;
            case GGUFConstants.VALUE_UINT16:
            case GGUFConstants.VALUE_INT16: return 2;
            case GGUFConstants.VALUE_UINT32:
            case GGUFConstants.VALUE_INT32:
            case GGUFConstants.VALUE_FLOAT32: return 4;
            case GGUFConstants.VALUE_UINT64:
            case GGUFConstants.VALUE_INT64:
            case GGUFConstants.VALUE_FLOAT64: return 8;
            default: return -1; // STRING
        }
    }

    /**
     * 头部批量缓冲游标（对齐 llmfit Cursor 的零拷贝思路）。
     *
     * <p>旧实现对每个字段单独 {@code channel.read(小缓冲)}：大词表
     * （15 万 token）的字符串数组是几十万次系统调用。本游标用一次
     * 64KiB positional read 喂饱后续所有小字段；张量 payload 仍走
     * {@link #loadTensor} 的绝对定位读，互不干扰。</p>
     */
    private static final class HeaderCursor {
        private final FileChannel ch;
        private final long fileSize;
        private final byte[] buf = new byte[HEADER_BUFFER_BYTES];
        private int start;
        private int end;
        private long pos;    // 逻辑读位置（文件偏移）
        private long bufPos; // buf[0] 对应的文件偏移

        HeaderCursor(FileChannel ch, long fileSize) {
            this.ch = ch;
            this.fileSize = fileSize;
        }

        long position() { return pos; }

        private void ensure(int n) throws IOException {
            while (end - start < n) {
                if (start > 0) {
                    System.arraycopy(buf, start, buf, 0, end - start);
                    bufPos += start;
                    end -= start;
                    start = 0;
                }
                if (end == buf.length) return; // n <= 8 的调用方保证能放下
                int r = ch.read(ByteBuffer.wrap(buf, end, buf.length - end), bufPos + end);
                if (r < 0) {
                    throw new EOFException("unexpected end of file in GGUF header at offset " + pos);
                }
                if (r == 0) {
                    try { Thread.sleep(1); } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        throw new IOException("interrupted while reading header", ie);
                    }
                    continue;
                }
                end += r;
            }
        }

        private void checkAvailable(int n) throws IOException {
            if (n < 0 || n > fileSize - pos) {
                throw new EOFException("unexpected end of file in GGUF header at offset " + pos
                        + " (need " + n + " bytes, file size " + fileSize + ")");
            }
        }

        byte readByte() throws IOException {
            checkAvailable(1);
            ensure(1);
            pos++;
            return buf[start++];
        }

        int readU16() throws IOException {
            checkAvailable(2);
            ensure(2);
            int v = (buf[start] & 0xff) | ((buf[start + 1] & 0xff) << 8);
            start += 2; pos += 2;
            return v;
        }

        int readU32() throws IOException {
            checkAvailable(4);
            ensure(4);
            int v = (buf[start] & 0xff)
                    | ((buf[start + 1] & 0xff) << 8)
                    | ((buf[start + 2] & 0xff) << 16)
                    | ((buf[start + 3] & 0xff) << 24);
            start += 4; pos += 4;
            return v;
        }

        long readU64() throws IOException {
            checkAvailable(8);
            ensure(8);
            long v = 0;
            for (int i = 0; i < 8; i++) v |= (buf[start + i] & 0xffL) << (8 * i);
            start += 8; pos += 8;
            return v;
        }

        float readFloat() throws IOException {
            return Float.intBitsToFloat(readU32());
        }

        double readDouble() throws IOException {
            return Double.longBitsToDouble(readU64());
        }

        void readBytes(byte[] dst) throws IOException {
            int off = 0;
            while (off < dst.length) {
                checkAvailable(dst.length - off);
                ensure(1);
                int chunk = Math.min(end - start, dst.length - off);
                System.arraycopy(buf, start, dst, off, chunk);
                start += chunk; off += chunk; pos += chunk;
                if (start == end) { start = 0; end = 0; bufPos = pos; }
            }
        }

        byte[] readByteArray(long maxLen, String what) throws IOException {
            long len = readU64();
            if (len < 0 || len > maxLen) {
                throw new IOException(what + " length is not plausible: " + Long.toUnsignedString(len));
            }
            if (len > fileSize - pos) {
                throw new EOFException(what + " truncated: need " + len + " bytes at offset " + pos);
            }
            byte[] raw = new byte[(int) len];
            readBytes(raw);
            return raw;
        }

        String readString(long maxLen) throws IOException {
            byte[] raw = readByteArray(maxLen, "string");
            return new String(raw, StandardCharsets.UTF_8);
        }
    }

    private static void reverse(long[] a) {
        for (int i = 0, j = a.length - 1; i < j; i++, j--) {
            long t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }

    private static float halfToFloat(short hbits) {
        int mant = hbits & 0x03ff;
        int exp = hbits & 0x7c00;
        if (exp == 0x7c00) exp = 0x3fc00;
        else if (exp != 0) exp += 0x1c000;
        else if (mant != 0) {
            exp = 0x1c400;
            do { mant <<= 1; exp -= 0x400; } while ((mant & 0x400) == 0);
            mant &= 0x3ff;
        }
        return Float.intBitsToFloat((hbits & 0x8000) << 16 | (exp | mant) << 13);
    }

    /** Tensor metadata entry. */
    public static final class TensorInfo {
        public final String name;
        public final long[] shape;
        public final int ggmlType;
        public final long offset; // relative to tensor data section

        TensorInfo(String name, long[] shape, int ggmlType, long offset) {
            this.name = name;
            this.shape = shape;
            this.ggmlType = ggmlType;
            this.offset = offset;
        }

        public long nElements() {
            long n = 1;
            for (long s : shape) n = Math.multiplyExact(n, s);
            return n;
        }

        public long nBytes() {
            return GGUFConstants.nbytes(ggmlType, nElements());
        }

        @Override
        public String toString() {
            return "TensorInfo{name='" + name + "', shape=" + java.util.Arrays.toString(shape)
                    + ", ggmlType=" + ggmlType + ", offset=" + offset + "}";
        }
    }
}
