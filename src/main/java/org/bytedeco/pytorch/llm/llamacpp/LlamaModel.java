/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.bytedeco.pytorch.llm.llamacpp;

import org.bytedeco.pytorch.llm.llamacpp.quant.GgmlQuantType;

import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/** Loaded GGUF model: hparams + tensor inventory (+ optional float caches). */
public final class LlamaModel {

    public static final class TensorBlob {
        public final String name;
        public final long[] shape;
        public final int ggmlType;
        public final long offset;
        public final long nBytes;
        /** Optional dequantized/cached float payload. */
        public final float[] floats;

        public TensorBlob(String name, long[] shape, int ggmlType, long offset, long nBytes, float[] floats) {
            this.name = name;
            this.shape = shape != null ? shape.clone() : new long[0];
            this.ggmlType = ggmlType;
            this.offset = offset;
            this.nBytes = nBytes;
            this.floats = floats;
        }

        public long nElements() {
            long n = 1;
            for (long s : shape) n *= Math.max(1, s);
            return shape.length == 0 ? 0 : n;
        }
    }

    private final Path path;
    private final LlamaHParams hparams;
    private final Map<String, Object> metadata;
    private final Map<String, TensorBlob> tensors;
    private final int ggufVersion;
    private final Map<String, float[]> floatCache = new LinkedHashMap<>();
    /** GGUF 张量数据区在文件里的起始偏移（对齐后）。 */
    private final long dataStartOffset;
    /**
     * 文件的内存映射通道。
     *
     * <p>★ 权重全部留在磁盘上，按需读 ★</p>
     *
     * <p>1.5GB 的模型如果整个反量化进堆，1.2GB 的堆必然 OOM。
     * 用 mmap 把文件映射进地址空间，按需访问 —— 页面由操作系统按需
     * 换入换出，堆占用为零。</p>
     */
    private java.nio.channels.FileChannel channel;
    /** 整个文件的内存映射（零拷贝读权重）。 */
    private java.nio.ByteBuffer mapped;
    /** 映射失败后不再重试。 */
    private boolean mappedFailed;

    /**
     * 反量化缓存的<b>字节上限</b>（默认 256MB）。
     *
     * <p>bf16/f16 权重解成 {@code float[]} 是 2 倍宽；1.5GB 的模型
     * 全解出来 3GB —— 堆只有 1.5GB 时必然 OOM。这里给缓存加预算，
     * 超了就整体丢掉重新读，保证峰值内存可控。</p>
     */
    private long floatCacheBudgetBytes = 256L * 1024L * 1024L;
    /** 当前反量化缓存占用字节数。 */
    private long floatCacheBytes = 0;

    public LlamaModel(Path path, LlamaHParams hparams, Map<String, Object> metadata,
                      Map<String, TensorBlob> tensors, int ggufVersion) {
        this(path, hparams, metadata, tensors, ggufVersion, 0L);
    }

    public LlamaModel(Path path, LlamaHParams hparams, Map<String, Object> metadata,
                      Map<String, TensorBlob> tensors, int ggufVersion, long dataStartOffset) {
        this.path = Objects.requireNonNull(path);
        this.hparams = Objects.requireNonNull(hparams);
        this.metadata = metadata != null ? Map.copyOf(metadata) : Map.of();
        this.tensors = tensors != null ? Collections.unmodifiableMap(new LinkedHashMap<>(tensors)) : Map.of();
        this.ggufVersion = ggufVersion;
        this.dataStartOffset = dataStartOffset;
        // ★ 不在这里整份缓存 —— 交给 floats() 按预算懒加载 ★
        try {
            this.channel = java.nio.channels.FileChannel.open(path,
                    java.nio.file.StandardOpenOption.READ);
        } catch (Throwable ignored) {
            this.channel = null;
        }
    }

    /** 关闭 mmap 通道（释放文件句柄）。 */
    public void close() {
        try {
            if (channel != null) channel.close();
        } catch (Throwable ignored) {
        }
    }

    /**
     * 只读取 GGUF 张量的<b>某一行</b>（按行主序）。
     *
     * <p>★ 为什么需要这个方法 ★</p>
     *
     * <p>embedding 表是 {@code [nVocab, nEmbd]} = 151936 × 1024，
     * 反量化成 {@code float[]} 是 <b>622MB</b>。为了取 1 个 token 的
     * embedding 而把整张表读进堆，1.2GB 的堆直接 OOM
     * （"Java heap space"）。</p>
     *
     * <p>这里直接 seek 到 {@code offset + row * rowElems * bytesPerElem}，
     * 只读那一行 —— 4KB 而已。</p>
     *
     * @param name     张量名
     * @param row      行号
     * @param rowElems 每行的元素个数
     * @return 该行的 float 值
     */
    public float[] floatRow(String name, long row, int rowElems) throws Exception {
        Optional<TensorBlob> blob = tensor(name);
        if (blob.isEmpty()) throw new java.io.IOException("tensor not found: " + name);
        TensorBlob b = blob.get();
        GgmlQuantType qt = GgmlQuantType.fromId(b.ggmlType);
        if (qt.quantized()) {
            // 量化张量不能按行随机读 —— 退回整表（调用方需控制预算）。
            float[] all = floats(name);
            int off = (int) (row * rowElems);
            if (off + rowElems > all.length) {
                return new float[Math.max(0, all.length - off)];
            }
            return java.util.Arrays.copyOfRange(all, off, off + rowElems);
        }
        // 非量化：直接 seek 读这一行。
        int bytesPerElem = bytesPerElem(qt);
        long absOff = dataStartOffset() + b.offset + row * rowElems * bytesPerElem;
        byte[] raw = new byte[rowElems * bytesPerElem];
        readAt(absOff, raw);
        float[] out = new float[rowElems];
        java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < rowElems; i++) {
            if (qt == GgmlQuantType.F16) {
                out[i] = halfToFloat(bb.getShort());
            } else if (qt == GgmlQuantType.BF16) {
                int bits = (bb.getShort() & 0xffff) << 16;
                out[i] = Float.intBitsToFloat(bits);
            } else {
                out[i] = bb.getFloat();
            }
        }
        return out;
    }

    /**
     * 直接从内存映射的原始字节做矩阵-向量乘（不解量化成 float[]）。
     *
     * <p><b>y[r] = dot(W[r], x)，W 是 [nRows, rowElems] 的行主序张量。</b></p>
     *
     * <p>★ 为什么需要这个方法 ★</p>
     *
     * <p>GGUF 里权重是 BF16（2 字节）。整表解成 {@code float[]} 是
     * 4 字节 —— 1.5GB 的模型解出来 3GB，堆根本装不下。
     * 而逐层 {@code floats()} 读回来又要反复分配 / 释放。</p>
     *
     * <p>这里直接在 mmap 的字节上算点积，边解边算：
     * 堆占用 0，内存由 OS page cache 管理，重复访问同一层时是热的。</p>
     *
     * @param name      张量名
     * @param x         输入向量（长度 = rowElems）
     * @param rowElems  每行元素个数
     * @param nRows     行数（输出维度）
     * @return 输出向量（长度 = nRows）
     */
    public float[] matvecDirect(String name, float[] x, int rowElems, int nRows)
            throws Exception {
        Optional<TensorBlob> blob = tensor(name);
        if (blob.isEmpty()) throw new java.io.IOException("tensor not found: " + name);
        TensorBlob b = blob.get();
        GgmlQuantType qt = GgmlQuantType.fromId(b.ggmlType);
        if (qt.quantized()) {
            // 量化格式没有直算路径 —— 退回整表读。
            float[] all = floats(name);
            float[] out = new float[nRows];
            for (int r = 0; r < nRows; r++) {
                double acc = 0;
                int base = r * rowElems;
                for (int i = 0; i < rowElems && base + i < all.length; i++) {
                    acc += (double) all[base + i] * x[i];
                }
                out[r] = (float) acc;
            }
            return out;
        }
        int bpe = bytesPerElem(qt);
        float[] out = new float[nRows];
        long baseOff = dataStartOffset() + b.offset;

        // ★ 真 mmap 路径 ★
        //   用 MappedByteBuffer 直接映射整个文件，OS 按需换页。
        //   之前用 FileChannel.read() 是**同步拷贝**到堆缓冲 —— 每生成一个
        //   token 就要把 1.5GB 的权重全部从 page cache 拷一遍，
        //   实测 ~15s/token，110 题根本跑不完。
        //   映射之后是零拷贝：只把需要的字节解码成 float。
        java.nio.ByteBuffer mapped = mappedBuffer();
        if (mapped != null) {
            long endOff = baseOff + (long) nRows * rowElems * bpe;
            if (endOff <= mapped.capacity()) {
                // ★ 按行分片并行 ★
                //   单线程解 bf16 是纯 CPU 的标量循环 —— 12 核机器上只用 1 核，
                //   实测 ~25s/题。按输出行切成 N 份，每份一个线程，
                //   同一个 mmap buffer 读不同区间，无锁无竞争。
                decodeMatvecParallel(mapped, baseOff, x, out, rowElems, nRows, qt);
                return out;
            }
        }
        if (channel == null) {
            // 无 mmap 通道：读整块再算。
            byte[] raw = new byte[nRows * rowElems * bpe];
            readAt(baseOff, raw);
            decodeMatvec(raw, x, out, rowElems, nRows, qt);
            return out;
        }
        // ★ 兜底：按行分块读进一个小缓冲，边解边算 ★
        final int ROWS_PER_BLOCK = 256;
        byte[] block = new byte[ROWS_PER_BLOCK * rowElems * bpe];
        for (int r0 = 0; r0 < nRows; r0 += ROWS_PER_BLOCK) {
            int cnt = Math.min(ROWS_PER_BLOCK, nRows - r0);
            int bytes = cnt * rowElems * bpe;
            java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(block, 0, bytes)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN);
            long p = baseOff + (long) r0 * rowElems * bpe;
            while (bb.hasRemaining()) {
                int n = channel.read(bb, p);
                if (n < 0) throw new java.io.EOFException("GGUF 读到文件尾");
                p += n;
            }
            decodeMatvec(block, x, out, rowElems, cnt, qt, r0);
        }
        return out;
    }

    /**
     * 把整个 GGUF 文件映射进内存（只映射一次，之后复用）。
     *
     * @return 映射后的 buffer；失败返回 null
     */
    private synchronized java.nio.ByteBuffer mappedBuffer() {
        if (mapped != null) return mapped;
        if (mappedFailed) return null;
        try {
            try (java.nio.channels.FileChannel fc = java.nio.channels.FileChannel.open(
                    path, java.nio.file.StandardOpenOption.READ)) {
                java.nio.MappedByteBuffer mb = fc.map(
                        java.nio.channels.FileChannel.MapMode.READ_ONLY, 0, fc.size());
                mb.order(java.nio.ByteOrder.LITTLE_ENDIAN);
                mapped = mb;
            }
        } catch (Throwable t) {
            mappedFailed = true;
            mapped = null;
        }
        return mapped;
    }

    /** 把原始字节解成 float 并做 matvec。 */
    private static void decodeMatvec(byte[] raw, float[] x, float[] out,
                                    int rowElems, int nRows, GgmlQuantType qt) {
        decodeMatvec(raw, x, out, rowElems, nRows, qt, 0);
    }

    private static void decodeMatvec(byte[] raw, float[] x, float[] out,
                                     int rowElems, int nRows, GgmlQuantType qt, int outOffset) {
        java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < nRows; r++) {
            double acc = 0;
            for (int i = 0; i < rowElems; i++) {
                float w;
                if (qt == GgmlQuantType.F16) {
                    w = halfToFloat(bb.getShort());
                } else if (qt == GgmlQuantType.BF16) {
                    int bits = (bb.getShort() & 0xffff) << 16;
                    w = Float.intBitsToFloat(bits);
                } else if (qt == GgmlQuantType.F64) {
                    w = (float) bb.getDouble();
                } else {
                    w = bb.getFloat();
                }
                acc += (double) w * x[i];
            }
            out[outOffset + r] = (float) acc;
        }
    }

    /**
     * 从内存映射的 buffer 里做 matvec（<b>零拷贝</b>）。
     *
     * <p>直接按绝对偏移读 bf16/f16，边解边算，不产生中间数组。</p>
     */
    private static void decodeMatvec(java.nio.ByteBuffer bb, long absOff,
                                     float[] x, float[] out,
                                     int rowElems, int nRows, GgmlQuantType qt) {
        decodeMatvec(bb, absOff, x, out, rowElems, nRows, qt, 0);
    }

    /** 带输出偏移的版本（并行分片时用）。 */
    private static void decodeMatvec(java.nio.ByteBuffer bb, long absOff,
                                     float[] x, float[] out,
                                     int rowElems, int nRows, GgmlQuantType qt,
                                     int outOffset) {
        final int bpe = bytesPerElem(qt);
        // ★ 把 dtype 分支提到最外层 ★
        //   内层循环里每次都判一次 qt/bpe，JIT 只能部分消除，
        //   实测能差 2~3 倍。这里按 dtype 拆成三个专用循环。
        if (bpe == 2 && qt == GgmlQuantType.BF16) {
            decodeBf16(bb, absOff, x, out, rowElems, nRows, outOffset);
            return;
        }
        if (bpe == 2) {
            decodeF16(bb, absOff, x, out, rowElems, nRows, outOffset);
            return;
        }
        if (bpe == 8) {
            decodeF64(bb, absOff, x, out, rowElems, nRows, outOffset);
            return;
        }
        decodeF32(bb, absOff, x, out, rowElems, nRows, outOffset);
    }

    /** BF16 专用路径（Qwen3 / DeepSeek 的权重格式）。 */
    private static void decodeBf16(java.nio.ByteBuffer bb, long absOff,
                                   float[] x, float[] out, int rowElems, int nRows, int outOffset) {
        int p = (int) absOff;
        for (int r = 0; r < nRows; r++) {
            float acc = 0f;
            for (int i = 0; i < rowElems; i++) {
                short raw = bb.getShort(p);
                acc += Float.intBitsToFloat((raw & 0xffff) << 16) * x[i];
                p += 2;
            }
            out[outOffset + r] = acc;
        }
    }

    /** F16 专用路径。 */
    private static void decodeF16(java.nio.ByteBuffer bb, long absOff,
                                  float[] x, float[] out, int rowElems, int nRows, int outOffset) {
        int p = (int) absOff;
        for (int r = 0; r < nRows; r++) {
            float acc = 0f;
            for (int i = 0; i < rowElems; i++) {
                acc += halfToFloat(bb.getShort(p)) * x[i];
                p += 2;
            }
            out[outOffset + r] = acc;
        }
    }

    /** F64 专用路径。 */
    private static void decodeF64(java.nio.ByteBuffer bb, long absOff,
                                  float[] x, float[] out, int rowElems, int nRows, int outOffset) {
        int p = (int) absOff;
        for (int r = 0; r < nRows; r++) {
            float acc = 0f;
            for (int i = 0; i < rowElems; i++) {
                acc += (float) bb.getDouble(p) * x[i];
                p += 8;
            }
            out[outOffset + r] = acc;
        }
    }

    /** F32 专用路径。 */
    private static void decodeF32(java.nio.ByteBuffer bb, long absOff,
                                  float[] x, float[] out, int rowElems, int nRows, int outOffset) {
        int p = (int) absOff;
        for (int r = 0; r < nRows; r++) {
            float acc = 0f;
            for (int i = 0; i < rowElems; i++) {
                acc += bb.getFloat(p) * x[i];
                p += 4;
            }
            out[outOffset + r] = acc;
        }
    }

    /**
     * 按输出行分片，把 matvec 拆到多个线程上跑。
     *
     * <p>用的是 {@link java.util.concurrent.ForkJoinPool#commonPool()} ——
     * 共享池，不用自己建线程池（评测脚本会并发跑多个格式，
     * 自己建池会互相抢核）。</p>
     *
     * <p>行数太少时（{@code nRows < 64}）不并行 —— 任务切分开销
     * 大于收益。</p>
     */
    private static void decodeMatvecParallel(java.nio.ByteBuffer bb, long absOff,
                                             float[] x, float[] out,
                                             int rowElems, int nRows, GgmlQuantType qt) {
        int threads = Math.min(Runtime.getRuntime().availableProcessors(), 8);
        if (threads <= 1 || nRows < 64) {
            decodeMatvec(bb, absOff, x, out, rowElems, nRows, qt);
            return;
        }
        final int chunk = (nRows + threads - 1) / threads;
        final long off = absOff;
        java.util.concurrent.ForkJoinPool pool = java.util.concurrent.ForkJoinPool.commonPool();
        java.util.List<java.util.concurrent.RecursiveAction> tasks = new java.util.ArrayList<>();
        for (int r0 = 0; r0 < nRows; r0 += chunk) {
            final int start = r0;
            final int cnt = Math.min(chunk, nRows - r0);
            java.util.concurrent.RecursiveAction task = new java.util.concurrent.RecursiveAction() {
                @Override protected void compute() {
                    decodeMatvec(bb, off + (long) start * rowElems * bytesPerElem(qt),
                            x, out, rowElems, cnt, qt, start);
                }
            };
            task.fork();
            tasks.add(task);
        }
        for (java.util.concurrent.RecursiveAction t : tasks) {
            try {
                t.join();
            } catch (Throwable ignored) {
            }
        }
    }

    /** 从文件的绝对偏移读 len 字节（优先用 mmap 映射）。 */
    private void readAt(long absOff, byte[] buf) throws Exception {
        java.nio.ByteBuffer mb = mappedBuffer();
        if (mb != null && absOff + buf.length <= mb.capacity()) {
            for (int i = 0; i < buf.length; i++) {
                buf[i] = mb.get((int) absOff + i);
            }
            return;
        }
        if (channel != null) {
            java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(buf);
            long p = absOff;
            while (bb.hasRemaining()) {
                int n = channel.read(bb, p);
                if (n < 0) throw new java.io.EOFException("GGUF 读到文件尾");
                p += n;
            }
            return;
        }
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(path.toFile(), "r")) {
            raf.seek(absOff);
            raf.readFully(buf);
        }
    }

    /**
     * 每个元素的字节数。
     *
     * <p>★ F16 / BF16 是 2 字节 ★ —— 忘了这一点会按 4 字节读，
     * 读到的是错位的垃圾数据（表现为推理输出乱码）。</p>
     */
    private static int bytesPerElem(GgmlQuantType qt) {
        switch (qt) {
            case F64:
            case I64:
                return 8;
            case F32:
            case I32:
                return 4;
            case F16:
            case BF16:
            case I16:
                return 2;
            default:
                return 1;
        }
    }

    /** GGUF 张量数据区的起始偏移（对齐后）。 */
    private long dataStartOffset() {
        return dataStartOffset;
    }

    /**
     * 读取 GGUF 张量的<b>连续若干行</b>（行主序）。
     *
     * <p>用于分块计算 lm_head（151936 × 1024 = 622MB）这类超大张量的
     * 矩阵-向量乘：按块读，读一块算一块，峰值内存只有一块。</p>
     */
    public float[] floatRows(String name, long startRow, int rowCount, int rowElems)
            throws Exception {
        Optional<TensorBlob> blob = tensor(name);
        if (blob.isEmpty()) throw new java.io.IOException("tensor not found: " + name);
        TensorBlob b = blob.get();
        GgmlQuantType qt = GgmlQuantType.fromId(b.ggmlType);
        if (qt.quantized()) {
            float[] all = floats(name);
            long off = startRow * rowElems;
            int from = (int) Math.min(Math.max(0, off), all.length);
            int to = (int) Math.min(off + (long) rowCount * rowElems, all.length);
            return to > from ? java.util.Arrays.copyOfRange(all, from, to) : new float[0];
        }
        int bytesPerElem = bytesPerElem(qt);
        long absOff = dataStartOffset() + b.offset + startRow * rowElems * bytesPerElem;
        byte[] raw = new byte[rowCount * rowElems * bytesPerElem];
        readAt(absOff, raw);
        float[] out = new float[rowCount * rowElems];
        java.nio.ByteBuffer bb = java.nio.ByteBuffer.wrap(raw)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < out.length; i++) {
            if (qt == GgmlQuantType.F16) {
                out[i] = halfToFloat(bb.getShort());
            } else if (qt == GgmlQuantType.BF16) {
                int bits = (bb.getShort() & 0xffff) << 16;
                out[i] = Float.intBitsToFloat(bits);
            } else {
                out[i] = bb.getFloat();
            }
        }
        return out;
    }

    /** IEEE 754 half -> float。 */
    private static float halfToFloat(short h) {
        int bits = (h & 0x7fff) << 13;
        int exp = (h & 0x7c00) >> 10;
        int mant = h & 0x03ff;
        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(bits << 16);
            return (float) (mant / 1024.0 * Math.pow(2, -14));
        } else if (exp == 0x1f) {
            return Float.intBitsToFloat((bits | 0x7c00) << 16);
        }
        return Float.intBitsToFloat((bits | ((exp + 112) << 10)) << 16);
    }

    /** 设置反量化缓存上限（字节）。 */
    public LlamaModel floatCacheBudget(long bytes) {
        this.floatCacheBudgetBytes = bytes;
        return this;
    }

    /** 当前反量化缓存占用字节数。 */
    public long floatCacheBytes() { return floatCacheBytes; }

    public Path path() { return path; }
    public LlamaHParams hparams() { return hparams; }
    public Map<String, Object> metadata() { return metadata; }
    public Map<String, TensorBlob> tensors() { return tensors; }
    public int ggufVersion() { return ggufVersion; }
    public int tensorCount() { return tensors.size(); }

    public Optional<TensorBlob> tensor(String name) {
        return Optional.ofNullable(tensors.get(name));
    }

    public synchronized float[] floats(String name) throws Exception {
        float[] c = floatCache.get(name);
        if (c != null) return c;
        // 先看 TensorBlob 里有没有加载时带过来的（loader 已按预算决定）
        Optional<TensorBlob> blob = tensor(name);
        float[] loaded;
        if (blob.isPresent() && blob.get().floats != null) {
            loaded = blob.get().floats;
        } else {
            loaded = GgufModelLoader.loadFloatTensor(path.toFile(), name);
        }
        // ★ 守预算：装不下就不缓存（下次重新读）★
        long need = (long) loaded.length * 4L;
        if (floatCacheBudgetBytes > 0 && need <= floatCacheBudgetBytes) {
            if (floatCacheBytes + need > floatCacheBudgetBytes) {
                floatCache.clear();
                floatCacheBytes = 0;
            }
            floatCache.put(name, loaded);
            floatCacheBytes += need;
        }
        return loaded;
    }

    public Map<String, Object> summary() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("path", path.toString());
        m.put("version", ggufVersion);
        m.put("tensor_count", tensors.size());
        m.putAll(hparams.toMap());
        return m;
    }
}
