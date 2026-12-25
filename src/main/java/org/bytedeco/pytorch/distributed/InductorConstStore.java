/*
 * ★★★ 磁盘后备的常量存储（Constant Store）★★★
 *
 * <p><b>为什么需要它</b>
 * <p>一个 0.6B 的模型权重约 1.5GB。早期实现把这些常量以
 * {@code byte[]} 的形式全部放在 Java 堆里：
 * <pre>
 *   Map&lt;String, byte[]&gt; constantBytes   // 1.5GB 堆
 *   → writeConstantsBlob() 再读一遍        // 又一份 1.5GB 堆
 *   → ZipOutputStream 再缓冲一次
 * </pre>
 * 结果就是 JVM 在打包阶段被内核 SIGKILL（静默死亡，日志停在
 * "生成 .wrapper.so" 之后就再无输出）。
 *
 * <p><b>本类的做法</b>
 * <p>常量在**捕获阶段就流式写到磁盘文件**，堆里只保留
 * (名字 → 偏移 / 长度) 的索引。整个流程的最大堆占用
 * 变成「单个常量的大小」，而不是「所有常量之和」。
 *
 * <p><b>布局兼容性</b>
 * <p>文件布局与 Python 官方 {@code torch/_inductor/codecache.py}
 * 完全一致：每个常量占 {@code data_size} 字节，
 * {@code data_size} 按 64 字节（{@code AOTI_CONST_ALIGNMENT}）向上对齐，
 * 常量之间不留额外空隙。运行期 {@code load_constants} 依赖这个步进。
 *
 * <p><b>顺序保证</b>
 * <p>本类按写入顺序记录索引；{@code InductorGraphCapture} 里
 * {@code ir.constants} 是 {@code LinkedHashMap}，插入顺序与写入顺序
 * 一致，所以磁盘布局与 {@code aoti_consts[]} 常量表的顺序天然对齐。
 */
package org.bytedeco.pytorch.distributed;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.*;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 只追加（append-only）的磁盘常量存储。
 *
 * <p>用法：
 * <pre>
 *   InductorConstStore store = InductorConstStore.open(dir, "model");
 *   long off = store.append("tensor_constant_0", bytes);
 *   ...
 *   store.close();
 * </pre>
 */
public final class InductorConstStore implements AutoCloseable {

    /** 单个常量的元信息。 */
    public static final class Entry {
        /** 在 blob 文件里的起始偏移（已含 64 字节对齐）。 */
        public final long offset;
        /** 有效数据长度（不含对齐填充）。 */
        public final int size;
        /** 对齐后的槽位长度（= AOTI 常量表里的 data_size）。 */
        public final int paddedSize;

        Entry(long offset, int size, int paddedSize) {
            this.offset = offset;
            this.size = size;
            this.paddedSize = paddedSize;
        }
    }

    /** AOTI 常量对齐粒度（字节）。 */
    public static final int ALIGNMENT = 64;

    private final File file;
    private final OutputStream out;
    private final Map<String, Entry> index = new LinkedHashMap<>();
    private long position;
    private boolean closed;

    private InductorConstStore(File file, OutputStream out) {
        this.file = file;
        this.out = out;
    }

    /**
     * 在 {@code dir} 下打开一个名为 {@code <prefix>.constants.bin} 的存储。
     *
     * @param dir    目录（不存在则创建）
     * @param prefix 文件名前缀
     */
    public static InductorConstStore open(File dir, String prefix) throws IOException {
        if (!dir.exists() && !dir.mkdirs()) {
            throw new IOException("无法创建目录: " + dir.getAbsolutePath());
        }
        File f = new File(dir, prefix + ".constants.bin");
        OutputStream out = new BufferedOutputStream(
                new FileOutputStream(f), 1 << 20);
        return new InductorConstStore(f, out);
    }

    /** blob 文件路径。 */
    public File file() {
        return file;
    }

    /** 已写入的字节总数（含对齐填充）。 */
    public long size() {
        return position;
    }

    /** 常量个数。 */
    public int count() {
        return index.size();
    }

    /** 查某个常量的元信息。 */
    public Entry get(String name) {
        return index.get(name);
    }

    /** 迭代所有常量（按写入顺序）。 */
    public Iterable<Map.Entry<String, Entry>> entries() {
        return index.entrySet();
    }

    /**
     * 把缓冲区里的数据刷到磁盘。
     *
     * <p>★ 读取 blob 之前必须调用 ★
     * 输出流是 {@code BufferedOutputStream}（1MB 缓冲），捕获阶段最后
     * 写入的数据可能还留在缓冲里。不 flush 就去读文件，会读到**残缺的**
     * 内容（最坏是 0 字节），而且肉眼看磁盘上的文件大小是对的，
     * 非常难查。
     */
    public void flush() throws IOException {
        if (out != null) {
            out.flush();
        }
    }

    /**
     * 追加一个常量。
     *
     * @param name 常量名（必须唯一）
     * @param data 数据（小端原样）
     * @return 该常量的元信息
     */
    public Entry append(String name, byte[] data) throws IOException {
        if (data == null) {
            throw new IOException("常量数据为 null: " + name);
        }
        return append(name, data, 0, data.length);
    }

    /**
     * 追加一个常量的片段（用于分块写入，避免大数组）。
     *
     * @param name   常量名
     * @param buf    源缓冲
     * @param off    源起始偏移
     * @param len    长度
     */
    public Entry append(String name, byte[] buf, int off, int len)
            throws IOException {
        ensureOpen();
        if (index.containsKey(name)) {
            throw new IOException("常量名重复: " + name);
        }
        // 先对齐：保证每个常量的起始偏移是 64 的整数倍
        int pad = (int) ((ALIGNMENT - (position % ALIGNMENT)) % ALIGNMENT);
        if (pad > 0) {
            out.write(new byte[pad]);
            position += pad;
        }
        long offset = position;
        out.write(buf, off, len);
        position += len;
        int padded = ((len + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT;
        Entry e = new Entry(offset, len, padded);
        index.put(name, e);
        return e;
    }

    /**
     * 分块写入器：把一个常量的数据写到给定的输出流。
     *
     * <p>用于超大常量（几百 MB 的 embedding 表）—— 全程不落地到堆里的
     * 大 {@code byte[]}。
     */
    public interface ChunkWriter {
        /**
         * 写入恰好 {@code length} 字节。
         *
         * @param out    目标流（由 store 管理，不要关闭）
         * @param length 总字节数
         */
        void writeTo(OutputStream out, long length) throws IOException;
    }

    /**
     * 追加一个常量，数据由 {@link ChunkWriter} 流式产生。
     *
     * <p>这是大权重（几百 MB 的 embedding）唯一安全的写法：
     * 堆占用是「一个 chunk」而不是「整个张量」。
     *
     * @param name   常量名
     * @param length 数据长度
     * @param writer 分块写入器
     */
    public Entry appendStreaming(String name, long length, ChunkWriter writer)
            throws IOException {
        ensureOpen();
        if (index.containsKey(name)) {
            throw new IOException("常量名重复: " + name);
        }
        int pad = (int) ((ALIGNMENT - (position % ALIGNMENT)) % ALIGNMENT);
        if (pad > 0) {
            out.write(new byte[pad]);
            position += pad;
        }
        long offset = position;
        writer.writeTo(out, length);
        position += length;
        int padded = (int) (((length + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT);
        Entry e = new Entry(offset, (int) length, padded);
        index.put(name, e);
        return e;
    }

    /**
     * 追加一个常量，数据来自流（**不**在堆里缓存整个张量）。
     *
     * <p>这是大权重（几百 MB 的 embedding）唯一安全的写法。
     *
     * @param name   常量名
     * @param src    数据源（调用方负责关闭）
     * @param length 数据长度
     */
    public Entry appendFromStream(String name, java.io.InputStream src,
                                   long length) throws IOException {
        ensureOpen();
        if (index.containsKey(name)) {
            throw new IOException("常量名重复: " + name);
        }
        int pad = (int) ((ALIGNMENT - (position % ALIGNMENT)) % ALIGNMENT);
        if (pad > 0) {
            out.write(new byte[pad]);
            position += pad;
        }
        long offset = position;
        byte[] buf = new byte[1 << 20];
        long remaining = length;
        while (remaining > 0) {
            int want = (int) Math.min(buf.length, remaining);
            int n = src.read(buf, 0, want);
            if (n <= 0) {
                break;
            }
            out.write(buf, 0, n);
            remaining -= n;
            position += n;
        }
        if (remaining > 0) {
            throw new IOException("常量数据不足: " + name
                    + "（缺 " + remaining + " 字节）");
        }
        int padded = (int) (((length + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT);
        Entry e = new Entry(offset, (int) length, padded);
        index.put(name, e);
        return e;
    }

    private void ensureOpen() throws IOException {
        if (closed) {
            throw new IOException("常量存储已关闭");
        }
    }

    /** 关闭并落盘。 */
    @Override
    public void close() throws IOException {
        if (closed) {
            return;
        }
        closed = true;
        out.flush();
        out.close();
    }
}
