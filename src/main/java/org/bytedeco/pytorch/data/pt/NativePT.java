package org.bytedeco.pytorch.data.pt;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.data.pickle.Pickle;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import java.util.zip.ZipOutputStream;

/**
 * PyTorch **原生 pickle** 模型文件（{@code torch.save} 的输出）的读写器。
 *
 * <p>与 {@link PT} 处理的是同一类文件，但定位不同：</p>
 * <ul>
 *   <li>{@code PT} 面向「张量容器」：把文件里的所有张量平铺成
 *       {@code name -> TensorData}，适合 safetensors 互转。</li>
 *   <li>{@code NativePT} 面向「模型对象」：完整保留 Python 的
 *       {@code nn.Module} 结构（类名、_modules 层级、_parameters、
 *       _buffers、超参数字段），既能<b>读</b>出结构，也能<b>写</b>出
 *       Python {@code torch.load()} 能直接还原的 {@code .pt}。</li>
 * </ul>
 *
 * <p><b>文件格式</b>（{@code torch.save(model)}，zip 序列化）：</p>
 * <pre>
 *   model/data.pkl        Python pickle（协议 2），描述对象结构
 *   model/byteorder       "little"
 *   model/version         2
 *   model/data/0          第 0 个 storage 的原始字节
 *   model/data/1          ...
 * </pre>
 *
 * <p>关键点：pickle 里张量不是直接存值，而是通过
 * {@code torch._utils._rebuild_tensor_v2} 从「外部 storage」重建的，
 * storage 引用由 persistent id（{@code ('storage', dtype, key, loc, numel)}）
 * 指向 {@code data/N} 文件。</p>
 *
 * <p>本类不依赖 Python，也不执行任何反序列化代码，只做安全的结构解析。</p>
 */
public final class NativePT {

    private NativePT() {}

    // ------------------------------------------------------------------
    // 公开 API
    // ------------------------------------------------------------------

    /**
     * 读取原生 {@code .pt} 文件的完整结构。
     *
     * @param file {@code .pt} 文件
     * @return 模型结构描述
     * @throws IOException 文件不存在或格式非法
     */
    public static NativeModel load(File file) throws IOException {
        if (!file.exists()) throw new IOException("PT 文件不存在: " + file);

        // ---- 1. 读 ZIP（不能用 ZipInputStream：torch.save 用 STORED + data descriptor）----
        //
        // ★ 工业级：storage 数据用 MappedByteBuffer 内存映射，**不把整个文件读进堆内存**。
        //   旧实现把整个 .pt（模型可达数 GB）读成 Map<String, byte[]>，
        //   在读一个 951MB 的 Qwen 权重时就已被 OOM 杀掉。
        Map<String, byte[]> contents = new LinkedHashMap<>();
        Map<String, MappedByteBuffer> mapped = new LinkedHashMap<>();

        List<ZipEntryLoc> entries = readCentralDirectory(file);
        boolean isZip = !entries.isEmpty();
        if (isZip) {
            for (ZipEntryLoc loc : entries) {
                String name = loc.name;
                if (name.endsWith("/")) continue;
                // storage（data/N）走内存映射；控制文件（data.pkl / byteorder / version）读进内存
                if (name.contains("/data/") || name.startsWith("data/")) {
                    try {
                        MappedByteBuffer mb = mapEntry(file, loc);
                        if (mb != null) {
                            mapped.put(name, mb);
                            continue;
                        }
                    } catch (IOException ignored) {
                        // 映射失败则回退到普通读取
                    }
                }
                contents.put(name, readEntryAt(file, loc));
            }
        }

        // 裸 pickle（老格式，非 ZIP）
        if (!isZip) {
            contents.put("", Files.readAllBytes(file.toPath()));
        }

        String root = findRoot(contents.keySet(), mapped.keySet());
        byte[] pkl = contents.get(root + "data.pkl");
        if (pkl == null) {
            // 可能是「裸 pickle」格式（老版 _use_new_zipfile_serialization=False）
            pkl = contents.get("");
            if (pkl == null) throw new IOException("PT 文件里找不到 data.pkl: " + file);
            root = "";
        }

        // ---- 2. storage 数据（data/N）----
        Map<String, Object> storages = new LinkedHashMap<>();
        List<String> dataNames = new ArrayList<>();
        for (String name : concatKeys(contents.keySet(), mapped.keySet())) {
            if (name.startsWith(root + "data/") && !name.endsWith("/")) {
                dataNames.add(name);
            }
        }
        // 按数字排序，保证 data/2 < data/10
        dataNames.sort((a, b) -> {
            try {
                return Integer.compare(
                        Integer.parseInt(a.substring(a.lastIndexOf('/') + 1)),
                        Integer.parseInt(b.substring(a.lastIndexOf('/') + 1)));
            } catch (NumberFormatException ex) {
                return a.compareTo(b);
            }
        });
        for (String n : dataNames) {
            String key = n.substring(root.length() + "data/".length());
            byte[] inline = contents.get(n);
            MappedByteBuffer mm = mapped.get(n);
            if (mm != null) {
                storages.put(key, mm);
            } else if (inline != null) {
                storages.put(key, inline);
            }
        }

        // ---- 3. 解析 pickle ----
        Object root0 = Pickle.loads(pkl);

        NativeModel model = new NativeModel();
        model.pickleProtocol = pkl.length > 1 ? (pkl[1] & 0xff) : 2;
        model.storages = storages;
        model.byteOrder = "little";
        byte[] bo = contents.get(root + "byteorder");
        if (bo != null) model.byteOrder = new String(bo, StandardCharsets.US_ASCII).trim();

        // ---- 4. 把 pickle 树转成 ModelNode 树 ----
        NodeBuilder builder = new NodeBuilder(storages);
        model.root = builder.build(root0);

        return model;
    }

    /** 读取原生 {@code .pt} 文件（路径形式）。 */
    public static NativeModel load(String path) throws IOException {
        return load(new File(path));
    }

    /**
     * 逐张量回调：接收解析出的一个张量。
     *
     * <p>用于<b>流式回填</b>：解析一个、回填一个、立刻释放一个，
     * 这样 Java 堆的峰值只与<b>单个最大张量</b>相关，
     * 而不是与整个模型的总大小相关。</p>
     */

    /**
     * 逐张量回调：接收解析出的一个张量。
     *
     * <p>用于<b>流式回填</b>：解析一个、回填一个、立刻释放一个，
     * 这样 Java 堆的峰值只与<b>单个最大张量</b>相关，
     * 而不是与整个模型的总大小相关。</p>
     */
    public interface TensorVisitor {
        /**
         * 处理一个张量。
         *
         * @param name  张量名（点号路径）
         * @param data  张量数据
         * @return 是否继续
         */
        boolean visit(String name, PT.TensorData data);
    }

    /**
     * <b>流式</b>读取：逐个解析张量并回调，解析完立刻释放。
     *
     * <p><b>为什么需要</b>：非流式的 {@link #loadTensors(File)} 会把
     * 所有张量同时展开成 Java 数组并全部留在堆里。
     * 一个 0.5B 模型的 BF16 权重是 1.3 亿元素 ≈ 260MB，
     * 全部张量加起来堆占用轻易上 GB 级，
     * 再叠加上 native Tensor 与 MPS 模型就会耗尽统一内存。</p>
     *
     * <p>本方法配合 mmap 的 storage（数据在页缓存里），
     * 堆峰值 ≈ 单个最大张量的展开大小。</p>
     *
     * @param file    {@code .pt} 文件
     * @param visitor 回调
     * @return 实际访问的张量个数
     */
    public static int streamTensors(File file, TensorVisitor visitor) throws IOException {
        if (!file.exists()) throw new IOException("PT 文件不存在: " + file);

        Map<String, byte[]> contents = new LinkedHashMap<>();
        Map<String, MappedByteBuffer> mapped = new LinkedHashMap<>();

        List<ZipEntryLoc> entries = readCentralDirectory(file);
        boolean isZip = !entries.isEmpty();
        if (isZip) {
            for (ZipEntryLoc loc : entries) {
                String name = loc.name;
                if (name.endsWith("/")) continue;
                if (name.contains("/data/") || name.startsWith("data/")) {
                    try {
                        MappedByteBuffer mb = mapEntry(file, loc);
                        if (mb != null) {
                            mapped.put(name, mb);
                            continue;
                        }
                    } catch (IOException ignored) {
                        // 回退到普通读取
                    }
                }
                contents.put(name, readEntryAt(file, loc));
            }
        }
        if (!isZip) {
            contents.put("", Files.readAllBytes(file.toPath()));
        }

        String root = findRoot(contents.keySet(), mapped.keySet());
        byte[] pkl = contents.get(root + "data.pkl");
        if (pkl == null) {
            pkl = contents.get("");
            if (pkl == null) throw new IOException("PT 文件里找不到 data.pkl: " + file);
            root = "";
        }

        Map<String, Object> storages = new LinkedHashMap<>();
        List<String> dataNames = new ArrayList<>();
        for (String name : concatKeys(contents.keySet(), mapped.keySet())) {
            if (name.startsWith(root + "data/") && !name.endsWith("/")) {
                dataNames.add(name);
            }
        }
        for (String n : dataNames) {
            String key = n.substring(root.length() + "data/".length());
            MappedByteBuffer mm = mapped.get(n);
            byte[] inline = contents.get(n);
            if (mm != null) storages.put(key, mm);
            else if (inline != null) storages.put(key, inline);
        }

        Object root0 = Pickle.loads(pkl);

        // ★ 流式构建：NodeBuilder 在回调时立刻通知访问者，
        //   且**不累积**张量（堆峰值只与单个最大张量相关）★
        final int[] count = {0};
        NodeBuilder builder = new NodeBuilder(storages, /*metadataOnly=*/false,
                /*streaming=*/true) {
            @Override
            void onTensor(String name, PT.TensorData td) {
                if (td == null) return;
                count[0]++;
                if (!visitor.visit(name, td)) {
                    throw new StopStreamingException();
                }
            }
        };
        try {
            builder.build(root0);
        } catch (StopStreamingException stop) {
            // 访问者主动终止，正常
        }
        return count[0];
    }

    /** 流式遍历被访问者中断时抛出（内部控制流）。 */
    static final class StopStreamingException extends RuntimeException {
        StopStreamingException() { super(null, null, false, false); }
    }

    /**
     * <b>轻量</b>读取：只解析结构与张量<b>元信息</b>，不展开 storage 数据。
     *
     * <p>用于「验证文件能不能解析、张量数对不对」的场景。
     * 一个 0.5B 模型的 BF16 权重有 1.3 亿元素，
     * 完整解析会把它们展开成 Java 数组（堆占用上 GB 级），
     * 与随后的权重回填叠加就会 OOM。</p>
     *
     * @param file {@code .pt} 文件
     * @return 元信息模型（张量的 {@code array} 为空数组，仅形状 / dtype 有效）
     */
    public static NativeModel loadMetadata(File file) throws IOException {
        if (!file.exists()) throw new IOException("PT 文件不存在: " + file);

        Map<String, byte[]> contents = new LinkedHashMap<>();
        Map<String, MappedByteBuffer> mapped = new LinkedHashMap<>();

        List<ZipEntryLoc> entries = readCentralDirectory(file);
        boolean isZip = !entries.isEmpty();
        if (isZip) {
            for (ZipEntryLoc loc : entries) {
                String name = loc.name;
                if (name.endsWith("/")) continue;
                if (name.contains("/data/") || name.startsWith("data/")) {
                    try {
                        MappedByteBuffer mb = mapEntry(file, loc);
                        if (mb != null) {
                            mapped.put(name, mb);
                            continue;
                        }
                    } catch (IOException ignored) {
                        // 回退到普通读取
                    }
                }
                contents.put(name, readEntryAt(file, loc));
            }
        }
        if (!isZip) {
            contents.put("", Files.readAllBytes(file.toPath()));
        }

        String root = findRoot(contents.keySet(), mapped.keySet());
        byte[] pkl = contents.get(root + "data.pkl");
        if (pkl == null) {
            pkl = contents.get("");
            if (pkl == null) throw new IOException("PT 文件里找不到 data.pkl: " + file);
            root = "";
        }

        Map<String, Object> storages = new LinkedHashMap<>();
        List<String> dataNames = new ArrayList<>();
        for (String name : concatKeys(contents.keySet(), mapped.keySet())) {
            if (name.startsWith(root + "data/") && !name.endsWith("/")) {
                dataNames.add(name);
            }
        }
        for (String n : dataNames) {
            String key = n.substring(root.length() + "data/".length());
            MappedByteBuffer mm = mapped.get(n);
            byte[] inline = contents.get(n);
            if (mm != null) storages.put(key, mm);
            else if (inline != null) storages.put(key, inline);
        }

        Object root0 = Pickle.loads(pkl);

        NativeModel model = new NativeModel();
        model.pickleProtocol = pkl.length > 1 ? (pkl[1] & 0xff) : 2;
        model.storages = storages;
        model.byteOrder = "little";
        byte[] bo = contents.get(root + "byteorder");
        if (bo != null) model.byteOrder = new String(bo, StandardCharsets.US_ASCII).trim();

        // ★ 元数据模式：不展开 storage 数据 ★
        NodeBuilder builder = new NodeBuilder(storages, /*metadataOnly=*/true);
        model.root = builder.build(root0);

        return model;
    }

    /**
     * 把原生 {@code .pt} 文件里的所有张量平铺成 {@code name -> TensorData}。
     *
     * <p>名字用「点号路径」表示层级，例如 {@code lin.weight}。</p>
     */
    public static Map<String, PT.TensorData> loadTensors(File file) throws IOException {
        NativeModel model = load(file);
        Map<String, PT.TensorData> out = new LinkedHashMap<>();
        if (model.root != null) model.root.collectTensors("", out);
        return out;
    }

    /** 把原生 {@code .pt} 文件里的所有张量平铺成 {@code name -> TensorData}（路径形式）。 */
    public static Map<String, PT.TensorData> loadTensors(String path) throws IOException {
        return loadTensors(new File(path));
    }

    /**
     * 写出原生 Python pickle 格式的 {@code .pt} 文件。
     *
     * <p>生成的文件可以被 Python 的 {@code torch.load()} 直接读回来，
     * 结构等价于 {@code torch.save(state_dict)}（OrderedDict 形式），
     * 也可以是带模块结构的完整模型。</p>
     *
     * @param tensors  张量表（名字 -> 张量数据）
     * @param file    输出文件
     * @throws IOException 写文件失败
     */
    public static void save(Map<String, PT.TensorData> tensors, File file) throws IOException {
        // ---- 组织成 pickle 对象树 ----
        Map<String, Object> root = new LinkedHashMap<>();
        for (Map.Entry<String, PT.TensorData> e : tensors.entrySet()) {
            root.put(e.getKey(), new TensorRef(e.getKey(), e.getValue()));
        }
        writePickle(root, tensors, file);
    }

    /**
     * 一个「张量 -> 磁盘字节」的数据源。
     *
     * <p>大模型（3B / 7B）的 state_dict 有几百个张量、几十 GB，
     * 如果先全部物化成 Java 数组再写盘，堆内存会直接爆掉
     * （{@code OutOfMemoryError: Java heap space}）。
     * 这个接口允许调用方直接提供「按块写」的回调，
     * 数据从 native 显存/内存 → 文件，全程不落 Java 堆。</p>
     */
    public interface TensorSource {
        /** 该张量的 dtype（PT.DataType 名字，如 {@code "bfloat16"}）。 */
        String dtypeName();

        /** 元素个数。 */
        long numel();

        /** 每元素字节数。 */
        int elementSize();

        /** 形状。 */
        long[] shape();

        /**
         * 把原始字节写到输出流。
         *
         * @param out   zip 条目的输出流
         * @param total 总字节数
         */
        void writeTo(OutputStream out, long total) throws IOException;
    }

    /**
     * 流式写出 state_dict —— 每个张量一个 storage，直接从 native 内存写盘。
     *
     * <p>生成的 .pt 和 {@link #save(Map, File)} 完全兼容（Python
     * {@code torch.load(path, weights_only=True)} 可直接读回）。</p>
     *
     * @param names  张量名（有序）
     * @param source 每个张量的数据源
     * @param file   输出文件
     */
    public static void saveStreaming(List<String> names, List<TensorSource> source,
                                     File file) throws IOException {
        String rootName = "archive";

        // ---- 1. 生成 pickle 字节流（只有结构，没有数据）----
        ByteArrayOutputStream pkl = new ByteArrayOutputStream();
        pkl.write(0x80);            // PROTO
        pkl.write(2);               // protocol 2
        pkl.write('}');             // EMPTY_DICT

        for (int i = 0; i < names.size(); i++) {
            TensorSource ts = source.get(i);
            writeString(pkl, names.get(i));
            writeRebuildTensorStream(pkl, ts, i);
            pkl.write('s');         // SETITEM
        }
        pkl.write('.');             // STOP

        // ---- 2. 打包成 zip，数据直接从 native 内存流出 ----
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
            ZipEntry pe = new ZipEntry(rootName + "/data.pkl");
            pe.setMethod(ZipEntry.DEFLATED);
            zos.putNextEntry(pe);
            zos.write(pkl.toByteArray());
            zos.closeEntry();

            writeZipEntry(zos, rootName + "/byteorder", "little".getBytes(StandardCharsets.US_ASCII));
            writeZipEntry(zos, rootName + "/version", "2".getBytes(StandardCharsets.US_ASCII));
            writeZipEntry(zos, rootName + "/.format_version", "1".getBytes(StandardCharsets.US_ASCII));
            writeZipEntry(zos, rootName + "/.storage_alignment", "64".getBytes(StandardCharsets.US_ASCII));

            for (int i = 0; i < names.size(); i++) {
                TensorSource ts = source.get(i);
                // 用 DEFLATED（Python 的 zipfile / torch.load 都能读）。
                // STORED 需要在 putNextEntry 之前就确定 CRC，
                // 而 CRC 只有把数据写完才知道 —— ZipOutputStream 不支持这种流式写法。
                ZipEntry de = new ZipEntry(rootName + "/data/" + i);
                de.setMethod(ZipEntry.DEFLATED);
                zos.putNextEntry(de);
                ts.writeTo(zos, ts.numel() * ts.elementSize());
                zos.closeEntry();
            }
        }
    }

    /** 写一个 {@code _rebuild_tensor_v2(...)}（流式版本）。 */
    private static void writeRebuildTensorStream(ByteArrayOutputStream pkl, TensorSource ts,
                                                 int storageIndex) throws IOException {
        pkl.write('c');
        writeLine(pkl, "torch._utils");
        writeLine(pkl, "_rebuild_tensor_v2");

        pkl.write('(');                       // MARK
        pkl.write('(');                       // MARK
        writeString(pkl, "storage");
        pkl.write('c');
        writeLine(pkl, "torch");
        writeLine(pkl, dtypeClassOf(ts.dtypeName()));
        writeString(pkl, String.valueOf(storageIndex));
        writeString(pkl, "cpu");
        writeLongVal(pkl, ts.numel());
        pkl.write('t');                       // TUPLE
        pkl.write('Q');                       // BINPERSID

        writeInt(pkl, 0);                     // storage_offset
        pkl.write('(');                       // MARK
        for (long d : ts.shape()) writeLongVal(pkl, d);
        pkl.write('t');
        pkl.write('(');                       // MARK
        for (long st : contiguousStrides(ts.shape())) writeLongVal(pkl, st);
        pkl.write('t');
        pkl.write(0x89);                      // NEWFALSE (requires_grad)
        pkl.write('c');
        writeLine(pkl, "collections");
        writeLine(pkl, "OrderedDict");
        pkl.write(')');                       // EMPTY_TUPLE
        pkl.write('R');                       // REDUCE
        pkl.write('t');                       // TUPLE (args)
        pkl.write('R');                       // REDUCE
    }

    /** dtype 名 -> Python 的 Storage 类名。 */
    static String dtypeClassOf(String dtype) {
        if (dtype != null) dtype = dtype.toLowerCase(java.util.Locale.ROOT);
        switch (dtype) {
            case "float64": return "DoubleStorage";
            case "float16": return "HalfStorage";
            case "bfloat16": return "BFloat16Storage";
            case "int64": return "LongStorage";
            case "int32": return "IntStorage";
            case "int16": return "ShortStorage";
            case "int8": return "CharStorage";
            case "uint8": return "ByteStorage";
            case "bool": return "BoolStorage";
            case "float8": return "Float8_e4m3fnStorage";
            default: return "FloatStorage";
        }
    }

    /**
     * 写出原生 Python pickle 格式的 {@code .pt} 文件（带完整模块结构）。
     *
     * @param model 模型结构
     * @param file  输出文件
     */
    public static void save(NativeModel model, File file) throws IOException {
        if (model == null || model.root == null) {
            throw new IOException("模型结构为空，无法写出");
        }
        ModuleWriter w = new ModuleWriter();
        w.write(model);
        w.flush(file);
    }

    /**
     * 写出「带模块结构」的原生 pickle {@code .pt}（别名）。
     *
     * @param model 模型结构
     * @param file  输出文件
     */
    public static void saveModule(NativeModel model, File file) throws IOException {
        save(model, file);
    }

    // ------------------------------------------------------------------
    // 写文件
    // ------------------------------------------------------------------

    /**
     * 把「对象树 + 张量表」写成 Python 可读的 {@code .pt}。
     *
     * <p>实现方式：手写 pickle 协议 2 的字节流，模拟
     * {@code torch.save(state_dict)} 的输出：</p>
     * <pre>
     *   proto 2
     *   EMPTY_DICT
     *   'key' -> _rebuild_tensor_v2(storage_pid, offset, size, stride, ...)
     *   ...
     * </pre>
     * <p>storage 通过 persistent id 引用 {@code data/N}，
     * 每个 storage 对应 zip 里的一个 {@code data/N} 文件。</p>
     */
    private static void writePickle(Map<String, Object> root,
                                    Map<String, PT.TensorData> tensors,
                                    File file) throws IOException {
        // ---- 1. 把张量按「同 dtype 的连续大块」合并成 storage ----
        // 简单起见：每个张量一个 storage（Python 能正常读，只是文件略大）。
        List<Storage> storageList = new ArrayList<>();
        Map<String, Integer> tensorToStorage = new LinkedHashMap<>();

        for (Map.Entry<String, PT.TensorData> e : tensors.entrySet()) {
            PT.TensorData td = e.getValue();
            byte[] raw = toBytes(td);
            storageList.add(new Storage(td.dtype.name(), raw));
            tensorToStorage.put(e.getKey(), storageList.size() - 1);
        }

        // ---- 2. 生成 pickle 字节流 ----
        ByteArrayOutputStream pkl = new ByteArrayOutputStream();
        pkl.write(0x80);            // PROTO
        pkl.write(2);               // protocol 2
        // 顶层用普通 dict（EMPTY_DICT），与 Python torch.save(state_dict) 一致。
        // 注意：不能用 collections.OrderedDict 的 REDUCE 形式 —— 那会让
        // 反序列化器得到一个「不可索引的对象」而不是真正的 dict。
        pkl.write('}');             // EMPTY_DICT

        int memo = 0;
        for (Map.Entry<String, Object> e : root.entrySet()) {
            // key
            writeString(pkl, e.getKey());
            // value: _rebuild_tensor_v2(...)
            Object v = e.getValue();
            if (v instanceof TensorRef) {
                TensorRef ref = (TensorRef) v;
                int si = tensorToStorage.get(ref.name);
                writeRebuildTensor(pkl, ref, si, storageList.get(si));
            } else {
                writeString(pkl, String.valueOf(v));
            }
            pkl.write('s');         // SETITEM
        }
        pkl.write('.');             // STOP

        // ---- 3. 打包成 zip ----
        String rootName = "archive";
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
            // data.pkl
            ZipEntry pe = new ZipEntry(rootName + "/data.pkl");
            pe.setMethod(ZipEntry.DEFLATED);
            zos.putNextEntry(pe);
            zos.write(pkl.toByteArray());
            zos.closeEntry();

            // byteorder / version
            writeZipEntry(zos, rootName + "/byteorder", "little".getBytes(StandardCharsets.US_ASCII));
            writeZipEntry(zos, rootName + "/version", "2".getBytes(StandardCharsets.US_ASCII));
            // PyTorch 要求所有条目都在同一个根目录下（archive/），
            // 否则 torch.load 会报 "file in archive is not in a subdirectory"。
            writeZipEntry(zos, rootName + "/.format_version", "1".getBytes(StandardCharsets.US_ASCII));
            writeZipEntry(zos, rootName + "/.storage_alignment", "64".getBytes(StandardCharsets.US_ASCII));

            // storage 数据
            for (int i = 0; i < storageList.size(); i++) {
                writeZipEntry(zos, rootName + "/data/" + i, storageList.get(i).data);
            }
        }
    }

    /**
     * 写一个 {@code _rebuild_tensor_v2(...)} 的 REDUCE 调用。
     *
     * <p>字节序列严格对齐 Python {@code torch.save} 的输出：</p>
     * <pre>
     *   c    GLOBAL 'torch._utils _rebuild_tensor_v2'
     *   (    MARK                     -- args
     *     (  MARK                     -- persistent id
     *       'storage'
     *       c GLOBAL 'torch FloatStorage'
     *       '0'                       -- storage key
     *       'cpu'                     -- device
     *       K 32                      -- numel
     *     t  TUPLE
     *     Q  BINPERSID
     *     K 0                        -- storage_offset
     *     (  MARK / K ... / t        -- size
     *     (  MARK / K ... / t        -- stride
     *     \x89 NEWFALSE              -- requires_grad
     *     c GLOBAL 'collections OrderedDict' / ) / R   -- backward_hooks
     *   t  TUPLE
     *   R  REDUCE
     * </pre>
     *
     * <p>注意两点，缺一个 Python 就读不了：</p>
     * <ul>
     *   <li>{@code requires_grad} 必须是 {@code False}（用 NEWFALSE），
     *       否则 {@code weights_only=True} 的安全反序列化器会拒绝。</li>
     *   <li>{@code backward_hooks} 必须是 {@code collections.OrderedDict}，
     *       不能是空 tuple —— 安全的 unpickler 只允许白名单里的类型。</li>
     * </ul>
     */
    private static void writeRebuildTensor(ByteArrayOutputStream pkl, TensorRef ref,
                                           int storageIndex, Storage storage) throws IOException {
        // torch._utils._rebuild_tensor_v2
        pkl.write('c');
        writeLine(pkl, "torch._utils");
        writeLine(pkl, "_rebuild_tensor_v2");

        // args tuple: (storage, storage_offset, size, stride, requires_grad, backward_hooks)
        pkl.write('(');                       // MARK
        pkl.write('(');                       // MARK
        writeString(pkl, "storage");
        // dtype class
        pkl.write('c');
        writeLine(pkl, "torch");
        writeLine(pkl, storage.dtypeClass());
        writeString(pkl, String.valueOf(storageIndex));
        writeString(pkl, "cpu");
        writeLongVal(pkl, storage.data.length / storage.elementSize());
        pkl.write('t');                       // TUPLE
        pkl.write('Q');                       // BINPERSID

        writeInt(pkl, 0);                     // storage_offset
        // size
        pkl.write('(');                       // MARK
        for (long d : ref.data.shape) writeLongVal(pkl, d);
        pkl.write('t');
        // stride (contiguous row-major)
        pkl.write('(');                       // MARK
        for (long st : contiguousStrides(ref.data.shape)) writeLongVal(pkl, st);
        pkl.write('t');
        pkl.write(0x89);                      // NEWFALSE (requires_grad)
        // backward_hooks: collections.OrderedDict()
        pkl.write('c');
        writeLine(pkl, "collections");
        writeLine(pkl, "OrderedDict");
        pkl.write(')');                       // EMPTY_TUPLE
        pkl.write('R');                       // REDUCE
        pkl.write('t');                       // TUPLE (args)
        pkl.write('R');                       // REDUCE
    }

    private static void writeString(ByteArrayOutputStream out, String s) throws IOException {
        byte[] b = s.getBytes(StandardCharsets.UTF_8);
        // 必须用 BINUNICODE ('X')，不能用 SHORT_BINUNICODE (0x8c)。
        // PyTorch >= 2.6 的 weights_only 安全反序列化器只认 BINUNICODE，
        // 遇到 SHORT_BINUNICODE 会抛 "Unsupported operand 140"。
        out.write('X');                        // BINUNICODE
        out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(b.length).array());
        out.write(b);
    }

    static long[] contiguousStrides(long[] shape) {
        long[] st = new long[shape.length];
        long acc = 1;
        for (int i = shape.length - 1; i >= 0; i--) { st[i] = acc; acc *= shape[i]; }
        return st;
    }
    private static void writeLongVal(ByteArrayOutputStream out, long v) throws IOException {
        if (v >= 0 && v <= 255) { out.write('K'); out.write((int) v); }
        else if (v == (int) v) { writeInt(out, (int) v); }
        else { // LONG1 two's complement LE
            byte[] b = new byte[8]; long t=v; for(int i=0;i<8;i++){b[i]=(byte)t; t>>>=8;}
            out.write(0x8a); out.write(8); out.write(b);
        }
    }
    private static void writeInt(ByteArrayOutputStream out, int v) throws IOException {
        //
        // 关键：pickle 的 'K'（BININT1）**只能表示 0..255**！
        // 超出范围时低位被截断，Python 侧读到的 numel 就变成 0，
        // 于是报：
        //   "record size (65536 bytes) does not match expected size
        //    (0 bytes = 0 elements * 1 bytes/element) for dtype Byte"
        //
        // 所以必须按范围选择正确的编码：
        //   0..255        -> 'K'   BININT1（1 字节无符号）
        //   其它正数/负数 -> 'J'   BININT （4 字节有符号小端）
        if (v >= 0 && v <= 255) {
            out.write('K');                        // BININT1
            out.write(v & 0xff);
        } else {
            out.write('J');                        // BININT
            out.write(v & 0xff);
            out.write((v >> 8) & 0xff);
            out.write((v >> 16) & 0xff);
            out.write((v >> 24) & 0xff);
        }
    }

    private static void writeLine(ByteArrayOutputStream out, String s) throws IOException {
        out.write(s.getBytes(StandardCharsets.US_ASCII));
        out.write('\n');
    }

    private static void writeZipEntry(ZipOutputStream zos, String name, byte[] data) throws IOException {
        ZipEntry e = new ZipEntry(name);
        e.setMethod(ZipEntry.DEFLATED);
        zos.putNextEntry(e);
        zos.write(data);
        zos.closeEntry();
    }

    // ------------------------------------------------------------------
    // 张量 <-> 字节
    // ------------------------------------------------------------------

    /** 把 {@link PT.TensorData} 转成原始字节（按 dtype 的原生布局）。 */
    static byte[] toBytes(PT.TensorData td) {
        int es = td.dtype.elementSize();
        long n = td.elementCount();
        byte[] out = new byte[(int) (n * es)];
        Object arr = td.array;
        ByteBuffer bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN);
        if (arr instanceof float[]) {
            float[] a = (float[]) arr;
            for (int i = 0; i < a.length && i < n; i++) bb.putFloat(a[i]);
        } else if (arr instanceof long[]) {
            long[] a = (long[]) arr;
            for (int i = 0; i < a.length && i < n; i++) bb.putLong(a[i]);
        } else if (arr instanceof int[]) {
            int[] a = (int[]) arr;
            for (int i = 0; i < a.length && i < n; i++) bb.putInt(a[i]);
        } else if (arr instanceof short[]) {
            // float16 / bfloat16 / int16 都是 2 字节，位模式直接拷贝。
            short[] a = (short[]) arr;
            for (int i = 0; i < a.length && i < n; i++) bb.putShort(a[i]);
        } else if (arr instanceof byte[]) {
            byte[] a = (byte[]) arr;
            System.arraycopy(a, 0, out, 0, Math.min(a.length, out.length));
        } else if (arr instanceof double[]) {
            double[] a = (double[]) arr;
            for (int i = 0; i < a.length && i < n; i++) bb.putDouble(a[i]);
        }
        return out;
    }

    /** 从原始字节按 dtype 还原成 {@link PT.TensorData}。 */
    static boolean isContiguous(long[] shape, long[] stride) {
        if (stride == null || stride.length != shape.length) return true;
        long expect = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            if (shape[i] == 1) continue;
            if (stride[i] != expect) return false;
            expect *= shape[i];
        }
        return true;
    }
    static long stridedNeed(long[] shape, long[] stride) {
        if (isContiguous(shape, stride)) { long n=1; for(long d:shape) n*=d; return shape.length==0?1:n; }
        long max=0; for(int i=0;i<shape.length;i++){ if(shape[i]==0) return 0; max += (shape[i]-1)*stride[i]; } return max+1;
    }
    static Object gather(Object storageArr, long[] shape, long[] stride, long numel) {
        Object out = java.lang.reflect.Array.newInstance(storageArr.getClass().getComponentType(), (int)numel);
        for (int flat=0; flat<numel; flat++) {
            long src=0; int tmp=flat;
            for (int d=shape.length-1; d>=0; d--) { int dim=(int)shape[d]; int c=dim==0?0:tmp%dim; tmp=dim==0?0:tmp/dim; src += (long)c*stride[d]; }
            java.lang.reflect.Array.set(out, flat, java.lang.reflect.Array.get(storageArr, (int)src));
        }
        return out;
    }

    /**
     * 从 storage 原始数据里解析出一个张量。
     *
     * <p><b>存储形态</b>（两者都支持）：</p>
     * <ul>
     *   <li>{@code byte[]} —— 小文件走普通读取；</li>
     *   <li>{@link MappedByteBuffer} —— 大文件走内存映射（零拷贝）。</li>
     * </ul>
     *
     * <p>注意：内存映射路径下读取会<b>直接分配目标数组</b>并从映射区拷贝，
     * 因此堆内存占用只与「最终张量大小」相关，与「文件大小」无关 ——
     * 这正是旧实现 OOM 的根因。</p>
     */
    public static PT.TensorData fromBytes(String name, String dtype, Object storage,
                                    long[] shape, long offset, long[] stride) throws IOException {
        PT.DataType dt = PT.DataType.fromString(dtype);
        int es = dt.elementSize();
        long numel = 1;
        for (long d : shape) numel *= d;
        if (shape.length == 0) numel = 1;
        long n = stridedNeed(shape, stride);

        if (storage instanceof MappedByteBuffer) {
            if (isContiguous(shape, stride)) {
                return fromMapped(name, dt, (MappedByteBuffer) storage, shape, offset, es, numel);
            }
            PT.TensorData wide = fromMapped(name, dt, (MappedByteBuffer) storage, shape, offset, es, n);
            Object gathered = gather(wide.array, shape, stride, numel);
            return new PT.TensorData(name, dt, shape, gathered);
        }
        if (!(storage instanceof byte[])) return null;
        byte[] data = (byte[]) storage;
        ByteBuffer bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
        bb.position((int) (offset * es));

        Object arr;
        if (dt == PT.DataType.FLOAT32) {
            float[] a = new float[(int) n];
            for (int i = 0; i < a.length; i++) a[i] = bb.getFloat();
            arr = a;
        } else if (dt == PT.DataType.FLOAT64) {
            double[] a = new double[(int) n];
            for (int i = 0; i < a.length; i++) a[i] = bb.getDouble();
            arr = a;
        } else if (dt == PT.DataType.INT64) {
            long[] a = new long[(int) n];
            for (int i = 0; i < a.length; i++) a[i] = bb.getLong();
            arr = a;
        } else if (dt == PT.DataType.INT32) {
            int[] a = new int[(int) n];
            for (int i = 0; i < a.length; i++) a[i] = bb.getInt();
            arr = a;
        } else if (dt == PT.DataType.INT16 || dt == PT.DataType.BFLOAT16 || dt == PT.DataType.FLOAT16) {
            short[] a = new short[(int) n];
            for (int i = 0; i < a.length; i++) a[i] = bb.getShort();
            arr = a;
        } else if (dt == PT.DataType.INT8) {
            byte[] a = new byte[(int) n];
            bb.get(a);
            arr = a;
        } else if (dt == PT.DataType.UINT8) {
            byte[] a = new byte[(int) n];
            bb.get(a);
            arr = a;
        } else if (dt == PT.DataType.BOOL) {
            byte[] a = new byte[(int) n];
            bb.get(a);
            arr = a;
        } else {
            // 未知 dtype：按原始字节保存
            byte[] a = new byte[(int) (n * es)];
            bb.get(a, 0, a.length);
            arr = a;
        }
        if (!isContiguous(shape, stride)) arr = gather(arr, shape, stride, numel);
        return new PT.TensorData(name, dt, shape, arr);
    }

    /**
     * 从内存映射的 storage 里解析张量（零拷贝读取源，按需分页）。
     */
    private static PT.TensorData fromMapped(String name, PT.DataType dt, MappedByteBuffer mb,
                                           long[] shape, long offset, int es, long numel)
            throws IOException {
        // NOTE: callers pass stride via thread-local-free path: recompute need as numel only when contiguous.
        // Stride-aware handling is done by caller wrapping: see fromBytesMappedStride below if needed.
        long n = numel;
        int byteOff = (int) (offset * es);
        int need = (int) (n * es);
        if (byteOff < 0 || need < 0 || byteOff + need > mb.capacity()) {
            throw new IOException("storage 越界: offset=" + byteOff + " len=" + need
                    + " capacity=" + mb.capacity());
        }

        // ★ 关键：MappedByteBuffer 的视图方法（asFloatBuffer 等）返回的是
        //   **相对 slice 起点**的视图，其 position 是「元素下标」而非字节偏移。
        //   如果先 position(byteOff) 再取视图，位置会被二次折算，导致整体错位。
        //   正确做法：先按字节定位，再对切片重新取视图 —— 或者直接用 duplicate() + position。
        ByteBuffer bb = mb.duplicate();
        bb.order(ByteOrder.LITTLE_ENDIAN);
        bb.position(byteOff);
        bb.limit(byteOff + need);

        Object arr;
        if (dt == PT.DataType.FLOAT32) {
            float[] a = new float[(int) n];
            bb.asFloatBuffer().get(a);
            arr = a;
        } else if (dt == PT.DataType.FLOAT64) {
            double[] a = new double[(int) n];
            bb.asDoubleBuffer().get(a);
            arr = a;
        } else if (dt == PT.DataType.INT64) {
            long[] a = new long[(int) n];
            bb.asLongBuffer().get(a);
            arr = a;
        } else if (dt == PT.DataType.INT32) {
            int[] a = new int[(int) n];
            bb.asIntBuffer().get(a);
            arr = a;
        } else if (dt == PT.DataType.INT16 || dt == PT.DataType.BFLOAT16 || dt == PT.DataType.FLOAT16) {
            short[] a = new short[(int) n];
            bb.asShortBuffer().get(a);
            arr = a;
        } else if (dt == PT.DataType.INT8 || dt == PT.DataType.UINT8 || dt == PT.DataType.BOOL) {
            byte[] a = new byte[(int) n];
            bb.get(a);
            arr = a;
        } else {
            byte[] a = new byte[need];
            bb.get(a, 0, a.length);
            arr = a;
        }
        return new PT.TensorData(name, dt, shape, arr);
    }

    // ------------------------------------------------------------------
    // ZIP 读取
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // ZIP 中央目录解析（自建，拿到条目的物理偏移）
    // ------------------------------------------------------------------

    /**
     * ZIP 条目的定位信息。
     */
    private static final class ZipEntryLoc {
        /** 条目名。 */
        final String name;
        /** 数据在文件中的物理起始偏移。 */
        final long dataOffset;
        /** 数据长度（未压缩）。 */
        final long size;
        /** 压缩方式（0 = STORED）。 */
        final int method;

        ZipEntryLoc(String name, long dataOffset, long size, int method) {
            this.name = name;
            this.dataOffset = dataOffset;
            this.size = size;
            this.method = method;
        }
    }

    /**
     * 解析 ZIP 中央目录，得到每个条目的数据偏移。
     *
     * <p><b>为什么自己解析</b>：{@code java.util.zip.ZipEntry.getOffset()} 和
     * {@code ZipFile.getFile()} 都是 JDK 内部方法，外部不可用。
     * 而要实现 storage 的<b>内存映射</b>（避免把数 GB 模型读进堆内存），
     * 必须知道数据在文件里的物理偏移。</p>
     *
     * <p>ZIP 中央目录结构：</p>
     * <pre>
     *   EOCD (22 字节, 签名 0x06054b50)
     *     → 中央目录偏移 (4 字节) + 条目数 (2 字节)
     *   中央目录条目 (46 字节固定头, 签名 0x02014b50)
     *     → 压缩方式(10) / 时间(12) / CRC(16) / 压缩大小(20) / 原始大小(24)
     *       / 文件名长度(28) / 额外长度(30) / 注释长度(32)
     *       / 本地头偏移(42) / 文件名(46...)
     *   本地头 (30 字节, 签名 0x04034b50)
     *     → 文件名长度(26) / 额外长度(28) / 数据从这里开始(30+name+extra)
     * </pre>
     */
    private static List<ZipEntryLoc> readCentralDirectory(File file) throws IOException {
        long fileLen = file.length();
        if (fileLen < 22) throw new IOException("文件太小，不是合法的 ZIP: " + file);

        // ---- 1. 找 EOCD（End of Central Directory）----
        // EOCD 在文件末尾，注释长度最多 65535，所以从末尾往前扫 22+65535 字节。
        int eocdLen = 22;
        int maxScan = (int) Math.min(fileLen, eocdLen + 65535);
        byte[] tail = new byte[maxScan];
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(file, "r")) {
            raf.seek(fileLen - maxScan);
            raf.readFully(tail);
        }
        int eocd = -1;
        for (int i = tail.length - eocdLen; i >= 0; i--) {
            if ((tail[i] & 0xFF) == 0x50 && (tail[i + 1] & 0xFF) == 0x4b
                    && (tail[i + 2] & 0xFF) == 0x05 && (tail[i + 3] & 0xFF) == 0x06) {
                eocd = i;
                break;
            }
        }
        if (eocd < 0) throw new IOException("找不到 ZIP 中央目录结束记录: " + file);

        long cdOffset = le32(tail, eocd + 16);
        int cdCount = le16(tail, eocd + 10);
        if (cdOffset == 0xFFFFFFFFL || cdCount == 0xFFFF) {
            // ZIP64: locator is 20 bytes immediately before EOCD
            if (eocd >= 20) {
                int loc = eocd - 20;
                if ((tail[loc]&0xFF)==0x50 && (tail[loc+1]&0xFF)==0x4b && (tail[loc+2]&0xFF)==0x06 && (tail[loc+3]&0xFF)==0x07) {
                    long z64off = le64(tail, loc + 8);
                    try (java.io.RandomAccessFile raf64 = new java.io.RandomAccessFile(file, "r")) {
                        raf64.seek(z64off); byte[] zh = new byte[56]; raf64.readFully(zh);
                        // ZIP64 EOCD: total entries @32 (8), cd size @40, cd offset @48
                        cdCount = (int) le64(zh, 32);
                        cdOffset = le64(zh, 48);
                    }
                }
            }
        }

        // ---- 2. 读中央目录 ----
        byte[] cd = new byte[cdOffset + 0 <= 0 ? 0 : 0]; // 占位，下面用 RandomAccessFile 逐条读
        List<ZipEntryLoc> out = new ArrayList<>(Math.max(cdCount, 8));
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(file, "r")) {
            raf.seek(cdOffset);
            for (int i = 0; i < cdCount; i++) {
                byte[] h = new byte[46];
                raf.readFully(h);
                if ((h[0] & 0xFF) != 0x50 || (h[1] & 0xFF) != 0x4b
                        || (h[2] & 0xFF) != 0x01 || (h[3] & 0xFF) != 0x02) {
                    break; // 中央目录损坏，停止
                }
                int method = le16(h, 10);
                long compSize = le32(h, 20);
                long uncompSize = le32(h, 24);
                int nameLen = le16(h, 28);
                int extraLen = le16(h, 30);
                int commentLen = le16(h, 32);
                long localOffset = le32(h, 42);
                byte[] nameBytes = new byte[nameLen];
                raf.readFully(nameBytes);
                byte[] extraBytes = new byte[extraLen];
                if (extraLen > 0) raf.readFully(extraBytes);
                raf.skipBytes(commentLen);
                // ZIP64 extra field (0x0001): values in order uncomp, comp, localOffset, disk when sentinel
                {
                    int eo = 0;
                    while (eo + 4 <= extraBytes.length) {
                        int tag = le16(extraBytes, eo); int sz = le16(extraBytes, eo+2); eo += 4;
                        if (tag == 0x0001) {
                            int q = eo;
                            if (uncompSize == 0xFFFFFFFFL) { uncompSize = le64(extraBytes, q); q += 8; }
                            if (compSize == 0xFFFFFFFFL) { compSize = le64(extraBytes, q); q += 8; }
                            if (localOffset == 0xFFFFFFFFL) { localOffset = le64(extraBytes, q); }
                        }
                        eo += sz;
                    }
                }
                String name = new String(nameBytes, StandardCharsets.UTF_8);
                if (name.contains("..")) { /* zip-slip names are only used as map keys, never paths; keep but do not follow */ }

                // 读 local header 拿真实数据偏移（中央目录里的偏移指向 local header）
                long localPos = raf.getFilePointer();
                raf.seek(localOffset);
                byte[] lh = new byte[30];
                raf.readFully(lh);
                if ((lh[0] & 0xFF) != 0x50 || (lh[1] & 0xFF) != 0x4b
                        || (lh[2] & 0xFF) != 0x03 || (lh[3] & 0xFF) != 0x04) {
                    // local header 无效（可能是 data descriptor 布局异常），跳过
                    raf.seek(localPos);
                    continue;
                }
                int lNameLen = le16(lh, 26);
                int lExtraLen = le16(lh, 28);
                long dataOffset = localOffset + 30 + lNameLen + lExtraLen;
                long size = uncompSize > 0 ? uncompSize : compSize;
                out.add(new ZipEntryLoc(name, dataOffset, size, method));
                raf.seek(localPos);
            }
        }
        return out;
    }

    private static int le16(byte[] b, int off) {
        return (b[off] & 0xFF) | ((b[off + 1] & 0xFF) << 8);
    }

    private static long le64(byte[] b, int off) {
        long v=0; for(int i=7;i>=0;i--) v=(v<<8)|(b[off+i]&0xFFL); return v;
    }
    private static long le32(byte[] b, int off) {
        return (b[off] & 0xFFL) | ((b[off + 1] & 0xFFL) << 8)
                | ((b[off + 2] & 0xFFL) << 16) | ((b[off + 3] & 0xFFL) << 24);
    }

    /**
     * 把一个 ZIP 条目做<b>内存映射</b>（零拷贝）。
     *
     * <p>storage 数据留在内核页缓存里，堆内存零占用 ——
     * 这正是旧实现（把整个 .pt 读成 {@code byte[]}）OOM 的根因所在。</p>
     *
     * <p>DEFLATE 条目无法精确映射，返回 {@code null} 由调用方回退到普通读取。</p>
     */
    private static MappedByteBuffer mapEntry(File file, ZipEntryLoc loc) throws IOException {
        if (loc.method != 0 /* STORED */) return null;
        if (loc.size <= 0) return null;
        long fileLen = file.length();
        if (loc.dataOffset < 0 || loc.dataOffset + loc.size > fileLen) return null;

        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(file, "r");
             java.nio.channels.FileChannel ch = raf.getChannel()) {
            MappedByteBuffer mb = ch.map(java.nio.channels.FileChannel.MapMode.READ_ONLY,
                    loc.dataOffset, loc.size);
            mb.order(ByteOrder.LITTLE_ENDIAN);
            return mb;
        }
    }

    /** 读取一个 ZIP 条目的全部字节（按物理偏移直接读）。 */
    private static byte[] readEntryAt(File file, ZipEntryLoc loc) throws IOException {
        if (loc.method == 0 /* STORED */) {
            byte[] out = new byte[(int) loc.size];
            try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(file, "r")) {
                raf.seek(loc.dataOffset);
                raf.readFully(out);
            }
            return out;
        }
        // DEFLATE：用 ZipFile 解压
        try (ZipFile zf = new ZipFile(file)) {
            ZipEntry e = zf.getEntry(loc.name);
            if (e == null) return new byte[0];
            return readEntryBytes(zf, e);
        }
    }

    /** 读取一个 ZIP 条目的全部字节。 */
    private static byte[] readEntryBytes(ZipFile zf, ZipEntry e) throws IOException {
        try (InputStream in = zf.getInputStream(e)) {
            ByteArrayOutputStream baos = new ByteArrayOutputStream(
                    (int) Math.min(e.getSize() > 0 ? e.getSize() : 8192, 1 << 24));
            byte[] buf = new byte[1 << 16];
            int r; long total=0;
            while ((r = in.read(buf)) != -1) { total+=r; if (total > (512L<<20)) throw new IOException("zip entry decompressed too large: "+e.getName()); baos.write(buf, 0, r); }
            return baos.toByteArray();
        }
    }

    /** 合并两个键集合（保持顺序，去重）。 */
    private static java.util.Set<String> concatKeys(java.util.Set<String> a,
                                                  java.util.Set<String> b) {
        java.util.LinkedHashSet<String> out = new java.util.LinkedHashSet<>(a);
        out.addAll(b);
        return out;
    }

    private static Map<String, byte[]> readZip(File file) throws IOException {
        Map<String, byte[]> contents = new LinkedHashMap<>();
        byte[] head = new byte[4];
        try (InputStream in = new FileInputStream(file)) {
            int n = in.read(head);
            if (n < 4 || head[0] != 'P' || head[1] != 'K') {
                // 裸 pickle
                contents.put("", Files.readAllBytes(file.toPath()));
                return contents;
            }
        }
        try (ZipFile zf = new ZipFile(file)) {
            java.util.Enumeration<? extends ZipEntry> en = zf.entries();
            while (en.hasMoreElements()) {
                ZipEntry e = en.nextElement();
                if (e.isDirectory()) continue;
                contents.put(e.getName(), readEntryBytes(zf, e));
            }
        }
        return contents;
    }

    /** 在两个键集合里找 ZIP 根前缀（形如 {@code "model/"}）。 */
    private static String findRoot(java.util.Set<String> names1, java.util.Set<String> names2) {
        java.util.Set<String> names = concatKeys(names1, names2);
        for (String n : names) {
            if (n.endsWith("/data.pkl")) return n.substring(0, n.length() - "data.pkl".length());
        }
        return "";
    }

    // ------------------------------------------------------------------
    // 内部类型
    // ------------------------------------------------------------------


    /**
     * 「带模块结构」的原生 pickle {@code .pt} 写入器。
     *
     * <p>逐字节对齐 Python {@code torch.save(nn.Module)} 产生的 pickle 流，
     * 使 Python 侧 {@code torch.load(path, weights_only=False)} 能把文件
     * 还原成真正的 {@code torch.nn.Module} 对象。</p>
     *
     * <p>每个模块实例的字节序列：</p>
     * <pre>
     *   c    GLOBAL 'torch.nn.modules.linear Linear'
     *   )    EMPTY_TUPLE
     *   \x81 NEWOBJ
     *   }    EMPTY_DICT
     *   (    MARK
     *     'training'    -&gt; NEWTRUE
     *     '_parameters' -&gt; { 'weight': &lt;Parameter&gt;, ... }
     *     '_buffers'    -&gt; { ... }
     *     '_non_persistent_buffers_set' -&gt; set()
     *     '_backward_pre_hooks'   -&gt; OrderedDict()
     *     ...（其余 hook 字典）
     *     '_modules'    -&gt; { '0': &lt;子模块&gt;, ... }
     *     &lt;自定义属性&gt;  -&gt; int / bool / ...
     *   u    SETITEMS
     *   b    BUILD
     * </pre>
     */
    static final class ModuleWriter {
        private final ByteArrayOutputStream pkl = new ByteArrayOutputStream();
        private final List<Storage> storages = new ArrayList<>();
        private int memo = 0;

        void write(NativeModel model) throws IOException {
            pkl.write(0x80);            // PROTO
            pkl.write(2);               // protocol 2
            writeModule(model.root, "");
            pkl.write('.');             // STOP
        }

        // ------------------------------------------------------------------
        // 模块节点
        // ------------------------------------------------------------------

        private void writeModule(ModelNode node, String path) throws IOException {
            // ---- GLOBAL <class> ----
            String[] cls = pythonClass(node.className);
            pkl.write('c');
            writeLine(pkl, cls[0]);
            writeLine(pkl, cls[1]);
            binput();
            pkl.write(')');             // EMPTY_TUPLE
            pkl.write(0x81);            // NEWOBJ
            binput();

            // ---- 实例 __dict__ ----
            pkl.write('}');             // EMPTY_DICT
            binput();

            // ---- state（BUILD 的参数）----
            pkl.write('(');             // MARK

            // training = True
            writeString(pkl, "training");
            pkl.write(0x88);            // NEWTRUE
            binput();

            // _parameters
            writeString(pkl, "_parameters");
            writeTensorDict(node.parameters, path, true);
            binput();

            // _buffers
            writeString(pkl, "_buffers");
            writeTensorDict(node.buffers, path, false);
            binput();

            // _non_persistent_buffers_set = set()
            writeString(pkl, "_non_persistent_buffers_set");
            writeEmptySet();
            binput();

            // 各种 hook 字典（都是空的 OrderedDict）
            String[] hookKeys = {
                "_backward_pre_hooks", "_backward_hooks",
                "_forward_hooks", "_forward_hooks_with_kwargs",
                "_forward_hooks_always_called",
                "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs",
                "_state_dict_hooks", "_state_dict_pre_hooks",
                "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks",
            };
            for (String k : hookKeys) {
                writeString(pkl, k);
                writeEmptyOrderedDict();
                binput();
            }

            // _is_full_backward_hook = None
            writeString(pkl, "_is_full_backward_hook");
            pkl.write('N');             // NONE
            binput();

            // _modules
            writeString(pkl, "_modules");
            pkl.write('}');             // EMPTY_DICT
            binput();
            for (Map.Entry<String, ModelNode> e : node.modules.entrySet()) {
                writeString(pkl, e.getKey());
                writeModule(e.getValue(), join(path, e.getKey()));
                pkl.write('s');         // SETITEM
            }

            // 其它属性（超参数等）；'training' 已在上面单独写过，跳过。
            // 'bias' 若已有同名参数（Parameter），也不能再写成普通属性 ——
            // 否则 Python 反序列化后 nn.Linear.bias 会变成 bool 而不是 Tensor。
            for (Map.Entry<String, Object> e : node.attributes.entrySet()) {
                if ("training".equals(e.getKey())) continue;
                if ("bias".equals(e.getKey()) && node.parameters.containsKey("bias")) continue;
                writeString(pkl, e.getKey());
                writeScalar(e.getValue());
                binput();
            }

            pkl.write('u');             // SETITEMS
            pkl.write('b');             // BUILD
        }

        /** 写一个 {@code name -> Tensor} 的 dict。 */
        private void writeTensorDict(Map<String, PT.TensorData> tensors, String path,
                                     boolean asParameter) throws IOException {
            pkl.write('}');             // EMPTY_DICT
            binput();
            for (Map.Entry<String, PT.TensorData> e : tensors.entrySet()) {
                writeString(pkl, e.getKey());
                writeTensor(e.getValue(), path, asParameter);
                pkl.write('s');         // SETITEM
            }
        }

        /**
         * 写一个张量（{@code _rebuild_tensor_v2}），
         * 参数则再包一层 {@code _rebuild_parameter}。
         */
        private void writeTensor(PT.TensorData td, String path, boolean asParameter)
                throws IOException {
            String key = path.isEmpty() ? td.name : join(path, td.name);
            byte[] raw = toBytes(td);
            Storage st = new Storage(td.dtype.name(), raw);
            storages.add(st);
            int si = storages.size() - 1;

            if (asParameter) {
                // torch._utils._rebuild_parameter(tensor, requires_grad, backward_hooks)
                pkl.write('c');
                writeLine(pkl, "torch._utils");
                writeLine(pkl, "_rebuild_parameter");
                pkl.write('(');         // MARK (args)
                writeRebuildTensorBody(si, st, td);
                pkl.write(0x88);        // NEWTRUE (requires_grad=True)
                writeEmptyOrderedDict();
                pkl.write('t');         // TUPLE
                pkl.write('R');         // REDUCE
            } else {
                writeRebuildTensorBody(si, st, td);
            }
        }

        /** 写 {@code _rebuild_tensor_v2(...)} 的 REDUCE 调用。 */
        private void writeRebuildTensorBody(int storageIndex, Storage storage,
                                            PT.TensorData td) throws IOException {
            pkl.write('c');
            writeLine(pkl, "torch._utils");
            writeLine(pkl, "_rebuild_tensor_v2");
            pkl.write('(');             // MARK (args)
            pkl.write('(');             // MARK (persistent id)
            writeString(pkl, "storage");
            pkl.write('c');
            writeLine(pkl, "torch");
            writeLine(pkl, storage.dtypeClass());
            writeString(pkl, String.valueOf(storageIndex));
            writeString(pkl, "cpu");
            writeInt(pkl, storage.data.length / storage.elementSize());
            pkl.write('t');             // TUPLE
            pkl.write('Q');             // BINPERSID
            writeInt(pkl, 0);            // storage_offset
            // size
            pkl.write('(');
            for (long d : td.shape) writeInt(pkl, (int) d);
            pkl.write('t');
            // stride（连续张量）
            pkl.write('(');
            for (long st : contiguousStrides(td.shape)) writeLongVal(pkl, st);
            pkl.write('t');
            pkl.write(0x89);            // NEWFALSE (requires_grad)
            writeEmptyOrderedDict();    // backward_hooks
            pkl.write('t');             // TUPLE
            pkl.write('R');             // REDUCE
        }

        // ------------------------------------------------------------------
        // 基础片段
        // ------------------------------------------------------------------

        /** 写空的 {@code collections.OrderedDict()}。 */
        private void writeEmptyOrderedDict() throws IOException {
            pkl.write('c');
            writeLine(pkl, "collections");
            writeLine(pkl, "OrderedDict");
            pkl.write(')');             // EMPTY_TUPLE
            pkl.write('R');             // REDUCE
        }

        /** 写空的 {@code set()}。 */
        private void writeEmptySet() throws IOException {
            pkl.write('c');
            writeLine(pkl, "__builtin__");
            writeLine(pkl, "set");
            pkl.write(']');             // EMPTY_LIST
            pkl.write(0x85);            // TUPLE1
            pkl.write('R');             // REDUCE
        }

        /** 写一个标量属性（int / bool / str / None）。 */
        private void writeScalar(Object v) throws IOException {
            if (v == null) {
                pkl.write('N');         // NONE
            } else if (v instanceof Boolean) {
                pkl.write(((Boolean) v) ? 0x88 : 0x89);   // NEWTRUE / NEWFALSE
            } else if (v instanceof Number) {
                writeInt(pkl, ((Number) v).intValue());
            } else {
                writeString(pkl, String.valueOf(v));
            }
        }

        /** BINPUT（memo 化），返回 memo 索引。 */
        private void binput() throws IOException {
            pkl.write('q');             // BINPUT
            pkl.write(memo++ & 0xff);
        }

        // ------------------------------------------------------------------
        // 输出
        // ------------------------------------------------------------------

        void flush(File file) throws IOException {
            String rootName = "archive";
            try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
                ZipEntry pe = new ZipEntry(rootName + "/data.pkl");
                pe.setMethod(ZipEntry.DEFLATED);
                zos.putNextEntry(pe);
                zos.write(pkl.toByteArray());
                zos.closeEntry();

                writeZipEntry(zos, rootName + "/byteorder", "little".getBytes(StandardCharsets.US_ASCII));
                writeZipEntry(zos, rootName + "/version", "2".getBytes(StandardCharsets.US_ASCII));
                writeZipEntry(zos, rootName + "/.format_version", "1".getBytes(StandardCharsets.US_ASCII));
                writeZipEntry(zos, rootName + "/.storage_alignment", "64".getBytes(StandardCharsets.US_ASCII));

                for (int i = 0; i < storages.size(); i++) {
                    writeZipEntry(zos, rootName + "/data/" + i, storages.get(i).data);
                }
            }
        }
    }

    /**
     * 把 Python 类名（可能是全路径，也可能只是短名）转成
     * {@code [module, className]}。
     */
    static String[] pythonClass(String className) {
        if (className == null || className.isEmpty()) {
            return new String[]{"torch.nn.modules", "Module"};
        }
        if (className.indexOf('.') >= 0) {
            int i = className.lastIndexOf('.');
            return new String[]{className.substring(0, i), className.substring(i + 1)};
        }
        String[] known = {
            "Linear", "Embedding", "LayerNorm", "BatchNorm1d", "BatchNorm2d",
            "Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d",
            "Sequential", "ModuleList", "ModuleDict",
            "ReLU", "LeakyReLU", "Sigmoid", "Tanh", "GELU", "SiLU", "Softmax",
            "Dropout", "Dropout2d", "Identity", "Flatten", "Unflatten",
            "LSTM", "GRU", "RNN", "LSTMCell", "GRUCell", "RNNCell",
            "MultiheadAttention", "TransformerEncoder", "TransformerEncoderLayer",
            "TransformerDecoder", "TransformerDecoderLayer",
        };
        for (String k : known) {
            if (k.equals(className)) {
                return new String[]{"torch.nn.modules", className};
            }
        }
        // 未知类：放到 torch.nn 下，Python 侧需要自行注册
        return new String[]{"torch.nn", className};
    }

    static String join(String a, String b) {
        return a == null || a.isEmpty() ? b : a + "." + b;
    }

    /** 一个 storage（zip 里的 data/N）。 */
    static final class Storage {
        final String dtype;
        final byte[] data;
        Storage(String dtype, byte[] data) {
            // PT.DataType.name() is UPPERCASE ("FLOAT64"); switches below use lowercase.
            String d = dtype == null ? "float32"
                    : dtype.toLowerCase(java.util.Locale.ROOT);
            switch (d) {
                case "float": d = "float32"; break;
                case "double": d = "float64"; break;
                case "half": d = "float16"; break;
                case "long": d = "int64"; break;
                case "int": d = "int32"; break;
                case "short": d = "int16"; break;
                case "char": d = "int8"; break;
                case "byte": d = "uint8"; break;
                default: break;
            }
            this.dtype = d;
            this.data = data;
        }
        int elementSize() {
            switch (dtype) {
                case "float64": case "complex128": case "int64": case "long": return 8;
                case "float16": case "bfloat16": case "int16": return 2;
                case "int8": case "uint8": case "bool": return 1;
                default: return 4;
            }
        }
        String dtypeClass() {
            switch (dtype) {
                case "float64": return "DoubleStorage";
                case "float16": return "HalfStorage";
                case "bfloat16": return "BFloat16Storage";
                case "int64": return "LongStorage";
                case "int32": return "IntStorage";
                case "int16": return "ShortStorage";
                case "int8": return "CharStorage";
                case "uint8": return "ByteStorage";
                case "bool": return "BoolStorage";
                default: return "FloatStorage";
            }
        }
    }

    /** 写文件时的张量占位。 */
    static final class TensorRef {
        final String name;
        final PT.TensorData data;
        TensorRef(String name, PT.TensorData data) {
            this.name = name;
            this.data = data;
        }
    }

    /**
     * 模型结构中的一个节点（对应 Python 的一个 {@code nn.Module}）。
     */
    public static final class ModelNode {
        /** Python 类名，例如 {@code torch.nn.modules.linear.Linear}。 */
        public String className;
        /** 子模块（{@code _modules}）。 */
        public final Map<String, ModelNode> modules = new LinkedHashMap<>();
        /** 参数名 -> 张量（{@code _parameters}）。 */
        public final Map<String, PT.TensorData> parameters = new LinkedHashMap<>();
        /** buffer 名 -> 张量（{@code _buffers}）。 */
        public final Map<String, PT.TensorData> buffers = new LinkedHashMap<>();
        /** 其它普通属性（超参数等）。 */
        public final Map<String, Object> attributes = new LinkedHashMap<>();

        /** 递归收集所有张量，key 用点号路径。 */
        public void collectTensors(String prefix, Map<String, PT.TensorData> out) {
            for (Map.Entry<String, PT.TensorData> e : parameters.entrySet()) {
                out.put(prefix.isEmpty() ? e.getKey() : prefix + "." + e.getKey(), e.getValue());
            }
            for (Map.Entry<String, PT.TensorData> e : buffers.entrySet()) {
                out.put(prefix.isEmpty() ? e.getKey() : prefix + "." + e.getKey(), e.getValue());
            }
            for (Map.Entry<String, ModelNode> e : modules.entrySet()) {
                e.getValue().collectTensors(prefix.isEmpty() ? e.getKey() : prefix + "." + e.getKey(), out);
            }
        }

        /** 转成 pickle 对象树（用于写出）。 */
        void toPickle(Map<String, Object> out, String prefix) {
            for (Map.Entry<String, ModelNode> e : modules.entrySet()) {
                Map<String, Object> child = new LinkedHashMap<>();
                e.getValue().toPickle(child, prefix.isEmpty() ? e.getKey() : prefix + "." + e.getKey());
                out.put(e.getKey(), child);
            }
        }

        @Override public String toString() {
            return className + "{params=" + parameters.keySet() + ", modules=" + modules.keySet() + "}";
        }
    }

    /**
     * 原生 {@code .pt} 文件的解析结果。
     */
    public static final class NativeModel {
        /** 根节点（顶层对象）。 */
        public ModelNode root;
        /** pickle 协议版本。 */
        public int pickleProtocol;
        /** 字节序（"little" / "big"）。 */
        public String byteOrder = "little";
        /**
         * storage 表（key -> 原始字节）。
         *
         * <p>值的类型：</p>
         * <ul>
         *   <li>{@code byte[]} —— 小文件走普通读取；</li>
         *   <li>{@link MappedByteBuffer} —— 大文件走<b>内存映射</b>，
         *       零拷贝、按需分页，避免把整个模型读进堆内存。</li>
         * </ul>
         */
        public Map<String, Object> storages = Collections.emptyMap();

        /** 取出所有张量（点号路径）。 */
        public Map<String, PT.TensorData> tensors() {
            Map<String, PT.TensorData> out = new LinkedHashMap<>();
            if (root != null) root.collectTensors("", out);
            return out;
        }

        @Override public String toString() {
            return "NativeModel{protocol=" + pickleProtocol
                    + ", tensors=" + (root == null ? 0 : tensors().size()) + "}";
        }
    }

    // ------------------------------------------------------------------
    // pickle 树 -> ModelNode
    // ------------------------------------------------------------------

    /**
     * 把 {@link Pickle} 解析出来的对象树转成 {@link ModelNode}。
     */
    static class NodeBuilder {
        private final Map<String, Object> storages;
        /**
         * <b>元数据模式</b>：为 {@code true} 时只统计张量个数与形状，
         * <b>不把 storage 数据展开成 Java 数组</b>。
         *
         * <p>用于「验证文件能不能解析」的轻量场景 ——
         * 一个 0.5B 模型的 BF16 权重有 1.3 亿元素，
         * 全部展开会让堆占用上 GB 级，与后续的回填叠加就 OOM。</p>
         */
        private final boolean metadataOnly;
        /**
         * <b>流式模式</b>：为 {@code true} 时，解析出的 {@link PT.TensorData}
         * <b>不累积</b>到 {@link ModelNode} 里，只通过 {@link #onTensor} 回调通知。
         *
         * <p>这是「堆峰值只与单个最大张量相关」的关键：
         * 若还累积到 node.parameters，所有张量的 Java 数组会一直留在堆里，
         * 流式改造就白做了。</p>
         */
        private final boolean streaming;

        NodeBuilder(Map<String, Object> storages) {
            this(storages, false, false);
        }

        NodeBuilder(Map<String, Object> storages, boolean metadataOnly) {
            this(storages, metadataOnly, false);
        }

        NodeBuilder(Map<String, Object> storages, boolean metadataOnly, boolean streaming) {
            this.storages = storages;
            this.metadataOnly = metadataOnly;
            this.streaming = streaming;
        }

        /** 流式模式下不累积张量（只回调）。 */
        private void keep(ModelNode node, String key, PT.TensorData td) {
            if (!streaming) node.parameters.put(key, td);
        }

        /** 流式模式下不累积 buffer（只回调）。 */
        private void keepBuffer(ModelNode node, String key, PT.TensorData td) {
            if (!streaming) node.buffers.put(key, td);
        }

        ModelNode build(Object obj) {
            return build(obj, "");
        }

        ModelNode build(Object obj, String prefix) {
            if (obj == null) return null;
            ModelNode node = new ModelNode();

            // 顶层是一个 PythonObject（nn.Module 实例）
            if (obj instanceof Pickle.PythonObject) {
                Pickle.PythonObject po = (Pickle.PythonObject) obj;
                node.className = po.className();
                Map<String, Object> state = po.dict();
                if (state != null) fill(node, state, prefix);
                return node;
            }
            if (obj instanceof Map) {
                fill(node, asMap(obj), prefix);
                return node;
            }
            return node;
        }

        /**
         * 每解析出一个张量就回调一次（流式模式）。
         *
         * <p>默认什么都不做 —— 非流式模式只收集到 {@link ModelNode} 里。</p>
         *
         * @param name 张量全名（点号路径）
         * @param td   张量数据
         */
        void onTensor(String name, PT.TensorData td) {
        }

        @SuppressWarnings("unchecked")
        private static Map<String, Object> asMap(Object obj) {
            Map<String, Object> out = new LinkedHashMap<>();
            if (obj instanceof Map) {
                for (Map.Entry<Object, Object> e : ((Map<Object, Object>) obj).entrySet()) {
                    out.put(String.valueOf(e.getKey()), e.getValue());
                }
            }
            return out;
        }

        @SuppressWarnings("unchecked")
        private void fill(ModelNode node, Map<String, Object> state, String prefix) {
            for (Map.Entry<String, Object> e : state.entrySet()) {
                String key = e.getKey();
                Object v = e.getValue();

                if ("_parameters".equals(key)) {
                    Map<String, Object> params = asMap(v);
                    for (Map.Entry<String, Object> pe : params.entrySet()) {
                        PT.TensorData td = toTensor(pe.getKey(), pe.getValue());
                        if (td != null) {
                            keep(node, pe.getKey(), td);
                            onTensor(join(prefix, pe.getKey()), td);
                        }
                    }
                } else if ("_buffers".equals(key)) {
                    Map<String, Object> bufs = asMap(v);
                    for (Map.Entry<String, Object> pe : bufs.entrySet()) {
                        PT.TensorData td = toTensor(pe.getKey(), pe.getValue());
                        if (td != null) {
                            keepBuffer(node, pe.getKey(), td);
                            onTensor(join(prefix, pe.getKey()), td);
                        }
                    }
                } else if ("_modules".equals(key)) {
                    Map<String, Object> mods = asMap(v);
                    for (Map.Entry<String, Object> me : mods.entrySet()) {
                        ModelNode child = build(me.getValue(), join(prefix, me.getKey()));
                        if (child != null) node.modules.put(me.getKey(), child);
                    }
                } else if (key.startsWith("_")) {
                    // 其它下划线开头的内部字段，忽略
                } else {
                    // Tensor first (flat state_dict values are _rebuild_tensor_v2
                    // PythonObjects, which are also PythonObjects) — recursing
                    // into them as submodules would silently drop every tensor.
                    PT.TensorData td = toTensor(key, v);
                    if (td != null) {
                        keep(node, key, td);
                        onTensor(join(prefix, key), td);
                    } else if (v instanceof Map || v instanceof Pickle.PythonObject) {
                        // Nested state-dict / submodule / checkpoint wrapper, e.g.
                        // {"model_state_dict": {w: tensor,...}, "epoch": 5} or {layer: {weight: tensor}}.
                        // Recurse so collectTensors() yields dotted paths instead of dropping tensors.
                        ModelNode child = build(v, join(prefix, key));
                        if (child != null && (!child.parameters.isEmpty() || !child.buffers.isEmpty() || !child.modules.isEmpty())) {
                            node.modules.put(key, child);
                        } else {
                            node.attributes.put(key, simplify(v));
                        }
                    } else {
                        node.attributes.put(key, simplify(v));
                    }
                }
            }
        }

        /** 把 pickle 里的张量对象转成 {@link PT.TensorData}。 */
        PT.TensorData toTensor(String name, Object obj) {
            // 情况 1：_rebuild_tensor_v2 的结果 -> Pickle.PythonObject，
            //         其 callable 是 GlobalRef(torch._utils, _rebuild_tensor_v2)
            // 情况 2：_rebuild_parameter 包着 _rebuild_tensor_v2
            if (obj instanceof Pickle.PythonObject) {
                Pickle.PythonObject po = (Pickle.PythonObject) obj;
                Object callable = po.callable();
                Object args = po.args();

                if (callable instanceof Pickle.QualifiedClass) {
                    String cn = ((Pickle.QualifiedClass) callable).qualifiedName();
                    if (cn.endsWith("_rebuild_tensor_v2") || cn.endsWith("_rebuild_tensor")) {
                        return fromRebuildArgs(name, args);
                    }
                    if (cn.endsWith("_rebuild_parameter")) {
                        // args = (tensor, requires_grad, backward_hooks)
                        if (args instanceof List && !((List<?>) args).isEmpty()) {
                            return toTensor(name, ((List<?>) args).get(0));
                        }
                    }
                }
            }
            return null;
        }

        /** 从 _rebuild_tensor_v2 的参数里解出张量。 */
        private PT.TensorData fromRebuildArgs(String name, Object args) {
            if (!(args instanceof List)) return null;
            List<?> a = (List<?>) args;
            if (a.size() < 4) return null;

            // a[0]: persistent id -> storage 引用
            if (!(a.get(0) instanceof Pickle.PersistentId)) return null;
            Pickle.PersistentId pid = (Pickle.PersistentId) a.get(0);

            String dtype = dtypeFromClass(pid.dtypeClass());
            long[] shape = toLongArray(a.get(2));
            long offset = asLong(a.get(1));

            Object raw = storages.get(pid.storageKey());
            if (raw == null) {
                // 有些文件把 storage 直接内联在 pickle 里
                return null;
            }
            try {
                // ★ 元数据模式：只算字节数，不展开数据 ★
                if (metadataOnly) {
                    PT.DataType dt = PT.DataType.fromString(dtype);
                    int es = dt.elementSize();
                    long n = 1;
                    for (long d : shape) n *= d;
                    return new PT.TensorData(name, dt, shape, new byte[0]);
                }
                return fromBytes(name, dtype, raw, shape, offset, toLongArray(a.get(3)));
            } catch (IOException ex) {
                return null;
            }
        }

        private static String dtypeFromClass(String cls) {
            String n = cls;
            int dot = n.lastIndexOf('.');
            if (dot >= 0) n = n.substring(dot + 1);
            n = n.replace("Storage", "");
            switch (n) {
                case "Float": return "float32";
                case "Double": return "float64";
                case "Half": return "float16";
                case "BFloat16": return "bfloat16";
                case "Long": return "int64";
                case "Int": return "int32";
                case "Short": return "int16";
                case "Char": return "int8";
                case "Byte": return "uint8";
                case "Bool": return "bool";
                default: return "float32";
            }
        }

        private static long[] toLongArray(Object o) {
            if (o instanceof List) {
                List<?> l = (List<?>) o;
                long[] out = new long[l.size()];
                for (int i = 0; i < out.length; i++) out[i] = asLong(l.get(i));
                return out;
            }
            return new long[0];
        }

        private static long asLong(Object o) {
            if (o == null) return 0;
            if (o instanceof Number) return ((Number) o).longValue();
            if (o instanceof Boolean) return ((Boolean) o) ? 1 : 0;
            try { return Long.parseLong(String.valueOf(o)); }
            catch (NumberFormatException ex) { return 0; }
        }

        /** 把 pickle 值简化成 Java 的基本类型（便于展示）。 */
        @SuppressWarnings("unchecked")
        private static Object simplify(Object v) {
            if (v == null) return null;
            if (v instanceof Number || v instanceof Boolean || v instanceof String) return v;
            if (v instanceof Pickle.QualifiedClass) {
                return ((Pickle.QualifiedClass) v).qualifiedName();
            }
            if (v instanceof Pickle.PersistentId) {
                Pickle.PersistentId pid = (Pickle.PersistentId) v;
                return "storage(" + pid.dtypeClass() + ", " + pid.storageKey() + ")";
            }
            if (v instanceof Pickle.PythonObject) {
                return ((Pickle.PythonObject) v).className();
            }
            if (v instanceof List) {
                List<Object> out = new ArrayList<>();
                for (Object o : (List<?>) v) out.add(simplify(o));
                return out;
            }
            if (v instanceof Map) {
                Map<String, Object> out = new LinkedHashMap<>();
                for (Map.Entry<Object, Object> e : ((Map<Object, Object>) v).entrySet()) {
                    out.put(String.valueOf(e.getKey()), simplify(e.getValue()));
                }
                return out;
            }
            return v.toString();
        }
    }
}
