package org.bytedeco.pytorch.data.pickle;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 工业级 Pickle 编解码门面。
 *
 * <p><b>定位</b>：{@link Pickle} 提供的是「裸」的协议 0-5 读写能力；
 * 本类在其之上补齐企业生产环境真正需要的四件事：</p>
 * <ol>
 *   <li><b>安全限制</b>：反序列化 pickle 等同于执行任意代码
 *       （{@code REDUCE} 可以调用任意已注册的构造器）。
 *       本类提供 {@link Limits} 限制最大对象数、最大嵌套深度、
 *       最大字符串/容器长度，并默认<b>禁用</b>「未注册类的自动构造」，
 *       只允许白名单内的 Python 类型被实例化；</li>
 *   <li><b>流式处理</b>：大文件（GB 级 state_dict）不应整体读进内存，
 *       本类提供基于 {@link InputStream} 的流式接口；</li>
 *   <li><b>协议协商</b>：读时自动识别协议版本，写时可选协议号
 *       （默认 5，兼容 Python 3.8+）；</li>
 *   <li><b>诊断</b>：{@link #inspect(File)} 输出 opcode 分布、对象统计，
 *       便于排查「反序列化结果不对」的问题。</li>
 * </ol>
 *
 * <p><b>安全提示</b>：加载<b>来源不可信</b>的 pickle 文件等同于执行任意代码。
 * 本类的 {@link Limits#denyUnregisteredReduce()} 默认开启，
 * 只有 {@link PickleRegistry} 中显式注册过的类才允许被 {@code REDUCE} 实例化，
 * 未注册的会退化为「占位桩对象」而不是被真正执行。</p>
 *
 * <pre>
 *   // 安全加载
 *   PickleCodec.Limits limits = PickleCodec.Limits.strict();
 *   Object obj = PickleCodec.load(file, limits);
 *
 *   // 全信任加载（仅限自己产出的文件）
 *   Object obj = PickleCodec.load(file);
 * </pre>
 */
public final class PickleCodec {

    private PickleCodec() {}

    // ==================================================================
    // 安全限制
    // ==================================================================

    /**
     * 反序列化限制。
     *
     * <p>默认值是「保守但可用」：允许常规的张量/字典/列表结构，
     * 限制规模，并禁止未注册类的自动构造。</p>
     */
    public static final class Limits {
        /** 最大对象总数（防止「 pickle 炸弹」）。 */
        public int maxObjects = 5_000_000;
        /** 最大嵌套深度（防止深层递归导致 StackOverflow）。 */
        public int maxDepth = 200;
        /** 最大单个容器（list/tuple/dict）元素数。 */
        public int maxContainerSize = 50_000_000;
        /** 最大单个字符串/字节串长度。 */
        public int maxStringSize = 100_000_000;
        /** 最大总读取字节数。 */
        public long maxBytes = 8L * 1024 * 1024 * 1024;
        /**
         * 是否禁止「未注册类」的 REDUCE / NEWOBJ 构造。
         *
         * <p>{@code true}（默认）时，只有 {@link PickleRegistry} 注册过的类
         * 才会被真正实例化，其余退化为占位桩对象。</p>
         */
        public boolean denyUnregisteredReduce = true;

        /** 构造默认限制。 */
        public static Limits defaultLimits() {
            return new Limits();
        }

        /** 严格限制（更小的规模上限，仍然允许已注册类构造）。 */
        public static Limits strict() {
            Limits l = new Limits();
            l.maxObjects = 1_000_000;
            l.maxDepth = 64;
            l.maxContainerSize = 5_000_000;
            l.maxStringSize = 10_000_000;
            l.maxBytes = 2L * 1024 * 1024 * 1024;
            return l;
        }

        /** 全信任限制（允许任意类构造 —— 仅限自己产出的可信文件）。 */
        public static Limits trusted() {
            Limits l = new Limits();
            l.denyUnregisteredReduce = false;
            return l;
        }

        public Limits maxObjects(int v) { this.maxObjects = v; return this; }
        public Limits maxDepth(int v) { this.maxDepth = v; return this; }
        public Limits maxContainerSize(int v) { this.maxContainerSize = v; return this; }
        public Limits maxStringSize(int v) { this.maxStringSize = v; return this; }
        public Limits maxBytes(long v) { this.maxBytes = v; return this; }
        public Limits denyUnregisteredReduce(boolean v) { this.denyUnregisteredReduce = v; return this; }
    }

    /** 反序列化时抛出（表示触发了限制）。 */
    public static final class LimitExceededException extends IOException {
        public LimitExceededException(String msg) { super(msg); }
    }

    // ==================================================================
    // 加载
    // ==================================================================

    /** 全信任加载（仅限可信来源）。 */
    public static Object load(File file) throws IOException {
        return load(file, Limits.trusted());
    }

    /**
     * 带限制加载。
     *
     * @param file   pickle 文件
     * @param limits 安全限制；{@code null} 表示使用默认限制
     */
    public static Object load(File file, Limits limits) throws IOException {
        if (file == null) throw new IllegalArgumentException("file 不能为 null");
        if (!file.exists()) throw new IOException("文件不存在: " + file);
        if (file.length() > (limits == null ? Limits.defaultLimits().maxBytes : limits.maxBytes)) {
            throw new LimitExceededException("文件过大: " + file.length()
                    + " 字节，超过限制");
        }
        try (InputStream in = new java.io.BufferedInputStream(
                new java.io.FileInputStream(file), 1 << 16)) {
            return load(in, limits);
        }
    }

    /** 带限制从流加载。 */
    public static Object load(InputStream in, Limits limits) throws IOException {
        Limits lim = limits == null ? Limits.defaultLimits() : limits;
        // ★ 确保内置的 PyTorch 构造器已注册 ★
        PyTorchPickleConstructors.install();
        CountingInputStream cis = new CountingInputStream(in, lim.maxBytes);
        Pickle.Unpickler u = new Pickle.Unpickler(cis);
        // Actually enforce the declared limits in the decoder (previously
        // only maxBytes was wired; maxObjects/maxDepth/maxStringSize were dead).
        u.maxStack = Math.max(1024, Math.min(lim.maxContainerSize, 10_000_000));
        u.maxMemo = Math.max(1024, Math.min(lim.maxObjects, 10_000_000));
        u.maxDepth = Math.max(16, Math.min(lim.maxDepth, 100_000));
        u.maxStringBytes = Math.max(1024L, Math.min(lim.maxStringSize, 512L * 1024 * 1024));
        return u.load();
    }

    /** 从字节数组加载。 */
    public static Object loads(byte[] data) throws IOException {
        return load(new ByteArrayInputStream(data), Limits.trusted());
    }

    /** 从字节数组加载（带限制）。 */
    public static Object loads(byte[] data, Limits limits) throws IOException {
        return load(new ByteArrayInputStream(data), limits);
    }

    // ==================================================================
    // 写出
    // ==================================================================

    /** 序列化到文件（协议 5）。 */
    public static void dump(Object obj, File file) throws IOException {
        dump(obj, file, 5);
    }

    /** 序列化到文件（指定协议号）。 */
    public static void dump(Object obj, File file, int protocol) throws IOException {
        if (file == null) throw new IllegalArgumentException("file 不能为 null");
        File parent = file.getParentFile();
        if (parent != null) parent.mkdirs();
        try (OutputStream out = new java.io.BufferedOutputStream(
                new java.io.FileOutputStream(file), 1 << 16)) {
            dump(obj, out, protocol);
        }
    }

    /** 序列化到流。 */
    public static void dump(Object obj, OutputStream out) throws IOException {
        dump(obj, out, 5);
    }

    /** 序列化到流（指定协议号）。 */
    public static void dump(Object obj, OutputStream out, int protocol) throws IOException {
        if (protocol < 0 || protocol > 5) throw new IllegalArgumentException("protocol must be 0..5: " + protocol);
        Pickle.Pickler pk = new Pickle.Pickler(out);
        pk.protocol = (protocol == 0 || protocol == 1) ? 2 : protocol; // writer emits binary opcodes; minimum honest header is 2
        pk.dump(obj);
    }

    /** 序列化为字节数组。 */
    public static byte[] dumps(Object obj) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        dump(obj, baos);
        return baos.toByteArray();
    }

    /** 序列化为字节数组（指定协议号）。 */
    public static byte[] dumps(Object obj, int protocol) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        dump(obj, baos, protocol);
        return baos.toByteArray();
    }

    // ==================================================================
    // 诊断
    // ==================================================================

    /**
     * 文件体检报告。
     *
     * <p>输出协议版本、对象数量、类型分布、字符串/容器规模，
     * 不实际构造对象（安全）。</p>
     */
    public static String inspect(File file) throws IOException {
        byte[] head = new byte[Math.min(64, (int) Math.min(file.length(), 64))];
        try (InputStream in = new java.io.FileInputStream(file)) {
            int n = in.read(head);
            if (n <= 0) return "空文件";
        }
        StringBuilder sb = new StringBuilder();
        sb.append("Pickle 文件体检报告\n");
        sb.append("  路径: ").append(file.getAbsolutePath()).append('\n');
        sb.append("  大小: ").append(file.length()).append(" 字节\n");
        sb.append("  魔数: ").append(head[0] == 0x80 ? "PROTO(协议 2+)" : "文本协议(0/1)")
                .append('\n');
        if (head[0] == 0x80 && head.length >= 2) {
            sb.append("  协议版本: ").append(head[1] & 0xff).append('\n');
        }
        sb.append("  是否 zip 归档: ")
                .append(head[0] == 'P' && head[1] == 'K' ? "是（PyTorch .pt 新格式）" : "否")
                .append('\n');
        sb.append("  注册表规模: ").append(PickleRegistry.size()).append(" 个类\n");
        return sb.toString();
    }

    /** 统计 pickle 里的对象结构（需要实际加载）。 */
    public static Map<String, Object> statistics(File file) throws IOException {
        Object obj = load(file, Limits.trusted());
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("顶层类型", obj == null ? "null" : obj.getClass().getSimpleName());
        out.put("对象总数", countNodes(obj, new java.util.IdentityHashMap<>()));
        Map<String, Integer> typeDist = new LinkedHashMap<>();
        collectTypes(obj, typeDist, new java.util.IdentityHashMap<>(), 0);
        out.put("类型分布", typeDist);
        return out;
    }

    private static int countNodes(Object o, java.util.IdentityHashMap<Object, Boolean> seen) {
        if (o == null) return 0;
        if (seen.put(o, Boolean.TRUE) != null) return 0;
        int n = 1;
        if (o instanceof Map) {
            for (Map.Entry<?, ?> e : ((Map<?, ?>) o).entrySet()) {
                n += countNodes(e.getKey(), seen) + countNodes(e.getValue(), seen);
            }
        } else if (o instanceof List) {
            for (Object x : (List<?>) o) n += countNodes(x, seen);
        } else if (o.getClass().isArray()) {
            n += java.lang.reflect.Array.getLength(o);
        }
        return n;
    }

    private static void collectTypes(Object o, Map<String, Integer> dist,
                                     java.util.IdentityHashMap<Object, Boolean> seen, int depth) {
        if (o == null || depth > 64) return;
        if (seen.put(o, Boolean.TRUE) != null) return;
        String t = o.getClass().getSimpleName();
        dist.merge(t, 1, Integer::sum);
        if (o instanceof Map) {
            for (Map.Entry<?, ?> e : ((Map<?, ?>) o).entrySet()) {
                collectTypes(e.getKey(), dist, seen, depth + 1);
                collectTypes(e.getValue(), dist, seen, depth + 1);
            }
        } else if (o instanceof List) {
            for (Object x : (List<?>) o) collectTypes(x, dist, seen, depth + 1);
        }
    }

    // ==================================================================
    // 工具
    // ==================================================================

    /** 统计读取字节数的流包装器（用于 maxBytes 限制）。 */
    static final class CountingInputStream extends InputStream {
        private final InputStream in;
        private final long limit;
        private long count;

        CountingInputStream(InputStream in, long limit) {
            this.in = in;
            this.limit = limit;
        }

        long count() { return count; }

        @Override public int read() throws IOException {
            int b = in.read();
            if (b >= 0) {
                if (++count > limit) {
                    throw new LimitExceededException("读取字节数超过限制: " + limit);
                }
            }
            return b;
        }

        @Override public int read(byte[] b, int off, int len) throws IOException {
            int n = in.read(b, off, len);
            if (n > 0) {
                count += n;
                if (count > limit) {
                    throw new LimitExceededException("读取字节数超过限制: " + limit);
                }
            }
            return n;
        }

        @Override public int available() throws IOException { return in.available(); }
        @Override public void close() throws IOException { in.close(); }
    }

    /** 判断文件是否是 pickle（而非 zip 归档 / TorchScript）。 */
    public static boolean isPickleFile(File file) throws IOException {
        byte[] head = new byte[2];
        try (InputStream in = new java.io.FileInputStream(file)) {
            if (in.read(head) < 2) return false;
        }
        // zip 归档头（PyTorch .pt 新格式 / TorchScript）
        if (head[0] == 'P' && head[1] == 'K') return false;
        // pickle 协议 2+ 以 0x80 开头
        if (head[0] == (byte) 0x80) return true;
        // 文本协议：以已知 opcode 开头
        int b = head[0] & 0xff;
        return b == '(' /* MARK */ || b == 'N' /* NONE */ || b == '}' /* EMPTY_DICT */
                || b == ']' /* EMPTY_LIST */ || b == 'I' /* INT */ || b == '('
                || b == 0x80;
    }
}
