package org.bytedeco.pytorch.data.pickle;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * Pure Java pickle protocol 0-5, hardened for untrusted checkpoints and
 * high-throughput model loading. Based on CPython pickle.py.
 *
 * <p>Hardening: buffered 64KiB reader, bounded stack/memo/allocations/framing,
 * signed BigInteger LONG decoding, protocol-5 buffers, correct INST/OBJ/
 * NEWOBJ_EX/POP_MARK semantics, and registry-only REDUCE construction so
 * untrusted pickles stay inert descriptors and never execute code.</p>
 */
public class Pickle {

    // Protocol 0-3
    private static final int MARK            = 0x28; // '('
    private static final int STOP           = 0x2e; // '.'
    private static final int POP            = 0x30; // '0'
    private static final int POP_MARK      = 0x31; // '1'
    private static final int DUP            = 0x32; // '2'
    private static final int FLOAT          = 0x46; // 'F'
    private static final int INT           = 0x49; // 'I'
    private static final int BININT         = 0x4a; // 'J'
    private static final int BININT1        = 0x4b; // 'K'
    private static final int BININT2       = 0x4d; // 'M'
    private static final int LONG          = 0x4c; // 'L'
    private static final int NONE          = 0x4e; // 'N'
    private static final int PERSID         = 0x50; // 'P'
    private static final int BINPERSID    = 0x51; // 'Q'
    private static final int REDUCE        = 0x52; // 'R'
    private static final int STRING        = 0x53; // 'S'
    private static final int BINSTRING    = 0x54; // 'T'
    private static final int SHORT_BINSTRING = 0x55; // 'U'
    private static final int UNICODE      = 0x56; // 'V'
    private static final int BINUNICODE   = 0x58; // 'X'
    private static final int APPEND       = 0x61; // 'a'
    private static final int BUILD        = 0x62; // 'b'
    private static final int GLOBAL        = 0x63; // 'c'
    private static final int DICT         = 0x64; // 'd'
    private static final int APPENDS      = 0x65; // 'e'
    private static final int GET          = 0x67; // 'g'
    private static final int BINGET       = 0x68; // 'h'
    private static final int INST         = 0x69; // 'i'
    private static final int LONG_BINGET  = 0x6a; // 'j'
    private static final int LIST         = 0x6c; // 'l'
    private static final int EMPTY_LIST   = 0x5d; // ']'
    private static final int OBJ          = 0x6f; // 'o'
    private static final int EMPTY_TUPLE  = 0x29; // ')'
    private static final int PUT          = 0x70; // 'p'
    private static final int BINPUT       = 0x71; // 'q'
    private static final int LONG_BINPUT  = 0x72; // 'r'
    private static final int SETITEM      = 0x73; // 's'
    private static final int TUPLE        = 0x74; // 't'
    private static final int SETITEMS     = 0x75; // 'u'
    private static final int EMPTY_DICT   = 0x7d; // '}'
    private static final int EMPTY_STRING = 0x60; // '`'
    private static final int BINFLOAT     = 0x47; // 'G'
    private static final int SHORT_BINBYTES = 0x43; // 'C'
    private static final int BINBYTES     = 0x42; // 'B'

    // Protocol 2
    private static final int PROTO        = 0x80; // '\x80'
    private static final int NEWOBJ       = 0x81; // '\x81'
    private static final int EXT1         = 0x82; // '\x82'
    private static final int EXT2         = 0x83; // '\x83'
    private static final int EXT4         = 0x84; // '\x84'
    private static final int TUPLE1       = 0x85; // '\x85'
    private static final int TUPLE2       = 0x86; // '\x86'
    private static final int TUPLE3       = 0x87; // '\x87'
    private static final int NEWTRUE      = 0x88; // '\x88'
    private static final int NEWFALSE     = 0x89; // '\x89'
    private static final int LONG1        = 0x8a; // '\x8a'
    private static final int LONG4        = 0x8b; // '\x8b'

    // Protocol 4
    private static final int SHORT_BINUNICODE = 0x8c; // '\x8c'
    private static final int BINUNICODE8   = 0x8d; // '\x8d'
    private static final int EMPTY_SET    = 0x8f;  // '\x8f'
    private static final int ADDITEMS     = 0x90;  // '\x90'
    private static final int FROZENSET   = 0x91;  // '\x91'
    private static final int NEWOBJ_EX   = 0x92;  // '\x92'
    private static final int STACK_GLOBAL = 0x93;  // '\x93'
    private static final int MEMOIZE     = 0x94;  // '\x94'
    private static final int FRAME       = 0x95;  // '\x95'

    // Protocol 5
    private static final int BINBYTES8    = 0x8e;  // '\x8e'
    private static final int BYTEARRAY8   = 0x96;  // '\x96'
    private static final int NEXT_BUFFER  = 0x97;  // '\x97'
    private static final int READONLY_BUFFER = 0x98; // '\x98'

    private Pickle() {}

    static { PyTorchPickleConstructors.install(); }

    // ---- Public API ----

    public static Object load(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            return load(in);
        }
    }

    public static Object load(InputStream in) throws IOException {
        return new Unpickler(in).load();
    }

    public static Object loads(byte[] data) throws IOException {
        return load(new ByteArrayInputStream(data));
    }

    public static void dump(Object obj, File file) throws IOException {
        try (OutputStream out = new FileOutputStream(file)) {
            dump(obj, out);
        }
    }

    public static void dump(Object obj, OutputStream out) throws IOException {
        new Pickler(out).dump(obj);
    }

    public static byte[] dumps(Object obj) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        dump(obj, baos);
        return baos.toByteArray();
    }

    // ---- MARK sentinel ----
    static final Object MARK_SENTINEL = new Object() {
        @Override public String toString() { return "MARK"; }
    };

    /**
     * 用 {@link PickleRegistry} 里的构造器还原对象。
     *
     * <p>如果该「模块.类名」没有注册构造器，就退回到
     * {@link PythonObject} 占位对象（保持向后兼容：
     * 调用方仍能从 {@code callable()} / {@code args()} 拿到原始信息）。</p>
     */
    private static Object applyRegistered(Object callable, Object args) {
        if (callable instanceof QualifiedClass) {
            QualifiedClass qc = (QualifiedClass) callable;
            Object[] arr;
            if (args instanceof Tuple) {
                arr = ((Tuple) args).toArray();
            } else if (args instanceof Object[]) {
                arr = (Object[]) args;
            } else if (args instanceof List) {
                List<?> l = (List<?>) args;
                arr = l.toArray();
            } else if (args == null) {
                arr = new Object[0];
            } else {
                arr = new Object[]{args};
            }
            Object built = PickleRegistry.construct(qc.module, qc.name, arr);
            if (built != null) {
                return built;
            }
        }
        return new PythonObject(callable, args);
    }

    // ---- Reader hierarchy ----
    static abstract class Reader {
        static final int READER_MAX_ALLOC = 512 * 1024 * 1024;
        abstract int read() throws IOException;
        int read1() throws IOException {
            int b = read();
            if (b < 0) throw new IOException("Unexpected end of input");
            return b;
        }
        byte[] readBytes(int n) throws IOException {
            // ★ 工业级防恶意文件：负数长度直接拒绝，避免 NegativeArraySizeException ★
            if (n < 0) throw new IOException("non-positive length: " + n);
            if (n > READER_MAX_ALLOC) throw new IOException("declared length too large: " + n);
            byte[] buf = new byte[n];
            int off = 0;
            while (off < n) {
                int b = read();
                if (b < 0) throw new IOException("Unexpected end of input reading " + n + " bytes (got " + off + ")");
                buf[off++] = (byte) b;
            }
            return buf;
        }
        String readDecimalLine() throws IOException {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            int b;
            while ((b = read()) != '\n') {
                if (b < 0) throw new IOException("Unexpected end of input in decimal line");
                baos.write(b);
            }
            return baos.toString().trim();
        }
    }

    static final class TopReader extends Reader {
        PushbackInputStream in;
        @Override int read() throws IOException { return in.read(); }
    }

    static final class FrameReader extends Reader {
        private final PushbackInputStream in;
        private final int size;
        private int pos = 0;
        final Reader returnTo;
        FrameReader(PushbackInputStream in, int size, Reader returnTo) {
            this.in = in; this.size = size; this.returnTo = returnTo;
        }
        @Override int read() throws IOException {
            if (pos >= size) return -1;
            int b = in.read();
            if (b < 0) return -1;
            pos++;
            return b & 0xff;
        }
    }

    // ---- Unpickler ----
    static final class Unpickler {
        private final PushbackInputStream pin;
        // Use ArrayList instead of ArrayDeque to allow null values
        private final ArrayList<Object> stack = new ArrayList<>();
        private final List<Object> memo = new ArrayList<>();
        private int memoCursor = 0;
        // Enterprise bounds (configurable for embedded use).
        int maxStack = 10_000_000;
        int maxMemo = 10_000_000;
        int maxDepth = 2048;
        long maxStringBytes = 512L * 1024 * 1024;
        long objectsSeen = 0;
        List<Object> buffers;
        int bufferIndex = 0;
        void setBuffers(List<Object> bufs) { this.buffers = bufs; }
        private int protocol = 4;
        final TopReader top = new TopReader();

        Unpickler(InputStream in) {
            if (in instanceof PushbackInputStream) {
                // Preserve caller-supplied pushback stream verbatim: sequential
                // loads (torch legacy storage streams) rely on exact position.
                this.pin = (PushbackInputStream) in;
            } else {
                java.io.InputStream bin = (in instanceof java.io.BufferedInputStream) ? in : new java.io.BufferedInputStream(in, 1 << 16);
                this.pin = (bin instanceof PushbackInputStream) ? (PushbackInputStream) bin : new PushbackInputStream(bin, 16);
            }
            top.in = this.pin;
        }

        Object load() throws IOException {
            // ★ 协议 0 / 1 的 pickle 流<b>没有</b> PROTO 头 ★
            // Python 的 pickle.load 对协议 0/1 是允许的（默认协议 0 是历史格式）。
            // 之前强制要求 PROTO，导致无法读取 Python 产出的协议 0/1 文件。
            int op = top.read1();
            if (op == PROTO) {
                int proto = top.read1();
                if (proto < 0 || proto > 5) throw new IOException("Unsupported protocol: " + proto);
                this.protocol = proto;
            } else {
                // 协议 0 / 1：没有 PROTO 头，把第一个 opcode 交回 dispatch 处理
                this.protocol = 0;
                dispatch(op, top);
            }

            Reader r = top;
            boolean gotStop = false;
            while (true) {
                int next = r.read();
                if (next < 0) {
                    // End of frame or stream
                    if (r instanceof FrameReader) {
                        r = ((FrameReader) r).returnTo;
                        continue;
                    }
                    // EOF at top level
                    break;
                }
                if (next == FRAME) {
                    long size = readLong64(r);
                    if (size > Integer.MAX_VALUE) throw new IOException("FRAME too large: " + size);
                    r = new FrameReader(pin, (int) size, r);
                    continue;
                }
                if (next == STOP) {
                    gotStop = true;
                    if (r instanceof FrameReader) {
                        r = ((FrameReader) r).returnTo;
                        continue;
                    }
                    break;
                }
                if (next == PROTO) { r.read1(); continue; }
                dispatch(next, r);
            }
            if (stack.isEmpty()) return null;
            return stack.get(stack.size() - 1);
        }

        private long readLong64(Reader r) throws IOException {
            byte[] b = r.readBytes(8);
            return ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getLong();
        }

        /**
         * 查找栈上最近压入的（最靠顶的）MARK 位置。
         *
         * <p><b>语义</b>：Python pickle 的 {@code LIST} / {@code TUPLE} /
         * {@code DICT} / {@code APPENDS} 等 opcode 对应的是
         * 「最近一个尚未闭合的 MARK」。当元素内部含有嵌套容器时
         * （嵌套容器自己也会压 MARK），最靠顶的 MARK 属于内层容器，
         * 因此必须从栈顶往下找第一个。</p>
         *
         * <p>例如栈布局 {@code [MARK_外, MARK_内, v]}：
         * 内层 LIST 取 {@code MARK_内}；内层处理完（MARK_内 被弹出）后，
         * 栈变成 {@code [MARK_外, v]}，外层 LIST 再取 {@code MARK_外}。</p>
         *
         * @return MARK 在栈中的下标；没有则返回 -1
         */
        private int findMark() {
            for (int i = stack.size() - 1; i >= 0; i--) {
                if (stack.get(i) == MARK_SENTINEL) return i;
            }
            return -1;
        }

        /**
         * 处理持久化 ID（persistent id）。
         *
         * <p>Python pickle 里 {@code PERSID} / {@code BINPERSID} 会把栈上
         * 构造好的 pid 元组交给 {@code persistent_load} 钩子。PyTorch 的
         * {@code torch.save} 用它来引用「外部存储」（tensor data 文件）。
         *
         * <p>这里没有真正的反序列化钩子，而是把 pid 元组原样包成一个
         * {@link PersistentId} 对象返回，调用方可以从里面取出
         * {@code ('storage', dtype, key, location, numel)} 这些信息。
         * 这样 {@code data.pkl} 的结构能被完整解析，而不需要真的把
         * storage 读进来。
         */
        private void handlePersistentId() throws IOException {
            Object pid = pop();
            push(new PersistentId(pid));
        }

        private void dispatch(int op, Reader r) throws IOException {
            switch (op) {
                // ---- Primitives ----
                case NONE: push(null); break;
                case NEWTRUE: push(Boolean.TRUE); break;
                case NEWFALSE: push(Boolean.FALSE); break;

                case INT: {
                    String s = r.readDecimalLine();
                    if (s.equals("00")) push(Boolean.FALSE);
                    else if (s.equals("01")) push(Boolean.TRUE);
                    else {
                        // ★ 工业级：超出 int 范围时回退到 Long，避免 NumberFormatException ★
                        try {
                            push(Integer.parseInt(s));
                        } catch (NumberFormatException nfe) {
                            try {
                                push(Long.parseLong(s));
                            } catch (NumberFormatException nfe2) {
                                push(new java.math.BigInteger(s));
                            }
                        }
                    }
                    break;
                }
                case BININT: push(ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt()); break;
                case BININT1: push(r.read1()); break;
                case BININT2: push(ByteBuffer.wrap(r.readBytes(2)).order(ByteOrder.LITTLE_ENDIAN).getShort() & 0xFFFF); break;
                case LONG: {
                    String s = r.readDecimalLine();
                    if (!s.isEmpty() && s.charAt(s.length() - 1) == 'L') s = s.substring(0, s.length() - 1);
                    try { push(Long.parseLong(s)); } catch (NumberFormatException e) { push(new java.math.BigInteger(s)); }
                    break;
                }
                case LONG1: {
                    int len = r.read1();
                    push(decodeLong(r.readBytes(len)));
                    break;
                }
                case LONG4: {
                    int len = ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt();
                    if (len < 0) throw new IOException("LONG4 negative: " + len);
                    push(decodeLong(r.readBytes(len)));
                    break;
                }
                case FLOAT: {
                    String s = r.readDecimalLine();
                    push(Double.parseDouble(s));
                    break;
                }
                case BINFLOAT: push(ByteBuffer.wrap(r.readBytes(8)).order(ByteOrder.BIG_ENDIAN).getDouble()); break;

                // ---- String / bytes ----
                case STRING: {
                    // Python 协议 0/1 的 STRING opcode：
                    //   S'xxx'\n     （带引号）
                    //   Sxxx\n       （不带引号，repr 形式）
                    // 字符串以换行符结尾，需要<b>整行</b>读出来再剥掉尾随的 \n。
                    //
                    // ★ 之前的实现是 `r.readBytes(r.read() == '\n' ? 0 : -1)`，
                    //   首字符不是 \n 时传入 -1 → NegativeArraySizeException。
                    //   这里改成按行读取的通用实现。
                    java.io.ByteArrayOutputStream lineBuf = new java.io.ByteArrayOutputStream();
                    int c;
                    while ((c = r.read()) >= 0) {
                        if (c == '\n') break;
                        lineBuf.write(c);
                    }
                    if (c < 0) throw new IOException("STRING: 未找到结尾换行符");
                    byte[] line = lineBuf.toByteArray();
                    if (line.length >= 2 && line[0] == line[line.length - 1]
                            && (line[0] == '"' || line[0] == '\'')) {
                        line = Arrays.copyOfRange(line, 1, line.length - 1);
                    }
                    push(processEscape(new String(line, StandardCharsets.UTF_8)));
                    break;
                }
                case EMPTY_STRING: push(""); break;
                case BINSTRING: {
                    int len = ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt();
                    if (len < 0) throw new IOException("BINSTRING negative: " + len);
                    push(new String(r.readBytes(len), StandardCharsets.ISO_8859_1));
                    break;
                }
                case SHORT_BINSTRING: {
                    int len = r.read1();
                    push(new String(r.readBytes(len), StandardCharsets.ISO_8859_1));
                    break;
                }
                case BINBYTES: {
                    int len = ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt();
                    if (len < 0) throw new IOException("BINBYTES negative: " + len);
                    push(r.readBytes(len));
                    break;
                }
                case SHORT_BINBYTES: {
                    int len = r.read1();
                    push(r.readBytes(len));
                    break;
                }
                case BINBYTES8: {
                    long len = readLong64(r);
                    if (len < 0 || len > Integer.MAX_VALUE) throw new IOException("BINBYTES8 invalid: " + len);
                    push(r.readBytes((int) len));
                    break;
                }
                case UNICODE: {
                    // Python 协议 0/1 的 UNICODE opcode：
                    //   V<raw-unicode-escaped 的字符串>\n
                    // 需要整行读取后剥掉尾随的 \n。
                    // ★ 之前是 `r.readBytes(r.read() == '\n' ? 0 : -1)`，
                    //   首字符不是 \n 时 → -1 → NegativeArraySizeException。
                    java.io.ByteArrayOutputStream uBuf = new java.io.ByteArrayOutputStream();
                    int uc;
                    while ((uc = r.read()) >= 0) {
                        if (uc == '\n') break;
                        uBuf.write(uc);
                    }
                    if (uc < 0) throw new IOException("UNICODE: 未找到结尾换行符");
                    push(processUnicodeEscapeBytes(uBuf.toByteArray()));
                    break;
                }
                case SHORT_BINUNICODE: {
                    int len = r.read1();
                    push(new String(r.readBytes(len), StandardCharsets.UTF_8));
                    break;
                }
                case BINUNICODE: {
                    int len = ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt();
                    if (len < 0) throw new IOException("BINUNICODE negative: " + len);
                    push(new String(r.readBytes(len), StandardCharsets.UTF_8));
                    break;
                }
                case BINUNICODE8: {
                    long len = readLong64(r);
                    if (len < 0 || len > Integer.MAX_VALUE) throw new IOException("BINUNICODE8 invalid: " + len);
                    push(new String(r.readBytes((int) len), StandardCharsets.UTF_8));
                    break;
                }

                // ---- Collections ----
                case EMPTY_TUPLE: push(new Tuple()); break;
                case EMPTY_LIST: push(new ArrayList<>()); break;
                case EMPTY_DICT: push(new LinkedHashMap<>()); break;
                case EMPTY_SET: push(new LinkedHashSet<>()); break;

                case TUPLE1: { Object a = pop(); push(new Tuple(a)); break; }
                case TUPLE2: { Object b = pop(); Object a = pop(); push(new Tuple(a, b)); break; }
                case TUPLE3: { Object c = pop(); Object b = pop(); Object a = pop(); push(new Tuple(a, b, c)); break; }
                case TUPLE: {
                    int mi = findMark();
                    if (mi < 0) throw new IOException("TUPLE: no MARK");
                    int n = stack.size() - mi - 1;
                    Object[] arr = new Object[n];
                    for (int i = n - 1; i >= 0; i--) arr[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);
                    push(new Tuple(arr));
                    break;
                }
                case LIST: {
                    int mi = findMark();
                    if (mi < 0) throw new IOException("LIST: no MARK");
                    int n = stack.size() - mi - 1;
                    Object[] arr = new Object[n];
                    for (int i = n - 1; i >= 0; i--) arr[i] = stack.remove(stack.size() - 1);
                    // ★ 删除 MARK 本身（位置 mi），而不是栈顶 ★
                    // 嵌套 MARK 时栈顶可能不是本 opcode 对应的 MARK。
                    stack.remove(mi);
                    push(new ArrayList<>(Arrays.asList(arr)));
                    break;
                }
                case DICT: {
                    int mi = findMark();
                    if (mi < 0) throw new IOException("DICT: no MARK");
                    int n = stack.size() - mi - 1;
                    Object[] arr = new Object[n];
                    for (int i = n - 1; i >= 0; i--) arr[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);
                    if ((arr.length & 1) != 0) throw new IOException("DICT odd count");
                    Map<Object, Object> m = new LinkedHashMap<>();
                    for (int i = 0; i < arr.length; i += 2) m.put(arr[i], arr[i + 1]);
                    push(m);
                    break;
                }
                case FROZENSET: {
                    int mi = findMark();
                    if (mi < 0) throw new IOException("FROZENSET: no MARK");
                    int n = stack.size() - mi - 1;
                    Object[] arr = new Object[n];
                    for (int i = n - 1; i >= 0; i--) arr[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);
                    push(Collections.unmodifiableSet(new LinkedHashSet<>(Arrays.asList(arr))));
                    break;
                }

                case APPEND: {
                    Object v = pop();
                    Object lst = pop();
                    if (!(lst instanceof List)) throw new IOException("APPEND on non-list");
                    ((List<Object>) lst).add(v);
                    push(lst);
                    break;
                }
                case APPENDS: {
                    // ★ CPython 语义（pickle.py load_appends）★
                    //   items = self.pop_mark()      # 弹出 MARK 及其之上的元素
                    //   list_obj = self.stack[-1]    # 容器在 MARK <b>之前</b>的栈顶
                    // 栈布局: [list, MARK, item1, item2, ...]
                    // → 容器<b>不</b>被弹出，元素全部追加到容器。
                    int mi = findMark();
                    if (mi < 0) throw new IOException("APPENDS: no MARK");
                    if (mi < 1) throw new IOException("APPENDS: 栈顶缺少容器");
                    int n = stack.size() - mi - 1;          // MARK 之后的元素数
                    Object[] items = new Object[n];
                    for (int i = n - 1; i >= 0; i--) items[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);                        // 弹出 MARK
                    Object lst = stack.get(mi - 1);          // 容器留在栈上
                    if (!(lst instanceof List)) throw new IOException("APPENDS on non-list: " + lst.getClass().getName());
                    for (Object item : items) ((List<Object>) lst).add(item);
                    break;
                }
                case SETITEM: {
                    Object v = pop();
                    Object k = pop();
                    Object d = pop();
                    if (!(d instanceof Map)) throw new IOException("SETITEM on non-dict");
                    ((Map<Object, Object>) d).put(k, v);
                    push(d);
                    break;
                }
                case SETITEMS: {
                    // ★ CPython 语义（pickle.py load_setitems）★
                    //   items = self.pop_mark()
                    //   dict = self.stack[-1]      # 容器在 MARK 之前的栈顶
                    // 栈布局: [dict, MARK, k1, v1, k2, v2, ...]
                    int mi = findMark();
                    if (mi < 0) throw new IOException("SETITEMS: no MARK");
                    if (mi < 1) throw new IOException("SETITEMS: 栈顶缺少容器");
                    int n = stack.size() - mi - 1;          // MARK 之后的键值对数
                    Object[] items = new Object[n];
                    for (int i = n - 1; i >= 0; i--) items[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);                        // 弹出 MARK
                    Object d = stack.get(mi - 1);            // 容器留在栈上
                    if (d instanceof Map) {
                        @SuppressWarnings("unchecked")
                        Map<Object, Object> m = (Map<Object, Object>) d;
                        if ((items.length & 1) != 0) throw new IOException("SETITEMS odd count");
                        for (int i = 0; i < items.length; i += 2) m.put(items[i], items[i + 1]);
                    } else if (d instanceof PythonObject) {
                        // PythonObject: store items as a list for later __setstate__
                        if ((items.length & 1) != 0) throw new IOException("SETITEMS odd count");
                        Map<Object, Object> dict = new LinkedHashMap<>();
                        for (int i = 0; i < items.length; i += 2) dict.put(items[i], items[i + 1]);
                        ((PythonObject) d).setState(dict);
                    }
                    break;
                }
                case ADDITEMS: {
                    // ★ CPython 语义（pickle.py load_additems）★
                    //   items = self.pop_mark()
                    //   set_obj = self.stack[-1]   # 容器在 MARK 之前的栈顶
                    // 栈布局: [set, MARK, item1, item2, ...]
                    int mi = findMark();
                    if (mi < 0) throw new IOException("ADDITEMS: no MARK");
                    if (mi < 1) throw new IOException("ADDITEMS: 栈顶缺少容器");
                    int n = stack.size() - mi - 1;          // MARK 之后的元素数
                    Object[] items = new Object[n];
                    for (int i = n - 1; i >= 0; i--) items[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);                        // 弹出 MARK
                    Object s = stack.get(mi - 1);            // 容器留在栈上
                    if (!(s instanceof Set)) throw new IOException("ADDITEMS on non-set");
                    for (Object item : items) ((Set<Object>) s).add(item);
                    break;
                }

                case MARK: if (depth() >= maxDepth) throw new IOException("pickle nesting too deep"); stack.add(MARK_SENTINEL); break;

                // ---- Memo ----
                case MEMOIZE: {
                    Object top = peekt();
                    if (top != null) memoize(memoCursor++, top);
                    break;
                }
                case PUT: {
                    int idx = Integer.parseInt(r.readDecimalLine());
                    Object top = peekt();
                    if (top != null) memoize(idx, top);
                    memoCursor = Math.max(memoCursor, idx + 1);
                    break;
                }
                case BINPUT: {
                    int idx = r.read1();
                    Object top = peekt();
                    if (top != null) memoize(idx, top);
                    memoCursor = Math.max(memoCursor, idx + 1);
                    break;
                }
                case LONG_BINPUT: {
                    int idx = ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt();
                    Object top = peekt();
                    if (top != null) memoize(idx, top);
                    memoCursor = Math.max(memoCursor, idx + 1);
                    break;
                }
                case GET: push(memoRef(Integer.parseInt(r.readDecimalLine()))); break;
                case BINGET: push(memoRef(r.read1())); break;
                case LONG_BINGET: push(memoRef(ByteBuffer.wrap(r.readBytes(4)).order(ByteOrder.LITTLE_ENDIAN).getInt())); break;

                // ---- Object construction ----
                case GLOBAL: {
                    String module = r.readDecimalLine();
                    String name = r.readDecimalLine();
                    push(new QualifiedClass(module, name));
                    break;
                }
                case STACK_GLOBAL: {
                    Object nameO = pop(); Object moduleO = pop();
                    if (!(nameO instanceof String) || !(moduleO instanceof String)) throw new IOException("STACK_GLOBAL requires strings");
                    String name = (String) nameO;
                    String module = (String) moduleO;
                    push(new QualifiedClass(module, name));
                    break;
                }
                case INST: {
                    String module = r.readDecimalLine();
                    String name = r.readDecimalLine();
                    int mi = findMark();
                    if (mi < 0) throw new IOException("INST: no MARK");
                    int n = stack.size() - mi - 1;
                    Object[] arr = new Object[n];
                    for (int i = n - 1; i >= 0; i--) arr[i] = stack.remove(stack.size() - 1);
                    stack.remove(mi);
                    push(applyRegistered(new QualifiedClass(module, name), new Tuple(arr)));
                    break;
                }
                case REDUCE: {
                    Object args = pop();
                    Object callable = pop();
                    push(applyRegistered(callable, args));
                    break;
                }
                case PERSID:
                case BINPERSID: {
                    handlePersistentId();
                    break;
                }
                case NEWOBJ: {
                    Object args = pop();
                    Object cls = pop();
                    push(applyRegistered(cls, args));
                    break;
                }
                case OBJ: {
                    int mi = findMark();
                    if (mi < 0 || mi + 1 >= stack.size()) throw new IOException("OBJ: malformed");
                    Object cls = stack.get(mi + 1);
                    int n = stack.size() - mi - 2;
                    Object[] arr = new Object[n];
                    for (int i = n - 1; i >= 0; i--) arr[i] = stack.remove(stack.size() - 1);
                    // remove cls (now on top) and MARK
                    stack.remove(stack.size() - 1);
                    stack.remove(mi);
                    push(applyRegistered(cls, new Tuple(arr)));
                    break;
                }
                case BUILD: {
                    Object state = pop();
                    Object target = peekt();
                    if (target == null) {
                        push(state);
                    } else if (target instanceof PythonObject) {
                        ((PythonObject) target).setState(state);
                    } else if (target instanceof Map) {
                        @SuppressWarnings("unchecked")
                        Map<Object, Object> m = (Map<Object, Object>) target;
                        if (state instanceof Map) {
                            @SuppressWarnings("unchecked")
                            Map<Object, Object> s = (Map<Object, Object>) state;
                            m.putAll(s);
                        }
                    }
                    break;
                }

                case POP: pop(); break;
                case POP_MARK: {
                    int mi = findMark(); if (mi < 0) throw new IOException("POP_MARK: no MARK");
                    while (stack.size() > mi) stack.remove(stack.size()-1);
                    break;
                }
                case DUP: { Object t = peekt(); if (t == null && stack.isEmpty()) throw new IOException("DUP empty"); push(t); break; }
                case NEWOBJ_EX: {
                    Object kwargs = pop(); Object args = pop(); Object cls = pop();
                    Object built = null;
                    if (cls instanceof QualifiedClass) {
                        QualifiedClass qc=(QualifiedClass)cls;
                        Object[] arr = args instanceof Tuple ? ((Tuple)args).toArray() : new Object[]{args};
                        // registry constructors take positional args only; kwargs kept in descriptor placeholder if unregistered
                        built = PickleRegistry.construct(qc.module, qc.name, arr);
                        if (built == null && kwargs instanceof Map && !((Map<?,?>)kwargs).isEmpty()) built = new PythonObject(cls, args);
                    }
                    push(built != null ? built : new PythonObject(cls, args));
                    break;
                }
                case BYTEARRAY8: {
                    long len = readLong64(r); checkLen(len, "BYTEARRAY8");
                    push(r.readBytes((int) len));
                    break;
                }
                case NEXT_BUFFER: {
                    if (buffers == null || bufferIndex >= buffers.size()) throw new IOException("NEXT_BUFFER without out-of-band data");
                    push(buffers.get(bufferIndex++));
                    break;
                }
                case READONLY_BUFFER: break; // marker: buffer below already read-only view in CPython; no-op
                case EXT1: case EXT2: case EXT4: throw new IOException("EXT opcodes unsupported (extension registry)");
                case STOP: return;

                default: throw new IOException("Unsupported opcode: 0x" + String.format("%02x", op));
            }
        }

        private void push(Object o) throws IOException {
            if (stack.size() >= maxStack) throw new java.io.IOException("pickle stack limit exceeded: " + maxStack);
            if (++objectsSeen > 200_000_000L) throw new java.io.IOException("pickle object limit exceeded");
            stack.add(o);
        }
        private void checkLen(long n, String what) throws IOException {
            if (n < 0) throw new IOException(what + " negative length: " + n);
            if (n > maxStringBytes) throw new IOException(what + " length exceeds limit: " + n);
        }
        private int depth() { int d=0; for (Object o: stack) if (o==MARK_SENTINEL) d++; return d; }
        private Object pop() throws IOException {
            if (stack.isEmpty()) throw new IOException("Stack underflow");
            return stack.remove(stack.size() - 1);
        }
        private Object peekt() { return stack.isEmpty() ? null : stack.get(stack.size() - 1); }
        private int stackSize() { return stack.size(); }

        private void memoize(int idx, Object value) throws IOException {
            if (idx < 0 || idx > maxMemo) throw new IOException("memo index out of range: " + idx);
            while (memo.size() <= idx) memo.add(null);
            memo.set(idx, value);
        }
        private Object memoRef(int idx) throws IOException {
            if (idx < 0 || idx >= memo.size() || memo.get(idx) == null)
                throw new IOException("memo reference missing: " + idx);
            return memo.get(idx);
        }

        private static Object decodeLong(byte[] b) {
            if (b.length <= 8) {
                long v = 0;
                for (int i = b.length - 1; i >= 0; i--) v = (v << 8) | (b[i] & 0xFFL);
                int shift = 64 - 8 * b.length;
                return (v << shift) >> shift; // sign-extend two's complement
            }
            return new java.math.BigInteger(reverseLe(b));
        }
        private static byte[] reverseLe(byte[] b) { byte[] r=new byte[b.length]; for(int i=0;i<b.length;i++) r[i]=b[b.length-1-i]; return r; }

        private static String processEscape(String s) {
            StringBuilder sb = new StringBuilder();
            int i = 0;
            while (i < s.length()) {
                char c = s.charAt(i++);
                if (c == '\\' && i < s.length()) {
                    char e = s.charAt(i++);
                    switch (e) {
                        case 'n': sb.append('\n'); break;
                        case 'r': sb.append('\r'); break;
                        case 't': sb.append('\t'); break;
                        case '\\': sb.append('\\'); break;
                        case 'x': if (i + 1 < s.length()) { try { sb.append((char) Integer.parseInt(s.substring(i, i + 2), 16)); i += 2; } catch (NumberFormatException ex) { sb.append('x'); } } else { sb.append('x'); } break;
                        default: sb.append(e); break;
                    }
                } else {
                    sb.append(c);
                }
            }
            return sb.toString();
        }

        /**
         * 处理 Python 协议 0/1 的 UNICODE opcode 转义。
         *
         * <p>Python 的 {@code UNICODE} opcode（{@code V}）使用
         * {@code unicode-escape} 编码。原始字节流在 Python 侧是按 Latin-1
         * 逐字节读入的，所以 Java 侧读到的每个 char 恰好对应一个原始字节。</p>
         *
         * <p>处理规则：</p>
         * <ol>
         *   <li>遇到 {@code \\} + 字母 → 解释为对应的转义（{@code \}{@code uXXXX}、
         *       {@code \}{@code UXXXXXXXX}、{@code \}{@code xXX}、{@code \}{@code n} 等）；</li>
         *   <li>其余字符 → 原样按<b>单字节</b>写入输出缓冲
         *       （这样多字节 UTF-8 序列能完整保留）。</li>
         *   <li>最终把输出缓冲按 UTF-8 解码，得到真正的 Unicode 字符串。</li>
         * </ol>
         */

        private static String processUnicodeEscapeBytes(byte[] rawBytes) throws IOException {
            // CPython protocol-0 UNICODE: the line is decoded with
            // unicode_escape semantics over Latin-1 bytes (e.g. a raw 0xE9
            // byte is codepoint U+00E9), NOT UTF-8. Build chars directly.
            StringBuilder sb = new StringBuilder(rawBytes.length);
            int i = 0;
            while (i < rawBytes.length) {
                int c = rawBytes[i] & 0xFF;
                if (c != '\\') { sb.append((char) c); i++; continue; }
                if (i + 1 >= rawBytes.length) { sb.append('\\'); i++; continue; }
                char e = (char) (rawBytes[i + 1] & 0xFF);
                int consumed = -1;
                try {
                    switch (e) {
                        case 'u': if (i + 6 <= rawBytes.length) { sb.append((char) Integer.parseInt(new String(rawBytes, i + 2, 4, StandardCharsets.US_ASCII), 16)); consumed = 6; } break;
                        case 'U': if (i + 10 <= rawBytes.length) { int cp = Integer.parseInt(new String(rawBytes, i + 2, 8, StandardCharsets.US_ASCII), 16); if (Character.isValidCodePoint(cp)) { sb.append(Character.toChars(cp)); consumed = 10; } } break;
                        case 'x': if (i + 4 <= rawBytes.length) { sb.append((char) Integer.parseInt(new String(rawBytes, i + 2, 2, StandardCharsets.US_ASCII), 16)); consumed = 4; } break;
                        case 'n': sb.append('\n'); consumed = 2; break;
                        case 'r': sb.append('\r'); consumed = 2; break;
                        case 't': sb.append('\t'); consumed = 2; break;
                        case 'b': sb.append('\b'); consumed = 2; break;
                        case 'f': sb.append('\f'); consumed = 2; break;
                        case 'v': sb.append('\u000B'); consumed = 2; break;
                        case 'a': sb.append('\u0007'); consumed = 2; break;
                        case '\\': sb.append('\\'); consumed = 2; break;
                        case '\'': sb.append('\''); consumed = 2; break;
                        case '"': sb.append('"'); consumed = 2; break;
                        case '\n': consumed = 2; break;
                        default:
                            if (e >= '0' && e <= '7' && i + 4 <= rawBytes.length) { sb.append((char) Integer.parseInt(new String(rawBytes, i + 1, 3, StandardCharsets.US_ASCII), 8)); consumed = 4; }
                            break;
                    }
                } catch (NumberFormatException ignored) { consumed = -1; }
                if (consumed > 0) {
                    i += consumed;
                } else {
                    sb.append('\\'); sb.append((char) (rawBytes[i + 1] & 0xFF)); i += 2;
                }
            }
            return sb.toString();
        }

        private static String processUnicodeEscape(String raw) {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            int i = 0;
            while (i < raw.length()) {
                char c = raw.charAt(i);
                if (c != '\\') {
                    // ★ 普通字符：按单字节写入，保留 UTF-8 多字节序列的完整性 ★
                    out.write(c & 0xFF);
                    i++;
                    continue;
                }
                if (i + 1 >= raw.length()) {
                    out.write(c & 0xFF);
                    i++;
                    continue;
                }
                char e = raw.charAt(i + 1);
                int consumed = -1;
                switch (e) {
                    case 'u': {
                        if (i + 6 <= raw.length()) {
                            try {
                                int cp = Integer.parseInt(raw.substring(i + 2, i + 6), 16);
                                out.writeBytes(String.valueOf((char) cp).getBytes(StandardCharsets.UTF_8));
                                consumed = 6;
                            } catch (NumberFormatException ignored) { }
                        }
                        break;
                    }
                    case 'U': {
                        if (i + 10 <= raw.length()) {
                            try {
                                int cp = Integer.parseInt(raw.substring(i + 2, i + 10), 16);
                                if (Character.isValidCodePoint(cp)) {
                                    out.writeBytes(String.valueOf(Character.toChars(cp)).getBytes(StandardCharsets.UTF_8));
                                    consumed = 10;
                                }
                            } catch (NumberFormatException ignored) { }
                        }
                        break;
                    }
                    case 'x': {
                        if (i + 4 <= raw.length()) {
                            try {
                                int cp = Integer.parseInt(raw.substring(i + 2, i + 4), 16);
                                out.writeBytes(String.valueOf((char) cp).getBytes(StandardCharsets.UTF_8));
                                consumed = 4;
                            } catch (NumberFormatException ignored) { }
                        }
                        break;
                    }
                    case 'n': out.write('\n'); consumed = 2; break;
                    case 'r': out.write('\r'); consumed = 2; break;
                    case 't': out.write('\t'); consumed = 2; break;
                    case 'b': out.write('\b'); consumed = 2; break;
                    case 'f': out.write('\f'); consumed = 2; break;
                    case 'v': out.write((char) 0x0B); consumed = 2; break;
                    case 'a': out.write((char) 0x07); consumed = 2; break;
                    case '\\': out.write('\\'); consumed = 2; break;
                    case '\'': out.write('\''); consumed = 2; break;
                    case '"': out.write('"'); consumed = 2; break;
                    case '\n': consumed = 2; break;   // 行续行
                    default: {
                        // 八进制转义 \ooo
                        if (e >= '0' && e <= '7' && i + 3 < raw.length()) {
                            try {
                                int cp = Integer.parseInt(raw.substring(i + 1, i + 4), 8);
                                out.writeBytes(String.valueOf((char) cp).getBytes(StandardCharsets.UTF_8));
                                consumed = 4;
                            } catch (NumberFormatException ignored) { }
                        }
                        break;
                    }
                }
                if (consumed > 0) {
                    i += consumed;
                } else {
                    // 无法识别的转义：原样输出反斜杠 + 字符
                    out.write(c & 0xFF);
                    out.write(e & 0xFF);
                    i += 2;
                }
            }
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    // ---- Public types ----

    public static final class QualifiedClass {
        public final String module, name;
        public QualifiedClass(String module, String name) {
            this.module = module == null ? "" : module;
            this.name = name == null ? "" : name;
        }
        public String qualifiedName() { return module.isEmpty() ? name : (module + "." + name); }
        @Override public String toString() { return "<class '" + qualifiedName() + "'>"; }
        @Override public boolean equals(Object o) {
            if (!(o instanceof QualifiedClass)) return false;
            QualifiedClass q = (QualifiedClass) o;
            return module.equals(q.module) && name.equals(q.name);
        }
        @Override public int hashCode() { return module.hashCode() * 31 + name.hashCode(); }
    }

    public static final class PythonObject {
        private final Object callable;
        private final Object args;
        private Object state;
        PythonObject(Object callable, Object args) { this.callable = callable; this.args = args; }
        public Object callable() { return callable; }
        public Object args() { return args; }
        public Object state() { return state; }
        void setState(Object state) { this.state = state; }
        public Map<String, Object> dict() {
            Object s = state;
            if (s == null) return null;
            if (s instanceof Map) return toStringKeyed((Map<Object, Object>) s);
            if (s instanceof Tuple) { Tuple t = (Tuple) s; if (t.size() >= 1 && t.get(0) instanceof Map) return toStringKeyed((Map<Object, Object>) t.get(0)); }
            if (s instanceof List) { List<?> list = (List<?>) s; if (!list.isEmpty() && list.get(0) instanceof Map) return toStringKeyed((Map<Object, Object>) list.get(0)); }
            return null;
        }
        public String className() {
            if (callable instanceof QualifiedClass) return ((QualifiedClass) callable).qualifiedName();
            return String.valueOf(callable);
        }
        @Override public String toString() { return className() + "{state=" + state + "}"; }
        private static Map<String, Object> toStringKeyed(Map<Object, Object> m) {
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<Object, Object> e : m.entrySet()) out.put(String.valueOf(e.getKey()), e.getValue());
            return out;
        }
    }

    /**
     * 持久化 ID（persistent id）。
     *
     * <p>对应 Python pickle 的 {@code PERSID} / {@code BINPERSID} opcode。
     * PyTorch 用它引用外部存储，pid 元组的形状是：
     * <pre>
     *   ('storage', torch.FloatStorage, '0', 'cpu', 32)
     * </pre>
     * 即 (标签, dtype 类, 存储文件名, 设备, 元素个数)。
     */

    /**
     * Result of parsing a torch legacy storage stream
     * ({@code torch.storage._load_from_bytes} payload): MAGIC, PROTOCOL_VERSION,
     * sys_info, result graph, storage keys, then raw storage bytes concatenated.
     * Mirrors {@code torch.serialization._legacy_load} (non-tar path).
     */
    public static final class EmbeddedStorage {
        private final Map<String, byte[]> storages;
        private final Map<String, String> dtypeByKey;
        private final Object result;
        private final byte[] raw;

        EmbeddedStorage(Map<String, byte[]> storages, Map<String, String> dtypeByKey, Object result, byte[] raw) {
            this.storages = storages;
            this.dtypeByKey = dtypeByKey;
            this.result = result;
            this.raw = raw;
        }

        /** storage key -> raw bytes (little-endian unless sys_info said big). */
        public Map<String, byte[]> storages() { return storages; }

        /** dtype storage class per key, e.g. {@code torch.FloatStorage}. */
        public Map<String, String> dtypeByKey() { return dtypeByKey; }

        /** The unpickled result graph (usually a {@link PersistentId} for storages). */
        public Object result() { return result; }

        /** Original embedded bytes (for legacy facade preservation). */
        public byte[] rawBytes() { return raw; }

        /** dtype class of the single/first storage, or "" if none. */
        public String dtypeClass() {
            for (String v : dtypeByKey.values()) if (v != null && !v.isEmpty()) return v;
            return "";
        }

        /** Bytes of the single storage (or first by key order); empty if none. */
        public byte[] bytes() {
            if (storages.isEmpty()) return new byte[0];
            if (storages.size() == 1) return storages.values().iterator().next();
            return storages.get(storages.keySet().iterator().next());
        }
    }

    /** Parse a torch legacy storage stream; see {@link EmbeddedStorage}. */
    public static EmbeddedStorage loadLegacyStorage(byte[] data) throws IOException {
        if (data == null || data.length == 0) throw new IOException("empty legacy storage stream");
        PushbackInputStream pin = new PushbackInputStream(new ByteArrayInputStream(data), 16);
        Object magic = new Unpickler(pin).load();
        if (magic == null || !"119547037146038801333356".equals(magic.toString())) {
            throw new IOException("Not a legacy torch storage stream (bad magic): " + magic);
        }
        new Unpickler(pin).load(); // PROTOCOL_VERSION (1001)
        Object sysInfo = new Unpickler(pin).load();
        boolean little = true;
        if (sysInfo instanceof Map) {
            Object le = ((Map<?, ?>) sysInfo).get("little_endian");
            if (le instanceof Boolean) little = (Boolean) le;
        }
        Object result = new Unpickler(pin).load();
        Object keysObj = new Unpickler(pin).load();
        List<String> keys = new ArrayList<>();
        if (keysObj instanceof List) {
            for (Object k : (List<?>) keysObj) keys.add(String.valueOf(k));
        } else if (keysObj instanceof Tuple) {
            for (Object k : ((Tuple) keysObj)) keys.add(String.valueOf(k));
        } else if (keysObj != null) {
            keys.add(String.valueOf(keysObj));
        }
        Map<String, String> dtypeByKey = new LinkedHashMap<>();
        Map<String, Long> numelByKey = new LinkedHashMap<>();
        collectPersistentIds(result, dtypeByKey, numelByKey, Collections.newSetFromMap(new IdentityHashMap<>()));
        byte[] rest = new byte[pin.available()];
        int off0 = 0;
        while (off0 < rest.length) {
            int n = pin.read(rest, off0, rest.length - off0);
            if (n < 0) break;
            off0 += n;
        }
        if (off0 < rest.length) rest = Arrays.copyOf(rest, off0);
        Map<String, byte[]> storages = new LinkedHashMap<>();
        int off = 0;
        for (String key : keys) {
            String dtype = dtypeByKey.get(key);
            long numel = numelByKey.getOrDefault(key, 0L);
            int es = elemSizeForStorageClass(dtype);
            long nbytes = numel * (long) es;
            // Legacy format: each storage is preceded by an 8-byte element-count
            // prefix (torch UntypedStorage._set_from_file reads a long length
            // in stream endianness, then that many elements of data).
            if (off + 8 > rest.length) {
                throw new IOException("Truncated legacy storage length prefix '" + key
                        + "': need 8 bytes at " + off + " of " + rest.length);
            }
            long declared = 0;
            for (int i = 0; i < 8; i++) {
                int b = rest[off + (little ? i : 7 - i)] & 0xFF;
                declared = (declared << 8) | b;
            }
            off += 8;
            if (declared >= 0 && declared * (long) es != nbytes && declared != numel) {
                // Trust the on-disk element count if it disagrees with the pid numel
                // (e.g. UntypedStorage byte counts); fall back to declared bytes.
                if (declared > 0 && declared * (long) es <= Integer.MAX_VALUE) nbytes = declared * (long) es;
            }
            if (nbytes < 0 || off + nbytes > rest.length) {
                throw new IOException("Truncated legacy storage '" + key + "': need "
                        + nbytes + " bytes at " + off + " of " + rest.length);
            }
            byte[] slice = Arrays.copyOfRange(rest, off, off + (int) nbytes);
            off += (int) nbytes;
            if (!little && es > 1) swapEndianInPlace(slice, es);
            storages.put(key, slice);
        }
        return new EmbeddedStorage(storages, dtypeByKey, result, data);
    }

    private static void collectPersistentIds(Object o, Map<String, String> dtypeByKey,
                                             Map<String, Long> numelByKey, java.util.Set<Object> seen) {
        if (o == null || !seen.add(o)) return;
        if (o instanceof PersistentId) {
            PersistentId pid = (PersistentId) o;
            List<Object> parts = pid.parts();
            if (parts.size() >= 5 && "storage".equals(String.valueOf(parts.get(0)))) {
                dtypeByKey.put(pid.storageKey(), pid.dtypeClass());
                numelByKey.put(pid.storageKey(), pid.numel());
            }
            return;
        }
        if (o instanceof PythonObject) {
            PythonObject po = (PythonObject) o;
            collectPersistentIds(po.args(), dtypeByKey, numelByKey, seen);
            collectPersistentIds(po.state(), dtypeByKey, numelByKey, seen);
            return;
        }
        if (o instanceof Map) {
            for (Map.Entry<?, ?> e : ((Map<?, ?>) o).entrySet()) {
                collectPersistentIds(e.getKey(), dtypeByKey, numelByKey, seen);
                collectPersistentIds(e.getValue(), dtypeByKey, numelByKey, seen);
            }
            return;
        }
        if (o instanceof Tuple) {
            for (Object v : ((Tuple) o)) collectPersistentIds(v, dtypeByKey, numelByKey, seen);
            return;
        }
        if (o instanceof List) {
            for (Object v : (List<?>) o) collectPersistentIds(v, dtypeByKey, numelByKey, seen);
            return;
        }
        if (o instanceof Object[]) {
            for (Object v : (Object[]) o) collectPersistentIds(v, dtypeByKey, numelByKey, seen);
        }
    }

    static int elemSizeForStorageClass(String cls) {
        if (cls == null || cls.isEmpty()) return 1;
        String n = cls;
        int dot = n.lastIndexOf('.');
        if (dot >= 0) n = n.substring(dot + 1);
        if (n.endsWith("Storage")) n = n.substring(0, n.length() - "Storage".length());
        switch (n) {
            case "Float": case "Int": return 4;
            case "Double": case "Long": case "ComplexFloat": return 8;
            case "ComplexDouble": return 16;
            case "Half": case "BFloat16": case "Short": return 2;
            case "Char": case "Byte": case "Bool": return 1;
            default:
                switch (n.toLowerCase(java.util.Locale.ROOT)) {
                    case "float32": case "int32": return 4;
                    case "float64": case "int64": return 8;
                    case "float16": case "bfloat16": case "int16": return 2;
                    case "int8": case "uint8": case "bool": case "float8_e4m3fn": case "float8_e5m2": return 1;
                    default: return 4;
                }
        }
    }

    private static void swapEndianInPlace(byte[] a, int es) {
        for (int i = 0; i + es <= a.length; i += es) {
            for (int j = 0; j < es / 2; j++) {
                byte t = a[i + j];
                a[i + j] = a[i + es - 1 - j];
                a[i + es - 1 - j] = t;
            }
        }
    }

    public static final class PersistentId {
        private final Object pid;

        PersistentId(Object pid) { this.pid = pid; }

        /** 原始 pid 对象（通常是 Tuple / List）。 */
        public Object value() { return pid; }

        /** pid 元组里的各个元素（不是元组则返回空列表）。 */
        public List<Object> parts() {
            if (pid instanceof Tuple) return (Tuple) pid;
            if (pid instanceof List) return (List<Object>) pid;
            return Collections.emptyList();
        }

        /** 标签，通常是 "storage"。 */
        public String tag() {
            List<Object> p = parts();
            return p.isEmpty() ? "" : String.valueOf(p.get(0));
        }

        /** dtype 类名，例如 "torch.FloatStorage"。 */
        public String dtypeClass() {
            List<Object> p = parts();
            if (p.size() < 2) return "";
            Object o = p.get(1);
            if (o instanceof QualifiedClass) return ((QualifiedClass) o).qualifiedName();
            return String.valueOf(o);
        }

        /** 存储文件名（zip 里的 "data/0" 之类）。 */
        public String storageKey() {
            List<Object> p = parts();
            return p.size() < 3 ? "" : String.valueOf(p.get(2));
        }

        /** 设备，例如 "cpu" / "cuda:0"。 */
        public String device() {
            List<Object> p = parts();
            return p.size() < 4 ? "cpu" : String.valueOf(p.get(3));
        }

        /** 元素个数。 */
        public long numel() {
            List<Object> p = parts();
            if (p.size() < 5) return 0;
            Object o = p.get(4);
            if (o instanceof Number) return ((Number) o).longValue();
            try { return Long.parseLong(String.valueOf(o)); }
            catch (NumberFormatException ex) { return 0; }
        }

        @Override public String toString() { return "PersistentId" + parts(); }
    }

    public static class Tuple extends AbstractList<Object> {
        private final Object[] elements;
        public Tuple(Object... elements) { this.elements = elements == null ? new Object[0] : elements; }
        public static Tuple of(Object... elements) { return new Tuple(elements); }
        @Override public Object get(int index) { return elements[index]; }
        @Override public int size() { return elements.length; }
        public Object[] toArray() { return elements.clone(); }
        @Override public int hashCode() { return Arrays.hashCode(elements); }
        @Override public boolean equals(Object o) { return o instanceof Tuple && Arrays.equals(elements, ((Tuple) o).elements); }
        @Override public String toString() {
            StringBuilder sb = new StringBuilder("(");
            for (int i = 0; i < elements.length; i++) { if (i > 0) sb.append(", "); sb.append(elements[i]); }
            if (elements.length == 1) sb.append(",");
            sb.append(")");
            return sb.toString();
        }
    }

    // ---- Pickler (protocol 4) ----
    static class Pickler {
        private final OutputStream out;
        int protocol = 4;

        Pickler(OutputStream out) { this.out = out; }

        void dump(Object obj) throws IOException {
            out.write(PROTO);
            out.write(protocol);
            dumpValue(obj);
            out.write(STOP);
            out.flush();
        }

        private void dumpValue(Object obj) throws IOException {
            if (obj == null) out.write(NONE);
            else if (obj instanceof Boolean) out.write(((Boolean) obj) ? NEWTRUE : NEWFALSE);
            else if (obj instanceof Integer) {
                int v = (Integer) obj;
                if (v >= 0 && v <= 0xff) { out.write(BININT1); out.write(v); }
                else { out.write(BININT); out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array()); }
            } else if (obj instanceof Long) {
                byte[] data = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong((Long) obj).array();
                out.write(LONG1); out.write(data.length); out.write(data);
            } else if (obj instanceof Float || obj instanceof Double) {
                double v = obj instanceof Float ? (Float) obj : (Double) obj;
                out.write(BINFLOAT); out.write(ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).putDouble(v).array());
            } else if (obj instanceof Short) {
                out.write(BININT2); out.write(ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort((Short) obj).array());
            } else if (obj instanceof String) dumpString((String) obj);
            else if (obj instanceof byte[]) dumpBytes((byte[]) obj);
            else if (obj instanceof char[]) dumpString(new String((char[]) obj));
            else if (obj instanceof int[]) dumpIntArray((int[]) obj);
            else if (obj instanceof long[]) dumpLongArray((long[]) obj);
            else if (obj instanceof float[]) dumpFloatArray((float[]) obj);
            else if (obj instanceof double[]) dumpDoubleArray((double[]) obj);
            else if (obj instanceof boolean[]) dumpBooleanArray((boolean[]) obj);
            else if (obj instanceof List) dumpList((List<?>) obj);
            else if (obj instanceof Map) dumpMap((Map<?, ?>) obj);
            else if (obj instanceof Tuple) dumpTuple((Tuple) obj);
            else if (obj instanceof Set) dumpSet((Set<?>) obj);
            else if (obj instanceof QualifiedClass) {
                // GLOBAL: module\nname\n
                out.write(GLOBAL);
                out.write(((QualifiedClass) obj).module.getBytes(StandardCharsets.UTF_8));
                out.write('\n');
                out.write(((QualifiedClass) obj).name.getBytes(StandardCharsets.UTF_8));
                out.write('\n');
            }
            else throw new IOException("Unsupported type: " + obj.getClass().getName());
        }

        /**
         * 写字符串。
         *
         * <p><b>长度溢出防护</b>：{@code SHORT_BINUNICODE} 的长度只有 1 字节，
         * 超过 255 会截断成错误长度 → 后续解析全部错乱。
         * 因此按长度自动选择正确的 opcode：</p>
         * <ul>
         *   <li>&lt; 256 → {@code SHORT_BINUNICODE}（1 字节长度）</li>
         *   <li>&lt; 2^32 → {@code BINUNICODE}（4 字节长度）</li>
         *   <li>≥ 2^32 → {@code BINUNICODE8}（8 字节长度）</li>
         * </ul>
         */
        private void dumpString(String s) throws IOException {
            byte[] data = s.getBytes(StandardCharsets.UTF_8);
            int len = data.length;
            if (len < 256) {
                out.write(SHORT_BINUNICODE);
                out.write(len);
            } else if (len < 0xFFFFFFFFL) {
                out.write(BINUNICODE);
                out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(len).array());
            } else {
                out.write(BINUNICODE8);
                out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(len).array());
            }
            out.write(data);
        }

        /**
         * 写字节串。
         *
         * <p><b>长度溢出防护</b>：{@code SHORT_BINBYTES} 长度只有 1 字节，
         * {@code BINBYTES} 长度 4 字节，超过 4GB 必须用 {@code BINBYTES8}。</p>
         */
        private void dumpBytes(byte[] data) throws IOException {
            int len = data.length;
            if (len < 256) {
                out.write(SHORT_BINBYTES);
                out.write(len);
            } else if (len < 0xFFFFFFFFL) {
                out.write(BINBYTES);
                out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(len).array());
            } else {
                out.write(BINBYTES8);
                out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(len).array());
            }
            out.write(data);
        }

        /** 基本类型数组统一编码成 Python 的 {@code list}（Python 侧语义一致）。 */
        private void dumpIntArray(int[] a) throws IOException {
            out.write(EMPTY_LIST); out.write(MARK);
            for (int v : a) { out.write(BININT); out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array()); }
            out.write(APPENDS);
        }

        private void dumpLongArray(long[] a) throws IOException {
            out.write(EMPTY_LIST); out.write(MARK);
            for (long v : a) {
                byte[] data = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array();
                out.write(LONG1); out.write(data.length); out.write(data);
            }
            out.write(APPENDS);
        }

        private void dumpFloatArray(float[] a) throws IOException {
            out.write(EMPTY_LIST); out.write(MARK);
            for (float v : a) {
                out.write(BINFLOAT);
                out.write(ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).putDouble(v).array());
            }
            out.write(APPENDS);
        }

        private void dumpDoubleArray(double[] a) throws IOException {
            out.write(EMPTY_LIST); out.write(MARK);
            for (double v : a) {
                out.write(BINFLOAT);
                out.write(ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).putDouble(v).array());
            }
            out.write(APPENDS);
        }

        private void dumpBooleanArray(boolean[] a) throws IOException {
            out.write(EMPTY_LIST); out.write(MARK);
            for (boolean v : a) out.write(v ? NEWTRUE : NEWFALSE);
            out.write(APPENDS);
        }

        private void dumpSet(Set<?> set) throws IOException {
            if (set.isEmpty()) {
                out.write(EMPTY_SET);
                return;
            }
            // ★ CPython 布局：set 在 MARK <b>之前</b> ★
            out.write(EMPTY_SET); out.write(MARK);
            for (Object item : set) dumpValue(item);
            out.write(ADDITEMS);
        }

        private void dumpList(List<?> list) throws IOException {
            // ★ CPython 布局：list 在 MARK <b>之前</b> ★
            //   EMPTY_LIST        → 栈: [list]
            //   MARK              → 栈: [list, MARK]
            //   item1..itemN      → 栈: [list, MARK, item1..itemN]
            //   APPENDS           → 元素追加到 list，list 留在栈上
            out.write(EMPTY_LIST); out.write(MARK);
            for (Object item : list) dumpValue(item);
            out.write(APPENDS);
        }

        private void dumpMap(Map<?, ?> map) throws IOException {
            // ★ CPython 布局：dict 在 MARK <b>之前</b> ★
            out.write(EMPTY_DICT); out.write(MARK);
            for (Map.Entry<?, ?> entry : map.entrySet()) { dumpValue(entry.getKey()); dumpValue(entry.getValue()); }
            out.write(SETITEMS);
        }

        private void dumpTuple(Tuple tuple) throws IOException {
            if (tuple.size() == 0) out.write(EMPTY_TUPLE);
            else if (tuple.size() <= 3) { out.write(TUPLE1 + tuple.size() - 1); for (Object item : tuple) dumpValue(item); }
            else { out.write(MARK); for (Object item : tuple) dumpValue(item); out.write(TUPLE); }
        }
    }

    public static boolean isPickleFile(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            int b1 = in.read(); int b2 = in.read();
            return b1 == 0x80 && b2 >= 0 && b2 <= 5;
        }
    }

    public static int getProtocol(File file) throws IOException {
        try (InputStream in = new FileInputStream(file)) {
            int b1 = in.read(); int b2 = in.read();
            if (b1 == 0x80 && b2 >= 0 && b2 <= 5) return b2;
            throw new IOException("Not a pickle file");
        }
    }
}
