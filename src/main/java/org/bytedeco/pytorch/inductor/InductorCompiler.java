package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.distributed.*;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.CRC32;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * Java Inductor 的编译器：IR → C++ → {@code model.so} → {@code .pt2} 包。
 *
 * <p>整条流水线（零 Python）：
 * <pre>
 *   TorchScript Graph
 *     → InductorGraphCapture  (图 → IR)
 *     → InductorCodegen        (IR → wrapper.cpp)
 *     → constants.bin + constants.S
 *     → clang++ -std=c++20 -O3 -shared   (model.so)
 *     → .pt2 包（PT2Archive 格式，标准 ZIP）
 * </pre>
 *
 * <p><b>为什么必须自己编译</b>：Python 侧 inductor 的 codegen 引擎
 * （{@code GraphLowering} / {@code Scheduler} / {@code CppTemplateKernel}，
 * 合计约 40k 行）是纯 Python，没有 C++ 对应实现。要在 Java 里复刻，
 * 就必须自己生成 C++ 并调用编译器 —— 这正是本类做的事。
 *
 * <p><b>产物与 Python 官方 AOTI 完全兼容</b>：{@code .pt2} 包能被
 * Python 侧的 {@code torch.export.pt2_archive.load_pt2} 加载，
 * 也能被 Java 侧的 {@code AOTIModelPackageLoader} 加载。
 */
public final class InductorCompiler {

    private InductorCompiler() { }

    // ------------------------------------------------------------------
    // 选项
    // ------------------------------------------------------------------

    /** 编译选项。 */
    public static final class Options {
        /** 输出目录。 */
        public String outputDir = "target/inductor-out";
        /** 模型名（.pt2 内 data/aotinductor/ 下的目录名）。 */
        public String modelName = "model";
        /** 目标设备：cpu / mps / cuda。 */
        public String device = "cpu";
        /** libtorch include 目录。空 = 自动探测。 */
        public String torchIncludeDir = "";
        /** libtorch lib 目录。空 = 自动探测。 */
        public String torchLibDir = "";
        /** 编译器。空 = 自动探测（clang++ / c++）。 */
        public String compiler = "";
        /** 是否输出详细日志。 */
        public boolean verbose = false;
        /** 优化级别。默认 O3（大模型的 kernel 值得）。 */
        public String optLevel = "O3";
        /** 是否生成 .pt2 包。 */
        public boolean makePt2 = true;

        public Options outputDir(String d) { this.outputDir = d; return this; }
        public Options modelName(String n) { this.modelName = n; return this; }
        public Options device(String d) { this.device = d; return this; }
        public Options torchIncludeDir(String d) { this.torchIncludeDir = d; return this; }
        public Options torchLibDir(String d) { this.torchLibDir = d; return this; }
        public Options compiler(String c) { this.compiler = c; return this; }
        public Options verbose(boolean b) { this.verbose = b; return this; }
        public Options makePt2(boolean b) { this.makePt2 = b; return this; }
    }

    /** 编译结果。 */
    public static final class Result {
        /** 生成的 wrapper.cpp。 */
        public final String wrapperCppPath;
        /** 生成的 model.so。 */
        public final String soPath;
        /** 生成的 .pt2 包（makePt2=true 时非 null）。 */
        public final String pt2Path;
        /** 使用的原生算子（去重）。 */
        public final List<String> nativeOps;
        /** 走 dispatcher 兜底的算子（去重）。 */
        public final List<String> fallbackOps;
        /** 未能生成的算子。 */
        public final List<String> skipped;
        /** 常量数量。 */
        public final int numConstants;
        /** 常量 blob 字节数。 */
        public final long constantBytes;
        /** 节点数。 */
        public final int numNodes;

        Result(String wrapperCppPath, String soPath, String pt2Path,
               List<String> nativeOps, List<String> fallbackOps,
               List<String> skipped, int numConstants, long constantBytes,
               int numNodes) {
            this.wrapperCppPath = wrapperCppPath;
            this.soPath = soPath;
            this.pt2Path = pt2Path;
            this.nativeOps = nativeOps;
            this.fallbackOps = fallbackOps;
            this.skipped = skipped;
            this.numConstants = numConstants;
            this.constantBytes = constantBytes;
            this.numNodes = numNodes;
        }

        @Override
        public String toString() {
            return "Inductor.Result{so=" + soPath + ", pt2=" + pt2Path
                    + ", nodes=" + numNodes + ", consts=" + numConstants
                    + ", native=" + nativeOps.size()
                    + ", dispatch=" + fallbackOps.size()
                    + ", skipped=" + skipped.size() + "}";
        }
    }

    // ------------------------------------------------------------------
    // 主流程
    // ------------------------------------------------------------------

    /**
     * 编译 IR 成可加载的 .so / .pt2。
     *
     * @param graph IR
     * @param constantBytes 常量字节（key = 常量名）；可为 null（走磁盘模式）
     * @param options 编译选项
     */
    public static Result compile(InductorIr.Graph graph,
                                 java.util.Map<String, byte[]> constantBytes,
                                 Options options) throws IOException {
        return compile(graph, constantBytes, null, options);
    }

    /**
     * 编译 IR 成可加载的 .so / .pt2（**磁盘后备**常量）。
     *
     * <p>这是大模型的标准路径：常量数据已经在
     * {@link InductorConstStore} 里（磁盘上），编译阶段只需要知道
     * 每个常量的偏移与长度，不需要把数据读进堆。
     *
     * @param graph  IR
     * @param store  常量存储（可为 null）
     * @param options 编译选项
     */
    public static Result compile(InductorIr.Graph graph,
                                 InductorConstStore store,
                                 Options options) throws IOException {
        return compile(graph, null, store, options);
    }

    /** 编译的统一实现。 */
    public static Result compile(InductorIr.Graph graph,
                                 java.util.Map<String, byte[]> constantBytes,
                                 InductorConstStore store,
                                 Options options) throws IOException {
        Options o = options != null ? options : new Options();
        File outDir = new File(o.outputDir);
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new IOException("无法创建输出目录: " + outDir.getAbsolutePath());
        }

        // ---- 1. 生成 C++ ----
        //
        // ★ 常量为什么走外部文件 ★
        // 0.6B 模型的权重约 1.5GB。如果用 .incbin 把它们嵌进 .so，
        // 链接期 ld64 要把整个 section 映射进内存，峰值 3GB+，
        // 再叠加 JVM 堆 + 模型权重，内核直接 SIGKILL（实测进程被静默杀掉）。
        //
        // 所以改成：常量写成独立的 <model>.constants.bin，
        // .so 里只记文件名，运行期用 mmap 载入。
        // 这与 ONNX 的 external data、以及官方 AOTI 的
        // package_constants_on_disk_format="binary_blob" 语义一致。
        String binName = o.modelName + ".constants.bin";
        InductorCodegen cg = new InductorCodegen(o.device, graph, binName);
        String cpp = cg.generate();
        if (o.verbose) {
            System.out.println("[Inductor] codegen 常量数 = "
                    + graph.constants.size() + ", blob 常量数 = "
                    + (store != null ? store.count() : graph.constants.size()));
        }

        String cppPath = new File(outDir, o.modelName + ".wrapper.cpp").getAbsolutePath();
        Files.write(Paths.get(cppPath), cpp.getBytes(StandardCharsets.UTF_8));
        if (o.verbose) {
            System.out.println("[Inductor] 生成 " + cppPath + " ("
                    + cpp.length() + " 字节)");
        }

        // ---- 2. 常量 blob（外部文件，不嵌进 .so）----
        //
        // ★ 磁盘模式下 blob 已经在 store 里了，直接搬过来即可，
        // 不需要重新序列化，也不需要把权重读进堆。★
        String binPath = new File(outDir, binName).getAbsolutePath();
        long blobBytes;
        if (store != null) {
            blobBytes = copyStoreTo(store, new File(binPath));
        } else {
            blobBytes = writeConstantsBlob(binPath, graph, constantBytes);
        }

        // ---- 3. 空常量符号的汇编文件 ----
        //
        // 基类的 load_constants() 会引用 _binary_constants_bin_start/_end，
        // 即使 include_weights=false 也需要这两个符号存在（否则链接失败）。
        // 所以这里给一个**空的** section。
        String asmPath = new File(outDir, o.modelName + ".constants.S").getAbsolutePath();
        Files.write(Paths.get(asmPath),
                emptyConstantsAsm().getBytes(StandardCharsets.UTF_8));

        // ---- 4. 编译 ----
        String incDir = o.torchIncludeDir.isEmpty()
                ? detectIncludeDir() : o.torchIncludeDir;
        String libDir = o.torchLibDir.isEmpty()
                ? detectLibDir() : o.torchLibDir;
        if (incDir.isEmpty() || libDir.isEmpty()) {
            throw new IOException("找不到 libtorch（include=" + incDir
                    + ", lib=" + libDir + "）。请设置 TORCH_HOME / "
                    + "TORCH_INCLUDE_DIR / TORCH_LIB_DIR。");
        }

        String soPath = new File(outDir, o.modelName + ".wrapper.so").getAbsolutePath();
        List<String> cmd = compileCommand(cppPath, asmPath, soPath, incDir,
                libDir, o);
        if (o.verbose) {
            System.out.println("[Inductor] " + String.join(" ", cmd));
        }
        int rc = run(cmd, o.verbose);
        if (rc != 0) {
            throw new IOException("编译 model.so 失败（退出码 " + rc + "）：" + cppPath);
        }
        if (o.verbose) {
            System.out.println("[Inductor] 生成 " + soPath);
        }

        // ---- 5. 打包 .pt2 ----
        String pt2Path = null;
        if (o.makePt2) {
            // 元信息 JSON（平台信息）
            String metaPath = new File(outDir, o.modelName + ".wrapper_metadata.json")
                    .getAbsolutePath();
            Files.write(Paths.get(metaPath),
                    metadataJson(graph, o.device).getBytes(StandardCharsets.UTF_8));

            pt2Path = new File(outDir, o.modelName + ".pt2").getAbsolutePath();
            writePt2(pt2Path, o.modelName, cppPath, soPath, binPath, metaPath);
            if (o.verbose) {
                System.out.println("[Inductor] 打包 " + pt2Path);
            }
        }

        return new Result(cppPath, soPath, pt2Path,
                new ArrayList<>(cg.nativeOps), new ArrayList<>(cg.fallbackOps),
                new ArrayList<>(cg.skipped), graph.constants.size(), blobBytes,
                graph.nodes.size());
    }

    // ------------------------------------------------------------------
    // 常量 blob
    // ------------------------------------------------------------------

    /**
     * 生成 {@code wrapper_metadata.json}。
     *
     * <p><b>格式必须与官方 AOTI 完全一致</b>：只有 5 个平台相关的键。
     * AOTIModelPackageLoader 会用 nlohmann::json 严格解析这个文件，
     * 多余的键值类型不对会直接抛
     * {@code [json.exception.type_error.302] type must be string, but is array}。
     *
     * <p>官方样例：
     * <pre>
     * {
     *     "AOTI_DEVICE_KEY": "mps",
     *     "AOTI_PLATFORM": "darwin",
     *     "AOTI_MACHINE": "arm64",
     *     "AOTI_CPU_ISA": "ASIMD",
     *     "AOTI_COMPUTE_CAPABILITY": ""
     * }
     * </pre>
     *
     * <p>常量表（名字 / 形状 / dtype / 偏移）不走这个文件 ——
     * 它已经编译进 .so 的 {@code constants_info_} 里了。
     */
    static String metadataJson(InductorIr.Graph graph, String deviceKey) {
        String platform;
        String machine;
        String cpuIsa;
        String os = System.getProperty("os.name", "").toLowerCase();
        String arch = System.getProperty("os.arch", "").toLowerCase();
        if (os.contains("mac") || os.contains("darwin")) {
            platform = "darwin";
        } else if (os.contains("linux")) {
            platform = "linux";
        } else {
            platform = "unknown";
        }
        if (arch.contains("aarch64") || arch.contains("arm64")) {
            machine = "arm64";
            cpuIsa = "ASIMD";
        } else if (arch.contains("x86_64") || arch.contains("amd64")) {
            machine = "x86_64";
            cpuIsa = "AVX2";
        } else {
            machine = "unknown";
            cpuIsa = "";
        }
        return "{\"AOTI_DEVICE_KEY\": \"" + escapeJson(deviceKey)
                + "\", \"AOTI_PLATFORM\": \"" + escapeJson(platform)
                + "\", \"AOTI_MACHINE\": \"" + escapeJson(machine)
                + "\", \"AOTI_CPU_ISA\": \"" + escapeJson(cpuIsa)
                + "\", \"AOTI_COMPUTE_CAPABILITY\": \"\"}";
    }

    private static String escapeJson(String s) {
        if (s == null) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"':  sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.toString();
    }

    /**
     * 把常量存储（磁盘）复制到目标路径。
     *
     * <p>纯文件到文件的流式拷贝，不经过堆。
     *
     * @return 写出的字节数
     */
    private static long copyStoreTo(InductorConstStore store, File dest)
            throws IOException {
        // ★ 必须先 flush / close 源文件 ★
        //
        // store 的输出是 BufferedOutputStream（1MB 缓冲），捕获阶段
        // 写入的最后一个缓冲可能还没落盘。这里读到的文件是**残缺的**
        // （甚至 0 字节），于是 .pt2 里的 constants.bin 是空的，
        // 权重全丢，而 E2E 却显示「常量 blob: 716.8 MB」。
        store.flush();

        // ★ 源和目标是同一个文件时不能拷贝 ★
        // 捕获阶段就把常量写进了 outDir/<model>.constants.bin，
        // 编译阶段的 binPath 指向同一个文件。如果还去「拷贝」，
        // 打开 dest 写流会**把源文件截断成 0 字节**，
        // 结果 .pt2 里的 constants.bin 是空的、权重全丢。
        //
        // 这里比较规范化后的绝对路径，相同就直接返回源文件大小。
        File src = store.file();
        try {
            if (src.getCanonicalPath().equals(dest.getCanonicalPath())) {
                // 源和目标是同一个文件 —— 直接用文件大小。
                // （store 已经 close，长度字段可能不准，文件大小才权威。）
                return dest.length();
            }
        } catch (IOException ignore) {
            // 比较失败就按不同文件处理（拷贝一次，最坏情况多占一份空间）。
        }
        long written = 0;
        try (java.io.InputStream in = new java.io.BufferedInputStream(
                new java.io.FileInputStream(src), 1 << 20);
             OutputStream out = new java.io.BufferedOutputStream(
                     new java.io.FileOutputStream(dest), 1 << 20)) {
            byte[] buf = new byte[1 << 20];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                written += n;
            }
        }
        return written;
    }

    /**
     * 写常量 blob。
     *
     * <p><b>布局严格对齐 Python 官方</b>（{@code torch/_inductor/codecache.py}）：
     * 每个常量占 {@code data_size} 字节，{@code data_size} 按 64 字节
     * （{@code AOTI_CONST_ALIGNMENT}）向上对齐；常量之间不留额外空隙。
     * AOTI 运行期的 {@code load_constants} 依赖这个布局步进读取。
     */
    private static long writeConstantsBlob(String path, InductorIr.Graph graph,
                                           java.util.Map<String, byte[]> bytes)
            throws IOException {
        try (OutputStream out = new FileOutputStream(path)) {
            long written = 0;
            for (InductorIr.Buffer buf : graph.constants.values()) {
                byte[] data = bytes != null ? bytes.get(buf.name) : null;
                if (data == null) {
                    data = buf.constantData;
                }
                int dataSize = data != null ? data.length : buf.constantByteSize();
                out.write(data != null ? data : new byte[0]);
                int pad = (64 - (dataSize % 64)) % 64;
                if (pad > 0) {
                    out.write(new byte[pad]);
                }
                written += dataSize + pad;
            }
            return written;
        }
    }

    /**
     * 生成常量符号的汇编文件（等价于 Python 侧的 {@code objcopy}）。
     *
     * <p>符号名的下划线数量区分平台：
     * <ul>
     *   <li>macOS：汇编器自动给符号加一个下划线前缀，
     *       所以 C++ 侧引用 {@code _binary_constants_bin_start}（一个下划线）
     *       时，{@code .globl} 要写 {@code __binary_constants_bin_start}（两个）。</li>
     *   <li>Linux/ELF：不加前缀，{@code .globl} 直接写一个下划线。</li>
     * </ul>
     */
    static String constantsAsm(String binPath) {
        StringBuilder sb = new StringBuilder();
        sb.append("# 自动生成：Java Inductor 常量 blob 的符号定义（等价于 objcopy）\n");
        boolean apple = isMac();
        if (apple) {
            // macOS 用 __TEXT,__const（只读段）。
            //
            // 为什么不能用 __DATA,__data：Mach-O 的 __DATA 是可写段，
            // ld64 在链接超大（>1GB）可写 section 时会直接崩：
            //   clang++: error: linker command failed due to signal
            // 放到 __TEXT,__const 则链接正常 —— 实测 2.54GB 的 .so 一次成功。
            sb.append("\t.section\t__TEXT,__const\n");
            sb.append("\t.globl\t__binary_constants_bin_start\n");
            sb.append("__binary_constants_bin_start:\n");
        } else if (isWindows()) {
            sb.append("\t.section\t.rdata,\"dr\"\n");
            sb.append("\t.globl\t_binary_constants_bin_start\n");
            sb.append("_binary_constants_bin_start:\n");
        } else {
            sb.append("\t.section\t.lrodata,\"a\"\n");
            sb.append("\t.globl\t_binary_constants_bin_start\n");
            sb.append("_binary_constants_bin_start:\n");
        }
        sb.append("\t.balign 64\n");
        sb.append("\t.incbin \"").append(binPath).append("\"\n");
        if (apple) {
            sb.append("\t.globl\t__binary_constants_bin_end\n");
            sb.append("__binary_constants_bin_end:\n");
        } else if (isWindows()) {
            sb.append("\t.globl\t_binary_constants_bin_end\n");
            sb.append("_binary_constants_bin_end:\n");
        } else {
            sb.append("\t.globl\t_binary_constants_bin_end\n");
            sb.append("_binary_constants_bin_end:\n");
        }
        return sb.toString();
    }

    /**
     * 生成**空**的常量符号汇编文件。
     *
     * <p>为什么需要：{@code AOTInductorModelBase::load_constants()} 里引用了
     * {@code _binary_constants_bin_start} / {@code _binary_constants_bin_end}
     * 两个外部符号。即使我们把 {@code include_weights} 设为 false
     * （权重走外部 .bin 文件），链接期这两个符号也必须存在，否则报
     * {@code undefined symbol}。
     *
     * <p>所以这里定义一个**长度为零**的 section —— 正好对应「.so 里没有权重」
     * 这个事实。
     */
    static String emptyConstantsAsm() {
        StringBuilder sb = new StringBuilder();
        sb.append("# 自动生成：Java Inductor 空常量段\n");
        sb.append("# 常量本体在外部 <model>.constants.bin（运行期 mmap），\n");
        sb.append("# 这里只提供基类 load_constants() 所需的空符号。\n");
        if (isMac()) {
            sb.append("\t.section\t__TEXT,__const\n");
            sb.append("\t.globl\t__binary_constants_bin_start\n");
            sb.append("__binary_constants_bin_start:\n");
            sb.append("\t.globl\t__binary_constants_bin_end\n");
            sb.append("__binary_constants_bin_end:\n");
        } else if (isWindows()) {
            sb.append("\t.section\t.rdata,\"dr\"\n");
            sb.append("\t.globl\t_binary_constants_bin_start\n");
            sb.append("_binary_constants_bin_start:\n");
            sb.append("\t.globl\t_binary_constants_bin_end\n");
            sb.append("_binary_constants_bin_end:\n");
        } else {
            sb.append("\t.section\t.lrodata,\"a\"\n");
            sb.append("\t.globl\t_binary_constants_bin_start\n");
            sb.append("_binary_constants_bin_start:\n");
            sb.append("\t.globl\t_binary_constants_bin_end\n");
            sb.append("_binary_constants_bin_end:\n");
        }
        return sb.toString();
    }

    // ------------------------------------------------------------------
    // 编译命令
    // ------------------------------------------------------------------

    /** 构造 clang++ 命令行。 */
    static List<String> compileCommand(String cppPath, String asmPath,
                                        String soPath, String incDir,
                                        String libDir, Options o) {
        List<String> c = new ArrayList<>();
        String compiler = o.compiler.isEmpty() ? detectCompiler() : o.compiler;
        c.add(compiler);
        c.add("-std=c++20");
        c.add("-" + o.optLevel);
        c.add("-DNDEBUG");
        c.add("-fPIC");
        c.add("-shared");
        c.add("-fvisibility=default");
        if (isMac()) {
            c.add("-D__APPLE__");
        } else if (isWindows()) {
            c.add("-D_WIN32");
        } else {
            c.add("-D__linux__");
        }
        if ("mps".equals(o.device)) {
            c.add("-DUSE_MPS");
        } else if ("cuda".equals(o.device)) {
            c.add("-DUSE_CUDA");
        } else if ("xpu".equals(o.device)) {
            c.add("-DUSE_XPU");
        }
        // ★ USE_MMAP_EXTERNAL ★
        // 常量本体在外部 .bin 文件里，运行期由生成的代码 mmap 进来，
        // 再通过 AOTInductorModelBase::update_constants_from_blob()
        // 交给基类处理（它会 memcpy 到设备 buffer 并建出 constants_ 句柄）。
        //
        // 不加这个宏的话，基类的 _get_constants_start() 会去读
        // _binary_constants_bin_start（我们只给了空 section），
        // 权重就全成 0 了。
        c.add("-DUSE_MMAP_EXTERNAL");
        c.add("-I" + incDir);
        c.add("-I" + incDir + "/torch/csrc/api/include");
        // ★ 共享 AOTI C ABI 头文件 ★
        // 生成的 wrapper.cpp 会 #include "aoti_shared_abi.h"，
        // 它在项目的 include 资源目录里。
        String resInc = detectResourceIncludeDir();
        if (!resInc.isEmpty()) {
            c.add("-I" + resInc);
        }
        c.add("-L" + libDir);
        if (!isWindows()) {
            c.add("-Wl,-rpath," + libDir);
        }
        c.add(cppPath);
        c.add(asmPath);
        c.add("-o");
        c.add(soPath);
        c.add("-ltorch");
        c.add("-ltorch_cpu");
        c.add("-lc10");
        return c;
    }

    /** 执行命令，返回退出码。 */
    static int run(List<String> cmd) throws IOException {
        return run(cmd, false);
    }

    /** 执行命令，返回退出码；verbose 时把输出打到 stdout。 */
    static int run(List<String> cmd, boolean verbose) throws IOException {
        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(true);
        Process p = pb.start();
        StringBuilder sb = new StringBuilder();
        try (java.io.BufferedReader r = new java.io.BufferedReader(
                new java.io.InputStreamReader(p.getInputStream(),
                        StandardCharsets.UTF_8))) {
            String line;
            while ((line = r.readLine()) != null) {
                sb.append(line).append('\n');
                if (verbose) {
                    System.out.println("  [clang++] " + line);
                }
            }
        }
        try {
            return p.waitFor();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("编译被中断", e);
        }
    }

    // ------------------------------------------------------------------
    // .pt2 打包
    // ------------------------------------------------------------------

    /**
     * 写 .pt2 包（PT2Archive 格式 = 标准 ZIP）。
     *
     * <p>结构与 Python 侧 {@code torch._inductor.package.package_aoti()} 完全一致：
     * <pre>
     * &lt;root&gt;/archive_format                       -&gt; "pt2"
     * &lt;root&gt;/archive_version                      -&gt; "0"
     * &lt;root&gt;/.data/version                        -&gt; "6\n"
     * &lt;root&gt;/byteorder                            -&gt; "little"
     * &lt;root&gt;/.data/serialization_id               -&gt; 40 位十六进制串
     * &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;name&gt;.wrapper.so
     * &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;name&gt;.wrapper.cpp
     * &lt;root&gt;/data/aotinductor/&lt;model&gt;/&lt;name&gt;.wrapper_metadata.json
     * </pre>
     */
    static void writePt2(String pt2Path, String modelName, String cppPath,
                         String soPath, String binPath, String metadataPath)
            throws IOException {
        File out = new File(pt2Path);
        String root = modelName;
        try (ZipOutputStream zos = new ZipOutputStream(
                new FileOutputStream(out))) {
            // archive_format
            put(zos, root + "/archive_format", "pt2".getBytes(StandardCharsets.UTF_8));
            put(zos, root + "/archive_version", "0".getBytes(StandardCharsets.UTF_8));
            put(zos, root + "/byteorder", "little".getBytes(StandardCharsets.UTF_8));
            put(zos, root + "/.data/version", "6\n".getBytes(StandardCharsets.UTF_8));
            put(zos, root + "/.data/serialization_id",
                    serializationId().getBytes(StandardCharsets.UTF_8));

            String dir = root + "/data/aotinductor/" + modelName + "/";
            addFile(zos, dir + modelName + ".wrapper.so", new File(soPath));
            addFile(zos, dir + modelName + ".wrapper.cpp", new File(cppPath));
            // ★ 常量本体 ★
            // 权重在独立的 .bin 文件里（运行期由 .so mmap 载入）。
            // 必须**原样**（STORED，不压缩）加入包里 —— 权重本来就是
            // 二进制，压缩既慢又几乎压不动（bfloat16 的随机位），
            // 而且 DEFLATED 会在 zip 流里缓冲大量数据，1.5GB 直接 OOM。
            addFile(zos, dir + modelName + ".constants.bin", new File(binPath),
                    true);
            // 元信息 JSON：描述常量表（名字 / 形状 / dtype / 偏移）。
            addFile(zos, dir + modelName + ".wrapper_metadata.json",
                    new File(metadataPath), true);

            // 顶层（部分 loader 会在根目录找这些）
            put(zos, "archive_format", "pt2".getBytes(StandardCharsets.UTF_8));
            put(zos, "archive_version", "0".getBytes(StandardCharsets.UTF_8));
            put(zos, "byteorder", "little".getBytes(StandardCharsets.UTF_8));
        }
    }

    private static void addFile(ZipOutputStream zos, String name, File f)
            throws IOException {
        addFile(zos, name, f, false);
    }

    /**
     * 把文件加进 zip。
     *
     * @param stored true 用 STORED（不压缩），false 用 DEFLATED
     */
    private static void addFile(ZipOutputStream zos, String name, File f,
                                boolean stored) throws IOException {
        ZipEntry e = new ZipEntry(name);
        if (stored) {
            // STORED 必须自己给 size / crc（zip 格式要求），
            // 否则 ZipOutputStream 会报 "invalid entry size"。
            e.setMethod(ZipEntry.STORED);
            e.setSize(f.length());
            e.setCompressedSize(f.length());
            CRC32 crc = new CRC32();
            try (java.io.InputStream in = new java.io.BufferedInputStream(
                    new java.io.FileInputStream(f))) {
                byte[] buf = new byte[1 << 20];
                int n;
                while ((n = in.read(buf)) > 0) {
                    crc.update(buf, 0, n);
                }
            }
            e.setCrc(crc.getValue());
        } else {
            e.setMethod(ZipEntry.DEFLATED);
        }
        zos.putNextEntry(e);
        // ★ 流式拷贝 ★
        // 权重文件有 1.5GB，不能读进内存。用 1MB 缓冲的分块拷贝。
        try (java.io.InputStream in = new java.io.BufferedInputStream(
                new java.io.FileInputStream(f), 1 << 20)) {
            byte[] buf = new byte[1 << 20];
            int n;
            while ((n = in.read(buf)) > 0) {
                zos.write(buf, 0, n);
            }
        }
        zos.closeEntry();
    }

    private static void put(ZipOutputStream zos, String name, byte[] data)
            throws IOException {
        ZipEntry e = new ZipEntry(name);
        e.setMethod(ZipEntry.STORED);
        e.setSize(data.length);
        e.setCompressedSize(data.length);
        CRC32 crc = new CRC32();
        crc.update(data);
        e.setCrc(crc.getValue());
        zos.putNextEntry(e);
        zos.write(data);
        zos.closeEntry();
    }

    /** 40 位十六进制 serialization id。 */
    static String serializationId() {
        StringBuilder sb = new StringBuilder(40);
        java.util.Random r = new java.util.Random();
        for (int i = 0; i < 40; i++) {
            sb.append(Integer.toHexString(r.nextInt(16)));
        }
        return sb.toString();
    }

    // ------------------------------------------------------------------
    // 环境探测
    // ------------------------------------------------------------------

    static boolean isMac() {
        return System.getProperty("os.name", "").toLowerCase().contains("mac");
    }

    static boolean isWindows() {
        return System.getProperty("os.name", "").toLowerCase().contains("win");
    }

    /** 探测编译器。 */
    static String detectCompiler() {
        if (isWindows()) {
            return "clang++";
        }
        for (String c : new String[] {"clang++", "c++", "g++"}) {
            if (which(c)) {
                return c;
            }
        }
        throw new IllegalStateException("找不到 C++ 编译器（clang++ / c++）");
    }

    /** 探测 libtorch include 目录。 */
    static String detectIncludeDir() {
        // 1) 环境变量
        String env = System.getenv("TORCH_INCLUDE_DIR");
        if (env != null && !env.isEmpty()
                && new File(env, "torch/script.h").exists()) {
            return env;
        }
        String home = System.getenv("TORCH_HOME");
        if (home != null && !home.isEmpty()) {
            String inc = home + "/include";
            if (new File(inc, "torch/script.h").exists()) {
                return inc;
            }
        }
        // 2) javacpp 缓存
        String cache = System.getProperty("user.home") + "/.javacpp/cache";
        File cacheDir = new File(cache);
        if (cacheDir.isDirectory()) {
            File[] dirs = cacheDir.listFiles();
            if (dirs != null) {
                for (File d : dirs) {
                    if (!d.isDirectory()) {
                        continue;
                    }
                    File[] inner = d.listFiles();
                    if (inner == null) {
                        continue;
                    }
                    for (File i2 : inner) {
                        File inc = new File(i2, "include");
                        if (new File(inc, "torch/script.h").exists()) {
                            return inc.getAbsolutePath();
                        }
                        File inc2 = new File(i2, "macosx-arm64/include");
                        if (new File(inc2, "torch/script.h").exists()) {
                            return inc2.getAbsolutePath();
                        }
                    }
                }
            }
        }
        // 3) 项目内 cppbuild（libtorch 从源码构建时的产物）
        File[] roots = {
            new File("cppbuild/macosx-arm64/pytorch/torch/include"),
            new File("target/native/org/bytedeco/pytorch/macosx-arm64/include"),
        };
        for (File r : roots) {
            if (new File(r, "torch/script.h").exists()) {
                return r.getAbsolutePath();
            }
        }
        // 4) 从 lib 目录反推
        String lib = detectLibDir();
        if (!lib.isEmpty()) {
            File torchDir = new File(lib).getParentFile();
            if (torchDir != null) {
                File inc = new File(torchDir, "include");
                if (new File(inc, "torch/script.h").exists()) {
                    return inc.getAbsolutePath();
                }
            }
        }
        return "";
    }

    /**
     * 探测项目自带的 include 资源目录（{@code aoti_shared_abi.h} 等）。
     *
     * <p>候选顺序：
     * <ol>
     *   <li>环境变量 {@code PYTORCH_JAVA_INCLUDE_DIR}</li>
     *   <li>{@code src/main/resources/org/bytedeco/pytorch/include}</li>
     *   <li>{@code target/classes/org/bytedeco/pytorch/include}（打包后）</li>
     * </ol>
     */
    static String detectResourceIncludeDir() {
        String env = System.getenv("PYTORCH_JAVA_INCLUDE_DIR");
        if (env != null && !env.isEmpty()) {
            return env;
        }
        String[] candidates = {
            "src/main/resources/org/bytedeco/pytorch/include",
            "target/classes/org/bytedeco/pytorch/include",
            "target/classes/include",
        };
        for (String c : candidates) {
            File d = new File(c);
            if (new File(d, "aoti_shared_abi.h").exists()) {
                return d.getAbsolutePath();
            }
        }
        return "";
    }

    /** 探测 libtorch lib 目录。 */
    static String detectLibDir() {        String env = System.getenv("TORCH_LIB_DIR");
        if (env != null && !env.isEmpty()) {
            return env;
        }
        String home = System.getenv("TORCH_HOME");
        if (home != null && !home.isEmpty()) {
            File lib = new File(home, "lib");
            if (lib.isDirectory()) {
                return lib.getAbsolutePath();
            }
        }
        String cache = System.getProperty("user.home") + "/.javacpp/cache";
        File cacheDir = new File(cache);
        if (cacheDir.isDirectory()) {
            File[] dirs = cacheDir.listFiles();
            if (dirs != null) {
                for (File d : dirs) {
                    if (!d.isDirectory()) {
                        continue;
                    }
                    File[] inner = d.listFiles();
                    if (inner == null) {
                        continue;
                    }
                    for (File i2 : inner) {
                        for (String sub : new String[] {
                                "macosx-arm64", "macosx-x86_64", "linux-x86_64",
                                "linux-arm64", "windows-x86_64"}) {
                            File lib = new File(i2, sub);
                            if (new File(lib, "libtorch_cpu.dylib").exists()
                                    || new File(lib, "libtorch_cpu.so").exists()
                                    || new File(lib, "torch_cpu.dll").exists()) {
                                return lib.getAbsolutePath();
                            }
                        }
                    }
                }
            }
        }
        for (String p : new String[] {
                "cppbuild/macosx-arm64/pytorch/torch/lib",
                "target/native/org/bytedeco/pytorch/macosx-arm64"}) {
            File f = new File(p);
            if (new File(f, "libtorch_cpu.dylib").exists()
                    || new File(f, "libtorch_cpu.so").exists()) {
                return f.getAbsolutePath();
            }
        }
        return "";
    }

    /** 命令是否存在。 */
    static boolean which(String cmd) {
        try {
            Process p = new ProcessBuilder("which", cmd)
                    .redirectErrorStream(true).start();
            return p.waitFor() == 0;
        } catch (Exception e) {
            return false;
        }
    }
}
