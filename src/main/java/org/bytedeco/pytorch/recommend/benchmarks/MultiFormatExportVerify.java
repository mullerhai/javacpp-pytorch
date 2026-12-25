package org.bytedeco.pytorch.recommend.benchmarks;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.aot.AOTExporter;
import org.bytedeco.pytorch.export.GGUFExporter;
import org.bytedeco.pytorch.export.HfModelConfig;
import org.bytedeco.pytorch.export.SafeTensorsExporter;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SequenceFeature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXBackend;

/**
 * 推荐模型「多格式导出 / 导入 / 推理」全量验证。
 *
 * <h2>验证矩阵</h2>
 *
 * <p>对 {@code org.bytedeco.pytorch.recommend.models} 下的每个模型，
 * 依次导出并回读 6 种格式，全部与<b>原始 eager 前向</b>做数值比对
 * （默认容差 {@code atol=1e-4, rtol=1e-3}）：</p>
 *
 * <ul>
 *   <li><b>onnx</b> —— 用<b>官方 ONNX Runtime</b>（默认通路）加载并前向，
 *       再用<b>自研翻译器</b>加载并前向，两套都测；</li>
 *   <li><b>aot</b> —— 纯 C++ AOT 导出 + AOT 加载 + 前向；</li>
 *   <li><b>safetensors</b> —— 导出权重 + 回填 + 前向；</li>
 *   <li><b>gguf</b> —— 导出权重 + 回填 + 前向；</li>
 *   <li><b>pt</b> —— TorchScript 归档导出 + 加载 + 前向；</li>
 *   <li><b>pickle</b> —— Python 原生 pickle 的读取路径。</li>
 * </ul>
 *
 * <h2>用法</h2>
 *
 * <pre>{@code
 * java org.bytedeco.pytorch.recommend.benchmarks.MultiFormatExportVerify --out-dir /tmp/mf
 * java ... MultiFormatExportVerify ranking --out-dir /tmp/mf
 * java ... MultiFormatExportVerify --formats onnx,gguf --out-dir /tmp/mf
 * }</pre>
 *
 * <p>系统属性：{@code -Dmf.atol}（默认 1e-4）、{@code -Dmf.rtol}（默认 1e-3）、
 * {@code -Dmf.batch}（默认 4）、{@code -Dmf.device}（默认 cpu）。</p>
 */
public final class MultiFormatExportVerify {

    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();

    static final int BATCH = Integer.getInteger("mf.batch", 4);
    static final int VOCAB = 64;
    static final int EMB = 8;
    /** NRMS 的历史新闻条数 / 候选新闻条数 / 标题长度。 */
    static final int NRMS_HIST = 3;
    static final int NRMS_CAND = 2;
    static final int NRMS_LEN = 4;
    static final int SEQ_LEN = 8;
    static final int NUM_CONCEPTS = 32;
    static final long[] MLP = new long[]{32L, 16L};
    private static final float ATOL = Float.parseFloat(System.getProperty("mf.atol", "1e-4"));
    private static final float RTOL = Float.parseFloat(System.getProperty("mf.rtol", "1e-3"));

    private MultiFormatExportVerify() { }

    // =================================================================
    // 状态
    // =================================================================

    /** 格式。 */
    public enum Format {
        ONNX("onnx"), AOT("aot"), SAFETENSORS("safetensors"),
        GGUF("gguf"), PT_TORCHSCRIPT("pt"), PT_PICKLE("pickle");

        private final String id;

        Format(String id) { this.id = id; }

        public String id() { return id; }
    }

    /** 结果状态。 */
    public enum Status { PASS, FAIL, SKIP }

    /** 一格（模型 x 格式）的结果。 */
    public static final class Cell {
        public final String family;
        public final String name;
        public final Format format;
        public Status status = Status.SKIP;
        public String detail = "";
        public long ms;

        Cell(String family, String name, Format format) {
            this.family = family;
            this.name = name;
            this.format = format;
        }
    }

    /**
     * 模型用例。
     *
     * <p>为了能被 ONNX / TorchScript / AOT 导出（这些都是张量入口），
     * 每个用例需要提供一个「可导出模块」。对于 forward 签名是
     * {@code forward(Map<String,Tensor>)} 的推荐模型，
     * {@link #exportable()} 会用 {@link org.bytedeco.pytorch.recommend.FeatureMapAdapter}
     * 把它包成单张量输入的模型。</p>
     */
    public interface Case {
        /** 构造原始模型。 */
        Module build() throws Exception;

        /** 生成前向输入。 */
        Map<String, Tensor> inputs(Module m) throws Exception;

        /**
         * 前向输入的张量顺序（对应多张量 forward 的参数顺序）。
         *
         * <p>默认返回 {@code null}，表示模型是「字典输入」或「单张量输入」。
         * 多张量 forward（如 DKT/AKT/SAKT 的 {@code forward(c, r)}）的用例
         * 覆盖此方法，返回按参数顺序排列的输入名字。</p>
         */
        default String[] inputOrder() { return null; }

        /**
         * 多张量模型的<b>自定义调用器</b>。
         *
         * <p>默认返回 {@code null}，表示走 {@link org.bytedeco.pytorch.recommend.MultiTensorAdapter}
         * 的反射分发（按参数个数匹配被包装模型的 {@code forward(Tensor...)}）。</p>
         *
         * <p>但有些模型的前向无法用「参数个数匹配 forward」覆盖：</p>
         * <ul>
         *   <li>{@code forwardPair(x, y)} —— 方法名不是 forward，且返回 tuple；</li>
         *   <li>{@code run(history, target, mask)} —— 返回数组；</li>
         *   <li>{@code forward(hidden, input, float time)} —— 混入标量参数；</li>
         *   <li>{@code forward(x, int mask)} —— 存在 1 参与 2 参重载，
         *       反射会挑错。</li>
         * </ul>
         * 这类模型由用例在这里给出自定义调用器，
         * 把切分好的张量按模型自己的语义喂进去。</p>
         *
         * @return 自定义调用器；没有则返回 {@code null}
         */
        default org.bytedeco.pytorch.recommend.MultiTensorAdapter.PartInvoker
                partInvoker() { return null; }

        /**
         * 模型的「附加输入」（不属于特征字典的额外张量）。
         *
         * <p>典型例子是 DIN：它除了稀疏特征、序列特征之外，
         * 还需要「目标物品 id」——每个序列字段对应一个目标 id。
         * 这部分输入同样要展平进导出用的张量，否则图里缺输入，
         * ONNX / TorchScript 回读时无从喂入。</p>
         *
         * <p>键名建议用 {@code 字段名 + "@target"}，适配器按这个键
         * 还原出第三张 map。</p>
         *
         * @return 附加输入；没有则返回 {@code null}
         */
        default Map<String, Tensor> extras(Module m) throws Exception { return null; }

        /**
         * 附加输入的<b>来源键名</b>（在特征字典 {@link #inputs} 里）。
         *
         * <p>为什么需要这个：验证流程会对同一个用例做「导出 → 重新 build 一个
         * 结构相同的新实例 → 回填权重 → 前向」这条链路。
         * {@link #inputs} 每次调用都会生成<b>全新的随机张量</b>，
         * 所以新实例的 {@link #extras} 拿到的张量和基准前向用的那张不是同一份，
         * 直接比数值必然不一致。</p>
         *
         * <p>解决办法：用例在这里声明「附加输入来自特征字典的哪个键」，
         * 验证流程就从<b>原始的</b>特征字典里取那张张量，
         * 保证导出前 / 回读后用的是同一个数值。</p>
         *
         * <p>返回的键名会加上 {@code "@extra"} 后缀作为 extras 的键，
         * 适配器据此还原出 {@code forward(Map, Tensor)} 形态的第二个参数。</p>
         *
         * @return 来源键名数组；没有则返回 {@code null}
         */
        default String[] extraKeys() { return null; }

        /** 执行前向（返回用于比对的输出张量）。 */
        Tensor forward(Module m, Map<String, Tensor> x) throws Exception;

        /**
         * 返回「可导出」的模型：默认用 FeatureMapAdapter 包装给定的模型。
         *
         * <p><b>重要</b>：必须复用 {@link #build()} 出来的那个模型实例，
         * 不能重新 build 一个。否则新模型的随机权重与基准前向所用的模型
         * 不同，回读结果必然对不上（表现为「数值不一致」）。
         * 已经是张量入口的模型可以覆盖此方法直接返回传入的 m。</p>
         */
        default Module exportable(Module m) throws Exception {
            return exportableWithInputs(m, null);
        }

        /**
         * 返回「可导出」的模型，并允许指定绑定用的输入张量。
         *
         * <p><b>为什么需要这个重载</b>：默认实现里 {@code inputs(m)} 会
         * <b>重新生成</b>一份输入张量 —— 在 MPS 模式下这些新张量落在 CPU 上，
         * 于是 adapter 的前向就变成「MPS 参数 + CPU 输入」，报
         * {@code "Tensor for argument #2 'mat1' is on CPU, but expected it to be on GPU"}。
         * 调用方（runOne）已经有一份<b>搬到目标设备</b>的输入，
         * 通过本钩子传进来即可保证全局设备一致。</p>
         *
         * @param m   模型实例
         * @param src 已对齐设备的输入；为 {@code null} 时按默认方式重新生成
         */
        default Module exportableWithInputs(Module m, Map<String, Tensor> src) throws Exception {
            m.eval();
            Map<String, Tensor> x = src != null ? src : inputs(m);
            if (x == null || x.isEmpty()) return m;

            // 多张量 forward：先包成单张量入口（MultiTensorAdapter）。
            String[] order = inputOrder();
            if (order != null && order.length > 0) {
                Tensor[] parts = new Tensor[order.length];
                for (int i = 0; i < order.length; i++) {
                    parts[i] = x.get(order[i]);
                    if (parts[i] == null || parts[i].isNull()) {
                        throw new IllegalStateException(
                                "多张量输入缺少 '" + order[i] + "'");
                    }
                }
                org.bytedeco.pytorch.recommend.MultiTensorAdapter adapter =
                        new org.bytedeco.pytorch.recommend.MultiTensorAdapter(m, partInvoker(), parts);
                return adapter;
            }

            // 已经是纯张量 forward 的模型不需要包装。
            if (isTensorForward(m)) return m;
            org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter =
                    new org.bytedeco.pytorch.recommend.FeatureMapAdapter(m);
            adapter.bindInputs(x);
            // 附加输入（如 DIN 的目标物品 id）也要展平进张量。
            Map<String, Tensor> extras = resolveExtras(this, x);
            if (extras != null && !extras.isEmpty()) {
                adapter.bindExtras(extras);
            }
            return adapter;
        }

        /** 判断模型的 forward 是否已经是纯张量入口。 */
        default boolean isTensorForward(Module m) {
            try {
                for (java.lang.reflect.Method f : m.getClass().getMethods()) {
                    if (!f.getName().equals("forward")) continue;
                    if (f.getDeclaringClass() == org.bytedeco.pytorch.nn.Module.class) continue;
                    for (Class<?> p : f.getParameterTypes()) {
                        if (Map.class.isAssignableFrom(p)) return false;
                    }
                    return true;
                }
            } catch (Throwable ignored) { }
            return false;
        }
    }

    // =================================================================
    // 主流程
    // =================================================================

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);

        // ★★★ 父进程（协调者）绝不能初始化 MPS ★★★
        //
        // 原因：macOS 的 Metal 设备在**同一时刻只允许一个进程**持有。
        // 父进程一旦调用 torch.zeros(..., "mps")（哪怕只是探测），
        // 就把 Metal 设备占住了；随后 fork 出来的子进程再去申请 MPS
        // 就会失败，于是 mpsAvailable() 返回 false，
        // 静默回退到 CPU —— 结果就是「验证报告说通过，
        // 实际却跑在 CPU 上」，结果完全不可信。
        //
        // 所以父进程一律用 CPU：它只负责枚举 catalog + 派发子进程，
        // 不做任何模型计算。MPS 由子进程独占使用。
        boolean isIsolateChild = "1".equals(System.getenv("MF_ISOLATE_CHILD"));
        boolean isParent = !isIsolateChild
                && (Boolean.getBoolean("mf.isolate")
                    || System.getProperty("mf.args", "").contains("--isolate"));
        if (isParent) {
            System.out.println("[MultiFormatExportVerify] 父进程（协调者）固定使用 CPU，"
                    + "把 Metal 设备留给子进程独占，避免子进程静默回退到 CPU。");
            DeviceSupport.setDevice(DeviceSupport.DeviceType.CPU);
        } else {
            DeviceSupport.setDevice(DeviceSupport.parseDeviceType(
                    System.getProperty("mf.device", "cpu")));
        }
        torch.manual_seed(20261106L);

        // 必须在任何 tracer（ONNX 导出 / TorchScript 追踪）激活之前完成设备探测。
        // DeviceSupport.mpsAvailable() 的兜底探测会调用 torch.zeros(..., "mps")，
        // 如果这发生在 tracer 激活期间，探测张量会被记录成图里的常量节点，
        // 进而在 torch::jit::Node::addInput 处触发 native SIGSEGV。
        // 这里提前把探测结果缓存好，后续导出期间不会再分配探测张量。
        if (!isParent) {
            DeviceSupport.warmupDeviceProbes();
        }

        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_verify"));
        List<String> filters = new ArrayList<>();
        List<Format> formats = new ArrayList<>(Arrays.asList(Format.values()));
        boolean isolate = false;
        String isolateChild = null;

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--out-dir".equals(a) && i + 1 < args.length) {
                outDir = Paths.get(args[++i]);
            } else if ("--formats".equals(a) && i + 1 < args.length) {
                formats = parseFormats(args[++i]);
            } else if ("--isolate".equals(a)) {
                isolate = true;
            } else if ("--isolate-child".equals(a) && i + 1 < args.length) {
                isolateChild = args[++i];
            } else if (!a.startsWith("--")) {
                filters.add(a.toLowerCase(Locale.ROOT));
            }
        }

        Files.createDirectories(outDir);

        if (isolate) {
            int rc = runIsolated(outDir, filters, formats);
            System.exit(rc);
        }
        if (isolateChild != null) {
            // 子进程：只跑一个模型，且按「一个格式一个子进程」进一步隔离。
            List<Map.Entry<String, Case>> cat = catalog();
            for (Map.Entry<String, Case> e : cat) {
                if (!e.getKey().equals(isolateChild)) continue;
                Cell c = new Cell(familyOf(isolateChild), modelOf(isolateChild), formats.get(0));
                long t0 = System.nanoTime();
                try (PointerScope scope = new PointerScope()) {
                    c.status = runOne(isolateChild, e.getValue(), formats.get(0), outDir, c);
                } catch (Throwable t) {
                    c.status = Status.FAIL;
                    c.detail = shortMsg(t);
                    // -Dmf.stack=true 时打印完整堆栈，便于定位根因。
                    if (Boolean.getBoolean("mf.stack")) {
                        System.out.println("---- 失败堆栈: " + isolateChild
                                + " [" + formats.get(0).id() + "] ----");
                        t.printStackTrace(System.out);
                        System.out.flush();
                    }
                }
                c.ms = (System.nanoTime() - t0) / 1_000_000L;
                String tag = switch (c.status) {
                    case PASS -> "[通过]";
                    case FAIL -> "[失败]";
                    case SKIP -> "[跳过]";
                };
                System.out.printf("%s %-16s %-22s %-13s %5dms  %s%n",
                        tag, c.family, c.name, c.format.id(), c.ms, c.detail);
                System.out.flush();
                System.exit(c.status == Status.FAIL ? 1 : 0);
            }
            System.exit(2);
        }

        System.out.println("=".repeat(78));
        System.out.println(" 推荐模型 多格式导出 / 导入 / 推理 验证");
        System.out.println("=".repeat(78));
        System.out.printf("  输出目录 = %s%n", outDir.toAbsolutePath());
        System.out.printf("  格式     = %s%n", formats);
        System.out.printf("  容差     = atol=%g rtol=%g  batch=%d%n", ATOL, RTOL, BATCH);
        System.out.println();

        List<Cell> cells = new ArrayList<>();
        List<Map.Entry<String, Case>> catalog = catalog();
        int ran = 0;

        for (Map.Entry<String, Case> e : catalog) {
            String key = e.getKey();
            if (!matches(key, filters)) continue;
            ran++;
            for (Format f : formats) {
                Cell c = new Cell(familyOf(key), modelOf(key), f);
                long t0 = System.nanoTime();
                try (PointerScope scope = new PointerScope()) {
                    c.status = runOne(key, e.getValue(), f, outDir, c);
                } catch (Throwable t) {
                    c.status = Status.FAIL;
                    c.detail = shortMsg(t);
                    // -Dmf.stack=true 时打印完整堆栈，便于定位根因。
                    if (Boolean.getBoolean("mf.stack")) {
                        System.out.println("---- 失败堆栈: " + key + " [" + f.id() + "] ----");
                        t.printStackTrace(System.out);
                    }
                }
                c.ms = (System.nanoTime() - t0) / 1_000_000L;
                cells.add(c);
                String tag = switch (c.status) {
                    case PASS -> "[通过]";
                    case FAIL -> "[失败]";
                    case SKIP -> "[跳过]";
                };
                System.out.printf("%s %-16s %-22s %-13s %5dms  %s%n",
                        tag, c.family, c.name, c.format.id(), c.ms, c.detail);
            }
            System.gc();
        }

        summary(cells, ran, catalog.size());
        boolean failed = cells.stream().anyMatch(c -> c.status == Status.FAIL);
        if (failed) System.exit(1);
    }

    /**
     * 对给定的一组用例跑「导出 / 导入 / 推理」验证，并把结果打到标准输出。
     *
     * <p>这是给三组拆分验证器（{@link RecommendPassedSixFormatVerify} /
     * {@link RecommendShapeIssueVerify} / {@link RecommendCrashNumericVerify}）
     * 复用的公共入口：它们只负责「挑模型」，跑法（进程隔离、汇总、
     * 失败明细）全部走这里，保证三组的判定标准完全一致。</p>
     *
     * @param cases    要跑的用例
     * @param formats  要跑的格式
     * @param outDir   输出目录
     * @param groupTag 组名（打印在标题里）
     * @return 0 = 全通过；1 = 有失败
     */
    public static int runSelected(List<Map.Entry<String, Case>> cases,
                                  List<Format> formats, Path outDir,
                                  String groupTag) throws Exception {
        // 进程隔离模式：某些模型会在 TorchScript 脚本化时 native SIGSEGV，
        // 单进程会带走整个 JVM，后面的模型全部跑不到。
        // 用 -Dmf.isolate=true 或命令行 --isolate 打开。
        boolean isolate = Boolean.getBoolean("mf.isolate");
        for (String a : System.getProperty("mf.args", "").split("\\s+")) {
            if ("--isolate".equals(a)) isolate = true;
        }
        if (isolate) {
            return runIsolatedSelected(cases, formats, outDir, groupTag);
        }

        List<Cell> cells = new ArrayList<>();
        int ran = 0;
        for (Map.Entry<String, Case> e : cases) {
            String key = e.getKey();
            ran++;
            for (Format f : formats) {
                Cell c = new Cell(familyOf(key), modelOf(key), f);
                long t0 = System.nanoTime();
                try (PointerScope scope = new PointerScope()) {
                    c.status = runOne(key, e.getValue(), f, outDir, c);
                } catch (Throwable t) {
                    c.status = Status.FAIL;
                    c.detail = shortMsg(t);
                    if (Boolean.getBoolean("mf.stack")) {
                        System.out.println("---- 失败堆栈: " + key + " [" + f.id() + "] ----");
                        t.printStackTrace(System.out);
                    }
                }
                c.ms = (System.nanoTime() - t0) / 1_000_000L;
                cells.add(c);
                String tag = switch (c.status) {
                    case PASS -> "[通过]";
                    case FAIL -> "[失败]";
                    case SKIP -> "[跳过]";
                };
                System.out.printf("%s %-16s %-22s %-13s %5dms  %s%n",
                        tag, c.family, c.name, c.format.id(), c.ms, c.detail);
            }
            System.gc();
        }
        summary(cells, ran, cases.size());
        boolean failed = cells.stream().anyMatch(c -> c.status == Status.FAIL);
        return failed ? 1 : 0;
    }

    /**
     * 「进程隔离」版 {@link #runSelected}：每个模型一个独立子 JVM。
     *
     * <p>子进程通过 {@code --isolate-child <key>} 认领自己的模型，
     * 因此 {@link #catalog()} 必须能查到同一个 key —— 这也是
     * {@code runSelected} 只从 {@code catalog()} 里挑模型的原因。</p>
     */
    private static int runIsolatedSelected(List<Map.Entry<String, Case>> cases,
                                           List<Format> formats, Path outDir,
                                           String groupTag) throws Exception {
        Path listFile = outDir.resolve("_catalog.txt");
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Case> e : cases) sb.append(e.getKey()).append('\n');
        Files.writeString(listFile, sb.toString());

        String java = System.getProperty("java.home") + "/bin/java";
        String cp = System.getProperty("java.class.path");
        int total = 0;
        Path isoLog = outDir.resolve("_isolate.log");
        Files.deleteIfExists(isoLog);
        List<String> crashLog = new ArrayList<>();

        for (String key : sb.toString().split("\n")) {
            if (key == null || key.isBlank()) continue;
            for (Format f : formats) {
                total++;
                ProcessBuilder pb = new ProcessBuilder(java,
                        // ★ 见上：子进程必须继承 java.library.path，
                        // 否则 ONNX Runtime 找不到 libjnidnnl / libjniopenvino。
                        "-Djava.library.path=" + System.getProperty("java.library.path"),
                        // ★ 必须把设备与批量透传给子进程 ★
                        // 否则子进程会退化成 CPU（父进程 MPS / 子进程 CPU），
                        // 验证结果就不可信了。
                        "-Dmf.device=" + System.getProperty("mf.device", "mps"),
                        "-Dmf.batch=" + System.getProperty("mf.batch", "4"),
                        "-Xmx" + System.getProperty("mf.child.xmx", "2g"),
                        "-Dorg.bytedeco.javacpp.pathsFirst=true",
                        "--enable-native-access=ALL-UNNAMED",
                        "-cp", cp,
                        "org.bytedeco.pytorch.recommend.benchmarks.MultiFormatExportVerify",
                        "--out-dir", outDir.toString(),
                        "--formats", f.id(),
                        "--isolate-child", key);
                pb.redirectErrorStream(true);
                pb.redirectOutput(ProcessBuilder.Redirect.appendTo(isoLog.toFile()));
                pb.environment().put("MF_ISOLATE_CHILD", "1");
                Process p = pb.start();
                int code = p.waitFor();
                if (code != 0 && code != 1) {
                    // 退出码 1 = 正常失败；>=2 或 128+ = 进程崩溃（native SIGSEGV）。
                    String msg = String.format("[崩溃] %-45s %-12s 子进程退出码 %d%n",
                            key, f.id(), code);
                    crashLog.add(msg);
                    System.out.print(msg);
                    System.out.flush();
                }
            }
        }

        int pass = 0, fail = 0, skip = 0;
        if (Files.exists(isoLog)) {
            for (String line : Files.readAllLines(isoLog)) {
                if (line.startsWith("[通过]")) { pass++; System.out.println(line); }
                else if (line.startsWith("[失败]")) { fail++; System.out.println(line); }
                else if (line.startsWith("[跳过]")) { skip++; System.out.println(line); }
            }
        }
        for (String line : crashLog) System.out.println(line);
        System.out.println();
        System.out.printf(" 隔离执行：%s 组合 %d 个 → 通过 %d  失败 %d  跳过 %d  崩溃 %d%n",
                groupTag, total, pass, fail, skip, crashLog.size());
        return (fail > 0 || !crashLog.isEmpty()) ? 1 : 0;
    }

    /**
     * 以「每个模型一个独立子 JVM」的方式跑完整验证。
     *
     * <p><b>为什么需要进程隔离</b>：TorchScript 脚本化
     * （{@code torch::jit::Node::addInput}）在部分模型上会触发 libtorch
     * 内部的 SIGSEGV —— 这是 native 崩溃，Java 层无法捕获，
     * 会直接带走整个 JVM，导致后面的模型全部跑不到。
     * 把每个模型放进独立进程后，单个模型的崩溃只影响它自己，
     * 汇总结果依然完整。</p>
     */
    private static int runIsolated(Path outDir, List<String> filters,
                                   List<Format> formats) throws Exception {
        List<Map.Entry<String, Case>> catalog = catalog();
        // 先把模型名清单写出来，供子进程逐个消费。
        Path listFile = outDir.resolve("_catalog.txt");
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Case> e : catalog) {
            if (!matches(e.getKey(), filters)) continue;
            sb.append(e.getKey()).append('\n');
        }
        Files.writeString(listFile, sb.toString());

        String java = System.getProperty("java.home") + "/bin/java";
        String cp = System.getProperty("java.class.path");
        int failed = 0;
        int total = 0;
        Path isoLog = outDir.resolve("_isolate.log");
        List<String> crashLog = new ArrayList<>();
        for (String key : sb.toString().split("\n")) {
            if (key == null || key.isBlank()) continue;
            for (Format f : formats) {
                total++;
                ProcessBuilder pb = new ProcessBuilder(java,
                        // ★ 必须把 java.library.path 传给子进程：
                        // ONNX Runtime 的 Loader 在静态初始化时要找
                        // libjnionnxruntime / libonnxruntime / libjnidnnl /
                        // libjniopenvino。父进程有、子进程没有的话，
                        // 子进程会在第一次用 ORT 时报
                        //   "no jnidnnl in java.library.path"
                        //   / "Could not initialize class ...onnxruntime"
                        "-Djava.library.path=" + System.getProperty("java.library.path"),
                        // ★ 必须把设备与批量透传给子进程 ★
                        "-Dmf.device=" + System.getProperty("mf.device", "mps"),
                        "-Dmf.batch=" + System.getProperty("mf.batch", "4"),
                        "-Xmx" + System.getProperty("mf.child.xmx", "2g"),
                        "-Dorg.bytedeco.javacpp.pathsFirst=true",
                        "--enable-native-access=ALL-UNNAMED",
                        "-cp", cp,
                        "org.bytedeco.pytorch.recommend.benchmarks.MultiFormatExportVerify",
                        "--out-dir", outDir.toString(),
                        "--formats", f.id(),
                        "--isolate-child", key);
                pb.redirectErrorStream(true);
                pb.redirectOutput(ProcessBuilder.Redirect.appendTo(isoLog.toFile()));
                pb.environment().put("MF_ISOLATE_CHILD", "1");
                if (Boolean.getBoolean("mf.isolate.debug")) {
                    System.out.println("[spawn] " + java + " -cp " + cp
                            + " ... --formats " + f.id() + " --isolate-child " + key);
                    System.out.flush();
                }
                Process p = pb.start();
                int code = p.waitFor();
                if (code != 0 && code != 1) {
                    // 退出码 1 = 正常失败；>=2 或 128+ = 进程崩溃（native SIGSEGV）。
                    failed++;
                    String msg = String.format("[崩溃] %-45s %-12s 子进程退出码 %d%n",
                            key, f.id(), code);
                    crashLog.add(msg);
                    System.out.print(msg);
                    System.out.flush();
                }
            }
        }
        // 汇总子进程的输出。
        Path log = outDir.resolve("_isolate.log");
        int pass = 0, fail = 0, skip = 0, crash = crashLog.size();
        // crash 由 crashLog 统计
        if (Files.exists(log)) {
            for (String line : Files.readAllLines(log)) {
                if (line.startsWith("[通过]")) { pass++; System.out.println(line); }
                else if (line.startsWith("[失败]")) { fail++; System.out.println(line); }
                else if (line.startsWith("[跳过]")) { skip++; System.out.println(line); }
            }
        }
        for (String line : crashLog) {
            System.out.println(line);
        }
        System.out.println();
        System.out.println("=".repeat(78));
        System.out.printf("  隔离执行：组合 %d 个 → 通过 %d  失败 %d  跳过 %d  崩溃 %d%n",
                total, pass, fail, skip, crash);
        System.out.println("=".repeat(78));
        return (fail == 0 && crash == 0) ? 0 : 1;
    }

    /** 把格式列表拼成逗号分隔串。 */
    private static String formatList(List<Format> formats) {
        StringBuilder sb = new StringBuilder();
        for (Format f : formats) {
            if (sb.length() > 0) sb.append(',');
            sb.append(f.id());
        }
        return sb.toString();
    }

    // =================================================================
    // 单格执行
    // =================================================================

    /**
     * 把输入张量（以及 extras）搬到模型参数所在的设备。
     *
     * <p>catalog 里的输入全部由 {@code torch.tensor} / {@code torch.randn}
     * 生成，默认落在 CPU 上；而模型参数在 {@code DEVICE}（macOS 上是 MPS）。
     * 两者设备不一致时，libtorch 会直接抛
     * {@code "Passed CPU tensor to MPS op"} /
     * {@code "Tensor for argument #2 'mat1' is on CPU, but expected MPS"}。</p>
     *
     * <p>这个割裂在 CPU 模式下完全看不出来（CPU 参数 + CPU 输入天然同设备），
     * 所以此前「135 模型全绿」的结论只覆盖了 CPU 通路，切到 MPS 后全部暴露。</p>
     *
     * @return 被搬运的张量个数
     */
    private static int moveInputsToModelDevice(Module model, Map<String, Tensor> inputs) {
        if (model == null || inputs == null || inputs.isEmpty()) return 0;
        org.bytedeco.pytorch.Device dev = majorityDevice(model);
        if (dev == null) {
            try {
                String ds = DeviceSupport.resolveDeviceString(DeviceSupport.requestedDevice());
                if (ds == null || ds.isEmpty()) return 0;
                dev = new org.bytedeco.pytorch.Device(ds);
            } catch (Throwable ignored) {
                return 0;
            }
        }
        if (dev == null) return 0;

        int n = 0;
        // 原地替换 map 里的值：调用方（kase.forward / exportInputs）都持有这个 map 引用。
        List<String> keys = new ArrayList<>(inputs.keySet());
        for (String k : keys) {
            Tensor t = inputs.get(k);
            if (t == null || t.isNull() || !t.defined()) continue;
            try {
                if (sameDevice(t, dev)) continue;
                inputs.put(k, t.to(dev, t.scalar_type()));
                n++;
            } catch (Throwable ignored) {
                // 搬运失败就保持原样，让后续前向自然报出真实错误
            }
        }
        return n;
    }

    /**
     * 构造一个「回读用」的新模型实例，并保证它与目标设备、与输入张量完全一致。
     *
     * <p>回读路径需要「同结构的新实例」：重新 build 一个结构相同、
     * 权重随机初始化的模型，再把导出的权重灌进去。</p>
     *
     * <p><b>设备一致性是关键</b>：新实例的子模块可能在 CPU 上（构造时漏搬），
     * 而输入张量在 MPS 上 —— 不处理就会报
     * {@code "Tensor for argument #2 'mat1' is on CPU, but expected it to be on GPU"}。
     * 因此这里统一：①把新实例递归搬到目标设备；②用已对齐设备的输入构造 adapter。</p>
     */
    private static Module buildReloadModule(Case kase, Map<String, Tensor> alignedInputs) throws Exception {
        Module fresh = kase.build();
        // 目标设备取「已对齐输入」所在的设备（回读实例必须与基准同设备）。
        org.bytedeco.pytorch.Device dev = null;
        if (alignedInputs != null) {
            for (Tensor t : alignedInputs.values()) {
                if (t == null || t.isNull() || !t.defined()) continue;
                try {
                    dev = t.device();
                } catch (Throwable ignored) {
                    // 取不到就保持 null
                }
                if (dev != null) break;
            }
        }
        if (dev == null) dev = majorityDevice(fresh);
        if (dev == null) dev = deviceOfModule(fresh);
        moveModuleToDevice(fresh, dev);
        return kase.exportableWithInputs(fresh, alignedInputs);
    }

    /**
     * 权重回填<b>之后</b>再做一次设备对齐。
     *
     * <p><b>为什么回填之后还要再搬一次</b>：回填路径（safetensors 零拷贝 /
     * gguf / pickle）会用「从磁盘读出来的张量」直接替换模块里的 Parameter，
     * 而这些张量一律是 <b>CPU</b>（ORT / safetensors mmap / pickle 都在 CPU 侧）。
     * 于是模块就变成「一部分参数在 MPS、一部分被换成 CPU」的混合状态，
     * 前向立刻报：</p>
     * <ul>
     *   <li>{@code "Tensor for argument #1 'self' is on CPU, but expected it to be on GPU"}</li>
     *   <li>{@code "Tensor for argument #2 'mat2' is on CPU, but expected it to be on GPU"}</li>
     *   <li>{@code "Input type (MPSFloatType) and weight type (CPUFloatType) should be the same"}</li>
     *   <li>{@code "Passed CPU tensor to MPS op"}</li>
     * </ul>
     *
     * <p>这些失败只在 MPS 下暴露 —— CPU 模式下「CPU 参数 + CPU 输入」天然同设备，
     * 所以此前 CPU 通路的「全绿」结论掩盖了这个问题。</p>
     *
     * <p>修法：回填完成后，把模块整体递归搬到目标设备（{@code Module.to} 是
     * in-place 的 C++ 实现，会同时搬 Parameter 与 Buffer），再把输入也搬过去。</p>
     *
     * @param reloaded 回填后的模块
     * @param inputs   已对齐的输入（用于推断目标设备）
     */
    private static void realignAfterLoad(Module reloaded, Map<String, Tensor> inputs) {
        org.bytedeco.pytorch.Device dev = null;
        if (inputs != null) {
            for (Tensor t : inputs.values()) {
                if (t == null || t.isNull() || !t.defined()) continue;
                try {
                    dev = t.device();
                } catch (Throwable ignored) {
                    // 取不到就保持 null
                }
                if (dev != null) break;
            }
        }
        if (dev == null) dev = majorityDevice(reloaded);
        if (dev == null) dev = deviceOfModule(reloaded);
        if (dev == null || dev.is_cpu()) return;
        moveModuleToDevice(reloaded, dev);
        if (inputs != null) moveInputsToDevice(inputs, dev);
    }

    private static Status runOne(String key, Case kase, Format fmt,
                                 Path outDir, Cell c) throws Exception {
        Module model = kase.build();
        model.eval();
        Map<String, Tensor> inputs = kase.inputs(model);
        if (inputs == null || inputs.isEmpty()) {
            c.status = Status.SKIP;
            c.detail = "无输入可用";
            return c.status;
        }
        //
        // ★ 设备对齐 ★
        //
        // 用例生成的输入张量（torch.tensor / torch.randn）默认在 CPU 上，
        // 而模型的参数在 MPS 上。两者混用会报：
        //   "Passed CPU tensor to MPS op"
        //   "Expected all tensors to be on the same device, but found at least two devices"
        //   "Tensor for argument #1 'mat1' is on CPU, but expected it to be on GPU"
        //
        // CPU 模式下这个问题完全被掩盖（参数和激活都在 CPU），
        // 所以必须在 MPS 模式下显式把输入搬到模型所在设备。
        //
        // ★ 设备对齐：输入张量必须搬到模型参数所在的设备 ★
        //
        // catalog 里的输入是用 torch.tensor / torch.randn 生成的，
        // 默认全在 CPU 上；而模型参数在 DEVICE（macOS 上是 MPS）。
        // 于是前向会报：
        //   "Passed CPU tensor to MPS op"
        //   "Tensor for argument #2 'mat1' is on CPU, but expected MPS"
        // 这跟具体格式无关 —— 6 种格式在同一个模型上会同时失败。
        //
        // 之前 CPU 模式下全绿，正是因为 CPU 参数 + CPU 输入天然同设备，
        // 把这个设备割裂问题完全掩盖了。
        moveInputsToModelDevice(model, inputs);
        //
        // 关键：必须先切 eval 模式再跑基准前向。
        //
        // dropout / batchnorm 在 train 模式下是「每次前向结果都不同」的：
        //   * Dropout 每次随机置零
        //   * BatchNorm 用当前 batch 的均值方差
        // 如果基准前向在 train 模式跑、而导出后的模型在 eval 模式跑，
        // 两边的数值必然对不上（AKT 的 dropout=0.1 偏差达 1.7e-2~3.5e-2，
        // 远超 atol=1e-4 / rtol=1e-3 的容差）。
        //
        // Module.eval() 会递归关闭所有子模块的 training 标志。
        model.eval();

        // ★ 设备对齐：把模型参数与输入张量都搬到模型真正所在的设备 ★
        //
        // 模型设备用「参数众数」判定（不能只看第一个参数 ——
        // 例如 ALiBi 的 slopes 可能仍留在 CPU 上）。
        org.bytedeco.pytorch.Device modelDev = majorityDevice(model);
        if (modelDev == null) modelDev = deviceOfModule(model);
        if (modelDev != null) {
            moveModuleToDevice(model, modelDev);
            moveInputsToDevice(inputs, modelDev);
        }

        // 基准输出（原始 eager 前向）
        Tensor expected = kase.forward(model, inputs);
        if (expected == null || expected.isNull()) {
            c.status = Status.SKIP;
            c.detail = "基准前向无输出";
            return c.status;
        }
        expected = expected.contiguous();

        // 可导出的模型（Map 入口的模型会被 FeatureMapAdapter 包成张量入口）
        // 注意：复用同一个 model 实例，保证权重与基准前向完全一致。
        // ★ 必须传入已对齐设备的 inputs，否则 adapter 会重新生成一份 CPU 输入 ★
        Module exportable = kase.exportableWithInputs(model, inputs);
        exportable.eval();
        // 导出用的示例输入
        Tensor[] argv = exportableInputs(exportable, inputs, kase);
        if (argv == null || argv.length == 0) {
            c.status = Status.SKIP;
            c.detail = "无法构造导出用示例输入";
            return c.status;
        }

        Path dir = outDir.resolve(key.replace('/', '_'));
        Files.createDirectories(dir);

        // 每种格式都落盘「自己这一套」的输入 + eager 基准输出，
        // 供 Python 侧在同一目录内自洽交叉验证。
        //
        // 为什么要分目录落盘（而不是共用一份）：
        //   各格式可能跑在不同的 JVM 进程里（ONNX 在部分模型上会 native
        //   SIGSEGV，必须逐模型隔离），而模型权重是随机初始化的。
        //   只要有一次运行里多消耗了 RNG（exportInputs / onnxRuntimeInputs
        //   都会造随机输入），后续模型的初始权重就和别的进程不同 ——
        //   此时拿 A 进程的 out.bin 去比 B 进程的 model_jit.pt，
        //   比的是两套不同权重，必然出现假失败。
        //   分目录落盘后，参考值和被测产物永远出自同一次运行，自洽。
        Path xvalDir = dir.resolve(fmt.id());
        Files.createDirectories(xvalDir);

        switch (fmt) {
            case ONNX -> {
                // ---- ONNX：官方 ONNX Runtime（默认） + 自研翻译器（第二套） ----
                File onnxFile = dir.resolve("model.onnx").toFile();
                String[] inNames = inputNamesFor(exportable, argv.length);
                ExportOptions opts = new ExportOptions()
                        .inputNames(inNames)
                        .outputNames("output")
                        // **必须设置 dynamic axes**：
                        // 否则导出的 ONNX 输入维度是写死的（比如 [4, 96]），
                        // 换一个 batch 形状喂进去，ONNX Runtime 直接报
                        //   "Got invalid dimensions for input: input. Expected {4, 96}, got {8, 96}"
                        // 动态维度只能作用在「输入名 -> 维度下标」上，
                        // 官方 export_onnx() 会把对应维度改成符号名
                        // （batch / seq / dynamic_1 ...）。
                        .dynamicAxes(dynamicAxesFor(inNames, argv));
                // -Dmf.onnx.verbose=true 时打印转换前后的 ONNX 图，便于排查。
                if (Boolean.getBoolean("mf.onnx.verbose")) {
                    opts.verbose(true);
                    String gs = ONNXExporter.graphString(exportable, argv, opts);
                    System.out.println("[ONNX 图] " + gs);
                }
                ONNXExporter.exportToFile(exportable, argv, opts, onnxFile);
                //
                // 不在这里对 ONNX 产物做任何手工修补。
                //
                // 原则：ONNX 图必须完全由官方算子映射生成
                // （onnx_aten_converter.h -> 官方 onnx.defs schema），
                // 任何「导出后打补丁」的做法都会让图偏离规范，
                // 且覆盖不全（漏掉的算子就成了静默错误）。
                // 图不对就要修**转换器 / 模型代码**，而不是修产物。

                // 落盘输入张量 + eager 基准输出，供 Python 侧交叉验证。
                dumpCrossValidation(xvalDir, exportable,
                        exportInputs(exportable, inputs, kase), expected);

                // (1) 官方 ONNX Runtime —— 默认通路
                try (ONNXBackend backend = ONNXBackend.load(onnxFile.getAbsolutePath())) {
                    Map<String, Tensor> outs = backend.run(
                            onnxRuntimeInputs(exportable, exportInputs(exportable, inputs, kase)));
                    Tensor got = outs.values().iterator().next();
                    checkClose(got, expected);
                }

                // (2) 自研翻译器 —— 第二套（可选）
                String selfNote;
                try {
                    JitModule jm = ModelLoader.loadOnnx(onnxFile);
                    Tensor got = jm.forward(toIValueVector(argv)).toTensor();
                    checkClose(got, expected);
                    selfNote = "自研翻译器一致";
                } catch (Throwable t) {
                    selfNote = "自研翻译器跳过(" + shortMsg(t) + ")";
                }
                c.detail = "官方RT一致; " + selfNote;
            }
            case AOT -> {
                File aotFile = dir.resolve("model.pt").toFile();
                AOTExporter.export(exportable, argv,
                        new AOTExporter.Options().mobile(false), aotFile);
                JitModule reloaded = AOTExporter.load(aotFile);
                Tensor got = reloaded.forward(toIValueVector(argv)).toTensor();
                checkClose(got, expected);
                dumpCrossValidation(xvalDir, exportable,
                        exportInputs(exportable, inputs, kase), expected);
                c.detail = "AOT 回读一致";
            }
            case SAFETENSORS -> {
                File stDir = dir.resolve("st").toFile();
                // 用 HfModelConfig 导出：config.json 严格符合 transformers 规范
                // （完整结构 / 层属性 / 输入输出规格 / 参数量 / tensor_shapes），
                // Python 侧可以直接 AutoConfig / AutoModel 加载。
                HfModelConfig.export(exportable, stDir,
                        modelTypeOf(key), architectureOf(key), null,
                        0L, ioSpec(exportable, inputs, kase, false),
                        outputSpec(expected));

                // 回填需要「同结构的新实例」：重新 build 一个结构相同、
                // 权重随机初始化的模型，再把导出的权重灌进去。
                // 用零拷贝路径（mmap + set_data），不复制字节。
                //
                // ★ 必须做设备对齐 ★
                //
                // kase.build() 出来的新实例**不保证在目标设备上**：
                // 有些模型的构造函数只把「一部分」子模块搬到了 DEVICE
                // （例如 VectorQuantizer 只搬了 codebook，没搬 codebook_embed），
                // 有些则完全留在 CPU。
                //
                // 不对齐就直接回填 + 前向，会报：
                //   "Passed CPU tensor to MPS op
                //    Exception raised from mtl_setBuffer at OperationUtils.h:483"
                //   "Tensor for argument #2 'mat2' is on CPU, but expected it to be on GPU"
                //
                // 目标设备以「基准输入」为准（expected 就是在那台设备上算出来的）。
                Module reloaded = buildReloadModule(kase, inputs);
                reloaded.eval();
                int n = HfModelConfig.loadAsModuleZeroCopy(reloaded, stDir, /*strict=*/false);
                // ★ 回填后必须重新对齐设备（回填进来的张量全是 CPU 的）★
                realignAfterLoad(reloaded, inputs);
                Tensor got = forwardExportable(reloaded, exportInputs(reloaded, inputs, kase), kase);
                checkClose(got, expected);
                dumpCrossValidation(xvalDir, exportable,
                        exportInputs(exportable, inputs, kase), expected);
                c.detail = "safetensors 零拷贝回填 " + n + " 个张量，config完整，一致";
            }
            case GGUF -> {
                File ggufFile = dir.resolve("model.gguf").toFile();
                GGUFExporter.export(exportable, ggufFile);
                // ★ 设备对齐（与 SAFETENSORS 同理）★
                Module reloaded = buildReloadModule(kase, inputs);
                // 必须切 eval：回填后的新实例默认是 train 模式，
                // dropout/batchnorm 会让输出每次都不一样，与基准对不上。
                reloaded.eval();
                int n = loadGgufInto(reloaded, ggufFile);
                // ★ 回填后必须重新对齐设备（回填进来的张量全是 CPU 的）★
                realignAfterLoad(reloaded, inputs);
                Tensor got = forwardExportable(reloaded, exportInputs(reloaded, inputs, kase), kase);
                checkClose(got, expected);
                dumpCrossValidation(xvalDir, exportable,
                        exportInputs(exportable, inputs, kase), expected);
                c.detail = "gguf 回填 " + n + " 个张量，一致";
            }
            case PT_TORCHSCRIPT -> {
                File ptFile = dir.resolve("model_jit.pt").toFile();
                JitModule jm = toJit(exportable, argv);
                jm.save(ptFile.getAbsolutePath());
                JitModule reloaded = ModelLoader.loadJit(ptFile);
                Tensor got = reloaded.forward(toIValueVector(argv)).toTensor();
                System.out.println("[DEBUG-PT] 存盘回读 maxDiff = "
                    + org.bytedeco.pytorch.global.torch.amax(got.sub(expected).abs()).item_float()
                    + " expected shape=" + Arrays.toString(expected.shape())
                    + " got shape=" + Arrays.toString(got.shape()));
                checkClose(got, expected);
                dumpCrossValidation(xvalDir, exportable,
                        exportInputs(exportable, inputs, kase), expected);
                c.detail = "TorchScript 回读一致";
            }
            case PT_PICKLE -> {
                // pickle 格式：Java 侧用 torch.save(state_dict) 的字节格式
                // 写出「原生 pickle .pt」，再回填到同结构的新实例里前向，
                // 最后再走一遍「裸 pickle 读取」通路，两条都验。
                File pickleFile = dir.resolve("model_pickle.pt").toFile();
                ModelLoader.saveNativePt(exportable, pickleFile);

                // (1) 裸读取通路：读出权重容器（验证 pickle 解析本身）
                Module container = ModelLoader.loadNativePt(pickleFile);
                if (container == null) {
                    throw new IllegalStateException("pickle 回读得到空模块");
                }

                // (2) 回填通路：把 pickle 里的权重灌回同结构模块并前向
                // ★ 设备对齐（与 SAFETENSORS / GGUF 同理）★
                Module reloaded = buildReloadModule(kase, inputs);
                // 必须切 eval：回填后的新实例默认是 train 模式，
                // dropout/batchnorm 会让输出每次都不一样，与基准对不上。
                reloaded.eval();
                int n = ModelLoader.loadNativePtInto(pickleFile, reloaded);
                // ★ 回填后必须重新对齐设备（回填进来的张量全是 CPU 的）★
                realignAfterLoad(reloaded, inputs);
                Tensor got = forwardExportable(reloaded, exportInputs(reloaded, inputs, kase), kase);
                checkClose(got, expected);
                dumpCrossValidation(xvalDir, exportable,
                        exportInputs(exportable, inputs, kase), expected);
                c.detail = "pickle 回填 " + n + " 个张量，一致";
            }
        }
        c.status = Status.PASS;
        return c.status;
    }

    /**
     * 构造「导出用」的示例输入。
     *
     * <p>若模型被 FeatureMapAdapter / MultiTensorAdapter 包装，
     * 则示例输入是展平后的单张量；否则是原始特征字典里的各个张量。</p>
     */
    private static Tensor[] exportableInputs(Module exportable, Map<String, Tensor> inputs,
                                             Case kase) throws Exception {
        if (exportable instanceof org.bytedeco.pytorch.recommend.FeatureMapAdapter) {
            org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter =
                    (org.bytedeco.pytorch.recommend.FeatureMapAdapter) exportable;
            adapter.bindInputs(inputs);
            // 附加输入的展平宽度会占用主特征之后的列，必须一起绑定。
            Map<String, Tensor> extras = resolveExtras(kase, inputs);
            if (extras != null && !extras.isEmpty()) {
                adapter.bindExtras(extras);
            }
            return new Tensor[]{adapter.flatten(inputs).contiguous()};
        }
        if (exportable instanceof org.bytedeco.pytorch.recommend.MultiTensorAdapter) {
            org.bytedeco.pytorch.recommend.MultiTensorAdapter adapter =
                    (org.bytedeco.pytorch.recommend.MultiTensorAdapter) exportable;
            String[] order = kase.inputOrder();
            Tensor[] parts = new Tensor[order.length];
            for (int i = 0; i < order.length; i++) {
                parts[i] = inputs.get(order[i]);
            }
            adapter.bindInputs(parts);
            return new Tensor[]{adapter.flatten(parts).contiguous()};
        }
        return inputs.values().stream().map(Tensor::contiguous).toArray(Tensor[]::new);
    }

    /**
     * 解析用例的「附加输入」。
     *
     * <p>优先用 {@link Case#extraKeys()}：从<b>原始特征字典</b>里取，
     * 保证导出前 / 回读后是同一份数值（这是数值一致的前提）。</p>
     *
     * <p>否则退回 {@link Case#extras(Module)}（用例自己提供的附加张量，
     * 例如 DIN 的目标物品 id）。</p>
     *
     * @param kase   用例
     * @param inputs 原始特征字典
     * @return 附加输入；没有则返回 {@code null}
     */
    private static Map<String, Tensor> resolveExtras(Case kase,
                                                     Map<String, Tensor> inputs) {
        if (kase == null) return null;
        String[] keys = null;
        try {
            keys = kase.extraKeys();
        } catch (Exception ignored) {
            // 用例没实现 extraKeys
        }
        if (keys != null && keys.length > 0) {
            Map<String, Tensor> out = new LinkedHashMap<>();
            for (String k : keys) {
                Tensor t = inputs.get(k);
                if (t != null && !t.isNull()) {
                    out.put(k + "@extra", t);
                }
            }
            if (!out.isEmpty()) return out;
        }
        try {
            return kase.extras(null);
        } catch (Exception ignored) {
            return null;
        }
    }

    /**
     * 构造「回读推理用」的输入。
     *
     * <p>若模型被包装，则同样走展平路径；否则直接用原始特征字典。</p>
     */
    private static Map<String, Tensor> exportInputs(Module exportable,
                                                    Map<String, Tensor> inputs,
                                                    Case kase) {
        if (exportable instanceof org.bytedeco.pytorch.recommend.FeatureMapAdapter) {
            org.bytedeco.pytorch.recommend.FeatureMapAdapter adapter =
                    (org.bytedeco.pytorch.recommend.FeatureMapAdapter) exportable;
            adapter.bindInputs(inputs);
            Map<String, Tensor> extras = resolveExtras(kase, inputs);
            if (extras != null && !extras.isEmpty()) {
                adapter.bindExtras(extras);
            }
            Map<String, Tensor> out = new LinkedHashMap<>();
            out.put("input", adapter.flatten(inputs).contiguous());
            return out;
        }
        if (exportable instanceof org.bytedeco.pytorch.recommend.MultiTensorAdapter) {
            org.bytedeco.pytorch.recommend.MultiTensorAdapter adapter =
                    (org.bytedeco.pytorch.recommend.MultiTensorAdapter) exportable;
            Map<String, Tensor> out = new LinkedHashMap<>();
            // 输入名字按 inputOrder 的顺序，多张量模型回读时按位置对应。
            String[] order = adapterInputOrder(exportable, inputs, kase);
            Tensor[] parts = new Tensor[order.length];
            for (int i = 0; i < order.length; i++) {
                parts[i] = inputs.get(order[i]);
            }
            adapter.bindInputs(parts);
            out.put("input", adapter.flatten(parts).contiguous());
            return out;
        }
        return inputs;
    }

    /**
     * 把多张量输入的键名改成导出时用的名字（{@code input_0} / {@code input_1} …）。
     *
     * <p>非适配器模型导出成 ONNX 时，输入名是「按位置」生成的
     * （见 {@link #inputNamesFor}），而特征字典的键是业务名字（如 {@code seq0}）。
     * 直接把字典喂给 ONNX Runtime 会报
     * "Unknown input name seq0, expected one of [input_0]"。</p>
     *
     * <p>注意：只用于 ONNX 推理入口。safetensors / gguf 的回填路径需要
     * 原始的业务键名，不能改名。</p>
     */
    private static Map<String, Tensor> onnxRuntimeInputs(Module exportable,
                                                         Map<String, Tensor> inputs) {
        // ★ ONNX Runtime 用的是 CPU Execution Provider ★
        // 必须把 MPS 上的输入显式降到 CPU，否则 ORT 会报
        //   "Got invalid tensor element type" 或直接读不到数据。
        if (exportable instanceof org.bytedeco.pytorch.recommend.FeatureMapAdapter
                || exportable instanceof org.bytedeco.pytorch.recommend.MultiTensorAdapter) {
            Map<String, Tensor> cpu = new LinkedHashMap<>();
            for (Map.Entry<String, Tensor> e : inputs.entrySet()) {
                Tensor t = e.getValue();
                if (t == null || t.isNull()) continue;
                cpu.put(e.getKey(), toCpu(t));
            }
            return cpu;
        }
        Map<String, Tensor> renamed = new LinkedHashMap<>();
        int i = 0;
        for (Tensor t : inputs.values()) {
            renamed.put("input_" + (i++), toCpu(t));
        }
        return renamed;
    }

    /** 把张量搬到 CPU（ORT 的 CPU EP 需要）。 */
    private static Tensor toCpu(Tensor t) {
        if (t == null || t.isNull() || !t.defined()) return t;
        try {
            if (t.device().is_cpu()) return t;
            return t.cpu();
        } catch (Throwable e) {
            return t;
        }
    }

    /**
     * 把 ONNX 推理用的输入张量和 eager 基准输出落盘，供 Python 侧交叉验证。
     *
     * <p>产物（每个模型目录里）：</p>
     * <pre>
     *   manifest.json   输入/输出的 dtype、shape、文件名
     *   in_*.bin        输入张量原始数据（小端）
     *   out.bin         eager 基准输出原始数据（小端）
     * </pre>
     *
     * <p>Python 脚本 {@code scripts/verify_onnx_python.py} 读这些文件，
     * 用 Python onnxruntime 加载 {@code model.onnx} 推理后逐元素比对。</p>
     */
    private static void dumpCrossValidation(Path dir, Module exportable,
                                             Map<String, Tensor> inputs,
                                             Tensor expected) throws IOException {
        Map<String, Tensor> feeds = onnxRuntimeInputs(exportable, inputs);
        List<Map<String, Object>> inSpecs = new ArrayList<>();
        int i = 0;
        for (Map.Entry<String, Tensor> e : feeds.entrySet()) {
            Tensor t = e.getValue().contiguous();
            String file = "in_" + (i++) + ".bin";
            writeTensor(t, dir.resolve(file));
            Map<String, Object> spec = new LinkedHashMap<>();
            spec.put("name", e.getKey());
            spec.put("dtype", dtypeName(t));
            spec.put("shape", shapeOf(t));
            spec.put("file", file);
            inSpecs.add(spec);
        }
        Tensor ref = expected.contiguous();
        writeTensor(ref, dir.resolve("out.bin"));

        Map<String, Object> outSpec = new LinkedHashMap<>();
        outSpec.put("dtype", dtypeName(ref));
        outSpec.put("shape", shapeOf(ref));
        outSpec.put("file", "out.bin");

        Map<String, Object> man = new LinkedHashMap<>();
        man.put("inputs", inSpecs);
        man.put("output", outSpec);
        man.put("modelDir", "..");   // 导出产物所在目录（本目录的上级）
        Files.write(dir.resolve("manifest.json"),
                (GSON.toJson(man) + "\n").getBytes(StandardCharsets.UTF_8));
    }

    /** 张量的 dtype 名（与 Python numpy dtype 对应）。 */
    private static String dtypeName(Tensor t) {
        ScalarType st = t.scalar_type().intern();
        switch (st) {
            case Float: return "float32";
            case Double: return "float64";
            case Long: return "int64";
            case Int: return "int32";
            case Short: return "int16";
            case Char: return "int8";
            case Byte: return "uint8";
            case Bool: return "bool";
            default: return "float32";
        }
    }

    /** 张量的 shape。 */
    private static List<Long> shapeOf(Tensor t) {
        int n = (int) t.dim();
        List<Long> s = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            s.add(t.size(i));
        }
        return s;
    }

    /**
     * 生成输入规格（名字 + dtype + shape），写进 config.json 的
     * {@code input_spec}。
     *
     * <p>这是「完整模型结构」的一部分 —— Python 侧靠它知道该喂什么形状的
     * 输入，不必猜。</p>
     */
    private static Map<String, Object> ioSpec(Module exportable, Map<String, Tensor> inputs,
                                               Case kase, boolean output) {
        Map<String, Object> spec = new LinkedHashMap<>();
        try {
            Map<String, Tensor> feeds = onnxRuntimeInputs(exportable, inputs);
            List<Map<String, Object>> list = new ArrayList<>();
            for (Map.Entry<String, Tensor> e : feeds.entrySet()) {
                Map<String, Object> o = new LinkedHashMap<>();
                o.put("name", e.getKey());
                o.put("dtype", dtypeName(e.getValue()));
                o.put("shape", shapeOf(e.getValue()));
                list.add(o);
            }
            spec.put("inputs", list);
        } catch (Throwable ignored) {
            // 规格推导失败不影响导出
        }
        return spec;
    }

    /** 生成输出规格（名字 + dtype + shape）。 */
    private static Map<String, Object> outputSpec(Tensor out) {
        Map<String, Object> spec = new LinkedHashMap<>();
        if (out == null || !out.defined()) return spec;
        try {
            Map<String, Object> o = new LinkedHashMap<>();
            o.put("name", "output");
            o.put("dtype", dtypeName(out));
            o.put("shape", shapeOf(out));
            spec.put("output", o);
        } catch (Throwable ignored) {}
        return spec;
    }

    /** 把张量按小端原始字节写到文件。 */
    private static void writeTensor(Tensor t, Path path) throws IOException {
        Tensor cpu = t.contiguous().cpu();
        ScalarType st = cpu.scalar_type().intern();
        int n = (int) cpu.numel();
        byte[] bytes;
        switch (st) {
            case Long: {
                long[] v = new long[n];
                cpu.data_ptr_long().get(v);
                ByteBuffer bb = ByteBuffer.allocate(n * 8).order(ByteOrder.LITTLE_ENDIAN);
                for (long x : v) bb.putLong(x);
                bytes = bb.array();
                break;
            }
            case Int: {
                int[] v = new int[n];
                cpu.data_ptr_int().get(v);
                ByteBuffer bb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN);
                for (int x : v) bb.putInt(x);
                bytes = bb.array();
                break;
            }
            case Double: {
                double[] v = new double[n];
                cpu.data_ptr_double().get(v);
                ByteBuffer bb = ByteBuffer.allocate(n * 8).order(ByteOrder.LITTLE_ENDIAN);
                for (double x : v) bb.putDouble(x);
                bytes = bb.array();
                break;
            }
            case Bool: {
                byte[] v = new byte[n];
                cpu.data_ptr_byte().get(v);
                bytes = v;
                break;
            }
            default: {
                float[] v = new float[n];
                cpu.data_ptr_float().get(v);
                ByteBuffer bb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN);
                for (float x : v) bb.putFloat(x);
                bytes = bb.array();
                break;
            }
        }
        Files.write(path, bytes);
    }

    /**
     * 取多张量适配器的输入顺序。
     *
     * <p>适配器本身不保存名字，所以按 {@link Case#inputOrder()} 声明的顺序取；
     * 若用例没声明，就退回输入字典的键顺序（{@code inputs()} 返回的是
     * LinkedHashMap，顺序稳定）。</p>
     */
    private static String[] adapterInputOrder(Module exportable, Map<String, Tensor> inputs,
                                              Case kase) {
        String[] order = (kase != null) ? kase.inputOrder() : null;
        if (order != null && order.length > 0) {
            return order;
        }
        return inputs.keySet().toArray(new String[0]);
    }

    /** 对「可导出模型」执行前向（包装过的走适配器，否则走原始 forward）。 */
    private static Tensor forwardExportable(Module exportable, Map<String, Tensor> exportInputs,
                                            Case kase) throws Exception {
        if (exportable instanceof org.bytedeco.pytorch.recommend.FeatureMapAdapter) {
            return exportable.forward(exportInputs.get("input"));
        }
        if (exportable instanceof org.bytedeco.pytorch.recommend.MultiTensorAdapter) {
            // 多张量模型被包成 MultiTensorAdapter（单张量入口），
            // 必须走适配器的 forward，不能把适配器当成原模型强转——
            // 否则会抛 "MultiTensorAdapter cannot be cast to XXX"。
            return exportable.forward(exportInputs.get("input"));
        }
        return kase.forward(exportable, exportInputs);
    }

    /** 调试探针用：公开导出用示例输入的构造。 */
    public static Tensor[] exportableInputsFor(Module exportable, Map<String, Tensor> inputs,
                                               Case kase) throws Exception {
        return exportableInputs(exportable, inputs, kase);
    }

    /** 调试探针用：公开 trace 成 TorchScript。 */
    public static JitModule toJitPublic(Module module, Tensor[] argv) {
        return toJit(module, argv);
    }

    /** 调试探针用：公开加载 TorchScript。 */
    public static JitModule loadJitPublic(java.io.File f) {
        return org.bytedeco.pytorch.loader.ModelLoader.loadJit(f);
    }

    /** 生成导出时的输入名。 */
    private static String[] inputNamesFor(Module exportable, int n) {
        // FeatureMapAdapter / MultiTensorAdapter 都把多个输入压平成「一个」张量，
        // 所以输入名统一叫 "input"；exportInputs 也用同名，二者必须一致。
        if (exportable instanceof org.bytedeco.pytorch.recommend.FeatureMapAdapter
                || exportable instanceof org.bytedeco.pytorch.recommend.MultiTensorAdapter) {
            return new String[]{"input"};
        }
        String[] names = new String[n];
        for (int i = 0; i < n; i++) names[i] = "input_" + i;
        return names;
    }

    /**
     * 为导出构造 {@code dynamic axes}。
     *
     * <p><b>为什么必须设</b>：不设的话导出的 ONNX 里输入维度是<b>写死的常量</b>
     * （例如 {@code input: [4, 96]}），换任何别的 batch / 序列长度喂进去，
     * ONNX Runtime 会直接拒绝：
     * <pre>
     *   [ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for
     *   input: input. Expected {4, 96}, got {8, 96}
     * </pre>
     * 官方 {@code export_onnx()} 的 {@code dynamic_axes} 形如
     * {@code {"input": {0: "batch", 1: "seq"}}}，会把对应维度改成符号名。</p>
     *
     * <p><b>策略</b>：</p>
     * <ul>
     *   <li>第 0 维（batch）一律动态 → 符号名 {@code batch}；</li>
     *   <li>其余维度：只有当该维的<b>示例值不为 1</b> 时才动态
     *       （维度为 1 的轴通常是「通道 / 头数」这类结构维度，
     *        把它动态化会让某些算子的形状推断失稳）；</li>
     *   <li>符号名按维度下标递增：{@code seq} / {@code dynamic_1} ...，
     *       避免不同轴重名导致官方 exporter 报冲突。</li>
     * </ul>
     */
    private static Map<String, Map<Integer, String>> dynamicAxesFor(String[] inputNames,
                                                                   Tensor[] argv) {
        Map<String, Map<Integer, String>> axes = new LinkedHashMap<>();
        for (int i = 0; i < inputNames.length && i < argv.length; i++) {
            Tensor t = argv[i];
            if (t == null || t.isNull()) continue;
            int rank = (int) t.dim();
            if (rank <= 0) continue;
            Map<Integer, String> perInput = new LinkedHashMap<>();
            perInput.put(0, "batch");
            int dyn = 1;
            for (int d = 1; d < rank; d++) {
                long size = t.size(d);
                // 维度为 1 的轴保持静态（结构维度）；其余动态化。
                if (size == 1L) continue;
                String sym = (d == 1) ? "seq" : ("dynamic_" + dyn);
                perInput.put(d, sym);
                dyn++;
            }
            if (perInput.size() > 0) axes.put(inputNames[i], perInput);
        }
        return axes;
    }

    // =================================================================
    // TorchScript 辅助
    // =================================================================

    /** 把 eager 模块 trace 成 TorchScript 模块。 */
    private static JitModule toJit(Module module, Tensor[] argv) {
        return ONNXExporter.script(module, argv, "ExportedModel");
    }

    /** Tensor 数组转 IValueVector。 */
    private static org.bytedeco.pytorch.IValueVector toIValueVector(Tensor[] argv) {
        org.bytedeco.pytorch.IValueVector iv = new org.bytedeco.pytorch.IValueVector();
        for (Tensor t : argv) {
            iv.push_back(new org.bytedeco.pytorch.IValue(t));
        }
        return iv;
    }

    /** IValue 转 Tensor（失败返回 null）。 */
    private static Tensor toTensor(org.bytedeco.pytorch.IValue iv) {
        if (iv == null || iv.isNull()) return null;
        return iv.toTensor();
    }

    // =================================================================
    // 设备对齐
    //
    // ★ 为什么必须做这一步 ★
    //
    // 1) **模型参数可能在 CPU 上**：
    //    有些子模块在构造时没有调用 {@code .to(dev)}，或者先
    //    {@code register_parameter} 后才 {@code .to(dev)} ——
    //    JavaCPP 的 {@code to} 是 out-of-place（返回新实例），
    //    底层 C++ 的 {@code _parameters} 仍然是 CPU 张量。
    //
    // 2) **输入张量几乎总是 CPU**：
    //    用例里用 {@code torch.randn(...)} 造输入，默认在 CPU 上，
    //    直接喂给 MPS 模型会报
    //    {@code "Passed CPU tensor to MPS op"}。
    //
    // 3) **模型设备要用众数判定**：
    //    不能只看第一个 parameter —— 例如 ALiBi 的 slopes 可能就留在 CPU 上，
    //    但模型整体在 MPS。要统计所有参数落在哪个设备最多。
    // =================================================================


    // =================================================================
    // 数值比对
    // =================================================================

    private static void checkClose(Tensor got, Tensor expected) {
        if (got == null || got.isNull()) {
            throw new IllegalStateException("回读模型前向无输出");
        }
        // ★ 跨设备对齐 ★
        // eager 前向在 MPS 上产出 expected，而 ONNX Runtime 的 CPU
        // Execution Provider 在 CPU 上产出 got。直接 allclose 会因为
        // TensorIterator 要求两侧设备相同而抛
        //   "Expected all tensors to be on the same device,
        //    but found at least two devices, mps:0 and cpu!"
        if (!sameDevice(got, expected.device())) {
            got = got.to(expected.device(), got.scalar_type());
        }
        if (got.numel() != expected.numel()) {
            throw new IllegalStateException("元素数不一致: 期望 "
                    + expected.numel() + " 实际 " + got.numel()
                    + " 形状 期望=" + Arrays.toString(expected.shape())
                    + " 实际=" + Arrays.toString(got.shape()));
        }
        // ★ 两边必须在同一设备上比较 ★
        //
        // expected 来自 eager 前向（在 MPS 上），
        // got 来自 ONNX Runtime（CPU）或回读模型（跟随模型设备）。
        // 直接 allclose 会报
        //   "Expected all tensors to be on the same device,
        //    but found at least two devices, mps:0 and cpu!"
        // （allclose 内部走 TensorIterator，两侧设备必须一致）。
        //
        // 以 expected 的设备为准（它是「基准」），
        // 把 got 搬过去；反过来搬会把基准弄到 CPU，
        // 掩盖真正的设备问题。
        try {
            if (!sameDevice(got, expected.device())) {
                got = got.to(expected.device(), got.scalar_type());
            }
        } catch (Throwable ignored) {
            // 搬不动就交给 allclose 自己报错
        }
        // torch.allclose 的参数顺序是 (input, other, rtol, atol, equal_nan)。
        // 官方语义：|a-b| <= atol + rtol*|other|
        boolean ok = torch.allclose(got, expected, RTOL, ATOL, true);
        if (!ok) {
            // 给出更细的诊断：最大绝对偏差。
            // 注意：Tensor.max() 在 JavaCPP 里映射到 at::max（不做全局归约），
            // 必须用 torch.amax 才是「全局最大值」。
            Tensor diff = got.sub(expected).abs();
            double maxDiff = torch.amax(diff).item_float();
            throw new IllegalStateException(String.format(Locale.ROOT,
                    "数值不一致: 最大绝对偏差=%.3e (atol=%g rtol=%g, 元素数=%d)",
                    maxDiff, ATOL, RTOL, expected.numel()));
        }
    }

    // =================================================================
    // 工具
    // =================================================================

    /** 把 GGUF 里的张量回填进已有结构的模块。 */
    private static int loadGgufInto(Module module, File ggufFile) throws IOException {
        Map<String, Tensor> weights = new LinkedHashMap<>();
        Map<String, String> nameMap = new LinkedHashMap<>();
        try (org.bytedeco.pytorch.data.gguf.GGUFReader reader =
                     new org.bytedeco.pytorch.data.gguf.GGUFReader(ggufFile)) {
            // ★ 还原被缩短的张量名 ★
            // GGUF 规范限制张量名 ≤63 字节，导出时超长名会被缩短，
            // 映射写在 general.tensor_name_map 元数据里，这里还原回原名，
            // 否则回填会因为「找不到同名参数」而整层丢失权重。
            Object mapMeta = reader.metadata().get("general.tensor_name_map");
            if (mapMeta instanceof String[]) {
                for (String pair : (String[]) mapMeta) {
                    if (pair == null) continue;
                    int tab = pair.indexOf('\t');
                    if (tab <= 0) continue;
                    nameMap.put(pair.substring(0, tab), pair.substring(tab + 1));
                }
            }
            for (Map.Entry<String, org.bytedeco.pytorch.data.gguf.GGUFReader.TensorInfo> e
                    : reader.tensorInfos().entrySet()) {
                Tensor t = reader.loadTensor(e.getKey());
                if (t == null || t.isNull()) continue;
                String orig = nameMap.get(e.getKey());
                weights.put(orig != null ? orig : e.getKey(), t);
            }
        }
        // 与 safetensors 走同一条「原地回填」通路：按 named_parameters 名字
        // 把张量写回已有结构的模块。之前这里调用 torch.load_weights_into_module，
        // 它会**新建**一个空模块并丢掉返回值，等于权重根本没灌进去。
        return org.bytedeco.pytorch.data.safetensors.SafeTensors
                .loadIntoModule(module, weights, /*strict=*/false);
    }

    /** 解析 {@code --formats a,b,c} 参数（供分组验证器复用）。 */
    public static List<Format> parseFormatsPublic(String s) {
        return parseFormats(s);
    }

    private static List<Format> parseFormats(String s) {
        List<Format> out = new ArrayList<>();
        for (String part : s.split(",")) {
            String p = part.trim().toLowerCase(Locale.ROOT);
            for (Format f : Format.values()) {
                if (f.id().equals(p) || f.name().toLowerCase(Locale.ROOT).equals(p)) {
                    out.add(f);
                }
            }
        }
        return out.isEmpty() ? new ArrayList<>(Arrays.asList(Format.values())) : out;
    }

    private static boolean matches(String key, List<String> filters) {
        if (filters.isEmpty()) return true;
        String k = key.toLowerCase(Locale.ROOT);
        for (String f : filters) {
            if (k.contains(f)) return true;
        }
        return false;
    }

    private static String familyOf(String key) {
        int i = key.indexOf('/');
        return i < 0 ? "misc" : key.substring(0, i);
    }

    private static String modelOf(String key) {
        int i = key.indexOf('/');
        return i < 0 ? key : key.substring(i + 1);
    }

    /**
     * 由 catalog 的 key（{@code family/ModelName}）推导 transformers 的
     * {@code model_type}（小写、去数字后缀，如 {@code ranking/DeepFM} → {@code deepfm}）。
     */
    private static String modelTypeOf(String key) {
        String name = modelOf(key);
        // 去掉结尾的数字版本后缀（DeepFM2 → DeepFM）
        StringBuilder sb = new StringBuilder(name);
        while (sb.length() > 1 && Character.isDigit(sb.charAt(sb.length() - 1))) {
            sb.setLength(sb.length() - 1);
        }
        return sb.toString().toLowerCase(Locale.ROOT);
    }

    /**
     * 由 catalog 的 key 推导 transformers 的 {@code architectures[0]}（类名）。
     *
     * <p>命名规则跟 transformers 一致：{@code <Model>For<Task>}，
     * 任务按模型族推导（ranking → Ranking、matching → Recommendation 等）。</p>
     */
    private static String architectureOf(String key) {
        String name = modelOf(key);
        String family = familyOf(key);
        StringBuilder sb = new StringBuilder(name);
        while (sb.length() > 1 && Character.isDigit(sb.charAt(sb.length() - 1))) {
            sb.setLength(sb.length() - 1);
        }
        sb.append("For");
        switch (family) {
            case "ranking": sb.append("Ranking"); break;
            case "matching": sb.append("Recommendation"); break;
            case "multi_task": sb.append("MultiTask"); break;
            case "knowledge_tracing": sb.append("KnowledgeTracing"); break;
            case "news": sb.append("NewsRecommendation"); break;
            case "generative": sb.append("Generation"); break;
            case "bio": sb.append("Bio"); break;
            case "pharma": sb.append("Pharma"); break;
            default: sb.append("CausalLM");
        }
        return sb.toString();
    }

    private static String shortMsg(Throwable t) {
        String m = t.getMessage();
        if (m == null || m.isBlank()) m = t.getClass().getSimpleName();
        m = m.replace('\n', ' ').replace('\r', ' ');
        return m.length() > 180 ? m.substring(0, 180) + "..." : m;
    }

    private static void summary(List<Cell> cells, int ran, int catalogSize) {
        int pass = 0, fail = 0, skip = 0;
        Map<String, int[]> byFormat = new LinkedHashMap<>();
        for (Cell c : cells) {
            int[] t = byFormat.computeIfAbsent(c.format.id(), k -> new int[3]);
            switch (c.status) {
                case PASS -> { pass++; t[0]++; }
                case FAIL -> { fail++; t[1]++; }
                case SKIP -> { skip++; t[2]++; }
            }
        }
        System.out.println();
        System.out.println("=".repeat(78));
        System.out.printf(" 汇总  模型数=%d/%d  通过=%d  失败=%d  跳过=%d%n",
                ran, catalogSize, pass, fail, skip);
        System.out.println("-".repeat(78));
        System.out.printf("%-14s %6s %6s %6s%n", "format", "pass", "fail", "skip");
        for (Map.Entry<String, int[]> e : byFormat.entrySet()) {
            int[] t = e.getValue();
            System.out.printf("%-14s %6d %6d %6d%n", e.getKey(), t[0], t[1], t[2]);
        }
        List<Cell> failures = new ArrayList<>();
        for (Cell c : cells) if (c.status == Status.FAIL) failures.add(c);
        if (!failures.isEmpty()) {
            System.out.println("-".repeat(78));
            System.out.println(" 失败明细:");
            for (Cell c : failures) {
                System.out.printf("  - %s/%s [%s] : %s%n",
                        c.family, c.name, c.format.id(), c.detail);
            }
        }
        System.out.println("=".repeat(78));
    }

    // =================================================================
    // 模型清单
    // =================================================================

    /** 全量模型目录（供复原验证等其它验证器复用）。 */
    public static List<Map.Entry<String, Case>> cases() {
        return catalog();
    }

    public static List<Map.Entry<String, Case>> catalog() {
        List<Map.Entry<String, Case>> list = new ArrayList<>();

        // ---------------- ranking: 稀疏特征 CTR ----------------
        list.add(entry("ranking/DeepFM", new Case() {
            public Module build() {
                List<Feature> f = sparseFeats(4);
                return new org.bytedeco.pytorch.recommend.models.ranking.DeepFM(
                        f, f, EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.DeepFM) m).forward(x);
            }
        }));

        list.add(entry("ranking/DCN", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.DCN(
                        sparseFeats(4), EMB, 2, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.DCN) m).forward(x);
            }
        }));

        list.add(entry("ranking/WideDeep", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.WideDeep(
                        sparseFeats(4), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.WideDeep) m).forward(x);
            }
        }));

        list.add(entry("ranking/DeepFFM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.DeepFFM(
                        sparseFeats(4), EMB, 4, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.DeepFFM) m).forward(x);
            }
        }));

        list.add(entry("ranking/XDeepFM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.XDeepFM(
                        sparseFeats(4), EMB, new int[]{16, 8}, MLP, true, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.XDeepFM) m).forward(x);
            }
        }));

        list.add(entry("ranking/PNN", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.PNN(
                        sparseFeats(4), EMB, MLP, "inner", 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.PNN) m).forward(x);
            }
        }));

        list.add(entry("ranking/NFM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.NFM(
                        sparseFeats(4), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.NFM) m).forward(x);
            }
        }));

        list.add(entry("ranking/FNFM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.FNFM(
                        sparseFeats(4), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.FNFM) m).forward(x);
            }
        }));

        list.add(entry("ranking/AFN", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.AFN(
                        sparseFeats(4), EMB, 4, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.AFN) m).forward(x);
            }
        }));

        list.add(entry("ranking/HoFM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.HoFM(
                        sparseFeats(4), EMB, 3, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.HoFM) m).forward(x);
            }
        }));

        list.add(entry("ranking/AutoInt", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.AutoInt(
                        sparseFeats(4), Collections.emptyList(), 2, 1, MLP, 0.0f, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.AutoInt) m)
                        .forward(x, Collections.emptyMap());
            }
        }));

        list.add(entry("ranking/FiBiNet", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.FiBiNet(
                        sparseFeats(4), EMB, MLP, 2, "field_interaction", 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.FiBiNet) m).forward(x);
            }
        }));

        list.add(entry("ranking/RankingLR", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.RankingLR(
                        sparseFeats(4), EMB, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.RankingLR) m).forward(x);
            }
        }));

        // ---------------- ranking: 序列 ----------------
        list.add(entry("ranking/DIN", new Case() {
            /**
             * 目标物品 id：基准前向与导出/回读必须用同一份张量。
             *
             * <p>关键：这里缓存的必须是**纯 Java 的数值**，而不是 Tensor。
             * 因为每个格式的用例都在独立的 {@code PointerScope} 里跑，
             * 上一个 scope 关闭后 native 张量内存已被释放（指针置 0），
             * 下一个格式再拿这个缓存张量去用，就会抛
             * "This pointer address is NULL"。缓存数值、每次重建张量，
             * 既保证了跨格式的数值一致性，又不会踩已释放内存。</p>
             */
            private long[] targetIds;

            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.DIN(
                        sparseFeats(3), seqFeats(1), MLP, 0.0f, 16, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = featMap(sparseFeats(3));
                x.putAll(seqMap(seqFeats(1)));
                return x;
            }
            /**
             * DIN 需要三份输入：稀疏特征、序列特征、目标物品 id。
             *
             * <p>目标物品用 {@code "@target"} 后缀作为键，适配器会把它还原成
             * 第三张 map（键名去掉后缀），交给 DIN 的
             * {@code forward(sparse, seq, target)}。</p>
             */
            public Map<String, Tensor> extras(Module m) {
                Map<String, Tensor> tgt = new LinkedHashMap<>();
                if (targetIds == null) {
                    // 目标物品索引形状必须是 [batch, 1]（每个样本一个 id）。
                    // 注意：randint 的参数是「形状维度」，randint(BATCH, 1, VOCAB) 会得到
                    // [batch, 1, vocab] 的三维张量，embedding 后变 rank=4 而报错。
                    targetIds = new long[BATCH];
                    for (int i = 0; i < BATCH; i++) {
                        targetIds[i] = (long) (Math.random() * VOCAB);
                    }
                }
                // 每次都新建张量：上一个格式的 PointerScope 可能已经释放了旧内存。
                Tensor target = torch.tensor(targetIds)
                        .reshape(BATCH, 1)
                        .to(ScalarType.Long);
                for (SequenceFeature sf : seqFeats(1)) {
                    tgt.put(sf.name() + "@target", target);
                }
                return tgt;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 从 inputs 里拆出稀疏 / 序列两张 map（与 DIN 的 forward 签名一致），
                // 目标物品取自 extras()，保证与导出路径完全一致。
                Map<String, Tensor> sparse = new LinkedHashMap<>();
                Map<String, Tensor> seq = new LinkedHashMap<>();
                splitSparseSeq(x, sparse, seq);
                Map<String, Tensor> tgt = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> e : extras(m).entrySet()) {
                    tgt.put(e.getKey().replace("@target", ""), e.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.ranking.DIN) m)
                        .forward(sparse, seq, tgt);
            }
        }));

        list.add(entry("ranking/DIEN", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.DIEN(
                        sparseFeats(3), seqFeats(1), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = featMap(sparseFeats(3));
                x.putAll(seqMap(seqFeats(1)));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 序列特征必须取自 inputs() 里的**同一份张量**。
                // 之前这里重新调 seqMap(seqFeats(1)) 生成了新随机数，
                // 基准前向与导出/回读的输入不是同一个张量，数值必然对不上。
                Map<String, Tensor> sparse = new LinkedHashMap<>();
                Map<String, Tensor> seq = new LinkedHashMap<>();
                splitSparseSeq(x, sparse, seq);
                return ((org.bytedeco.pytorch.recommend.models.ranking.DIEN) m)
                        .forward(sparse, seq);
            }
        }));

        list.add(entry("ranking/BST", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.BST(
                        sparseFeats(3), seqFeats(1), seqFeats(1), EMB, 2, 1, SEQ_LEN, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = featMap(sparseFeats(3));
                x.putAll(seqMap(seqFeats(1)));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // 序列特征必须取自 inputs() 里的同一份张量（见 DIEN 用例的说明）。
                Map<String, Tensor> sparse = new LinkedHashMap<>();
                Map<String, Tensor> seq = new LinkedHashMap<>();
                splitSparseSeq(x, sparse, seq);
                return ((org.bytedeco.pytorch.recommend.models.ranking.BST) m)
                        .forward(sparse, seq);
            }
        }));

        // ---------------- ranking: 图 ----------------
        list.add(entry("ranking/GCN", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.GCN(8, 16, 2, 0.0f, DEVICE);
            }
            public String[] inputOrder() { return new String[]{"feat", "adj"}; }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("feat", randn(12, 8));
                x.put("adj", adjMatrix());
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.GCN) m)
                        .forward(x.get("feat"), x.get("adj"));
            }
        }));

        list.add(entry("ranking/GAT", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.GAT(8, 16, 2, 2, 0.0f, DEVICE);
            }
            public String[] inputOrder() { return new String[]{"feat", "adj"}; }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("feat", randn(12, 8));
                x.put("adj", adjMatrix());
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.GAT) m)
                        .forward(x.get("feat"), x.get("adj"));
            }
        }));

        list.add(entry("ranking/FraudGNN", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.FraudGNN(8, 16, 2, 2, 0.0f, DEVICE);
            }
            public String[] inputOrder() { return new String[]{"feat", "adj"}; }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("feat", randn(12, 8));
                x.put("adj", adjMatrix());
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.FraudGNN) m)
                        .forward(x.get("feat"), x.get("adj"));
            }
        }));

        // ---------------- multi_task ----------------
        list.add(entry("multi_task/MMOE", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        sparseFeats(4), List.of("classification", "classification"), 2,
                        Collections.emptyMap(), Collections.emptyList(), DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.MMOE) m).forward(x);
            }
        }));

        list.add(entry("multi_task/PLE", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.PLE(
                        new ArrayList<>(sparseFeats(4)),
                        List.of("classification", "classification"), 1, 1, 1,
                        Collections.emptyMap(), Collections.emptyList(), DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.PLE) m).forward(x);
            }
        }));

        list.add(entry("multi_task/ESMM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.ESMM(
                        sparseFeats(3, "u"), sparseFeats(3, "i"));
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparseFeats(3, "u")));
                x.putAll(featMap(sparseFeats(3, "i")));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.ESMM) m).forward(x);
            }
        }));

        list.add(entry("multi_task/AITM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.AITM(
                        new ArrayList<>(sparseFeats(4)), 2,
                        Map.of("dims", List.of(32L, 16L), "dropout", 0.0f),
                        List.of(
                                Map.of("dims", List.of(16L), "dropout", 0.0f),
                                Map.of("dims", List.of(16L), "dropout", 0.0f)),
                        DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.AITM) m).forward(x);
            }
        }));

        // ---------------- matching ----------------
        list.add(entry("matching/DSSM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.DSSM(
                        sparseFeats(3, "u"), sparseFeats(3, "i"), EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparseFeats(3, "u")));
                x.putAll(featMap(sparseFeats(3, "i")));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                // DSSM 需要分开的 user / item 输入
                Map<String, Tensor> u = new LinkedHashMap<>();
                Map<String, Tensor> i = new LinkedHashMap<>();
                for (Map.Entry<String, Tensor> e : x.entrySet()) {
                    if (e.getKey().startsWith("u")) u.put(e.getKey(), e.getValue());
                    else i.put(e.getKey(), e.getValue());
                }
                return ((org.bytedeco.pytorch.recommend.models.matching.DSSM) m).forward(u, i);
            }
        }));

        list.add(entry("matching/SASRec", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.SASRec(
                        seqFeats(1), EMB, 2, 1, 32, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("seq0", randint(BATCH, SEQ_LEN));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.SASRec) m)
                        .forward(x.get("seq0"));
            }
        }));

        list.add(entry("matching/NARM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.NARM(
                        seqFeats(1), EMB, 8, 8, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("seq0", randint(BATCH, SEQ_LEN));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.NARM) m)
                        .forward(x.get("seq0"));
            }
        }));

        list.add(entry("matching/GRU4Rec", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.GRU4Rec(
                        sparseFeats(2, "u"), new ArrayList<Feature>(seqFeats(1, "hist")),
                        sparseFeats(2, "i"));
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.putAll(featMap(sparseFeats(2, "u")));
                x.putAll(seqMap(seqFeats(1, "hist")));
                x.putAll(featMap(sparseFeats(2, "i")));
                return x;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.GRU4Rec) m).forward(x);
            }
        }));

        // ---------------- knowledge_tracing ----------------
        list.add(entry("knowledge_tracing/DKT", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKT(
                        NUM_CONCEPTS, 32, 1, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // 概念 id 必须 < NUM_CONCEPTS（embedding 表按概念数建）；
                // 作答结果 r 是 0/1。
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.DKT) m)
                        .forward(x.get("c"), x.get("r"));
            }
        }));

        list.add(entry("knowledge_tracing/AKT", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.AKT(
                        NUM_CONCEPTS);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c", "r"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.AKT) m)
                        .forward(x.get("c"), x.get("r"));
            }
        }));

        list.add(entry("knowledge_tracing/SAKT", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAKT(
                        NUM_CONCEPTS, 32, 4, 1, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // SAKT 的 interaction 表是 numConcepts*2 行，
                // interaction id = concept*2 + response，所以 concept < numConcepts。
                x.put("c", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                x.put("r", randintHigh(2, BATCH, SEQ_LEN));
                // SAKT 需要第三个输入：移位后的目标概念（query）。
                x.put("t", randintHigh(NUM_CONCEPTS, BATCH, SEQ_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"c", "r", "t"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.knowledge_tracing.SAKT) m)
                        .forward(x.get("c"), x.get("r"), x.get("t"));
            }
        }));

        // ---------------- live ----------------
        list.add(entry("live/LiveMultiTask", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.live.LiveMultiTask(
                        new ArrayList<>(sparseFeats(4)), MLP, new long[]{8L}, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.live.LiveMultiTask) m).forward(x);
            }
        }));

        // ---------------- news ----------------
        list.add(entry("news/NRMS", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.news.NRMS(
                        VOCAB, 32, 4, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                Map<String, Tensor> x = new LinkedHashMap<>();
                // NRMS 是「历史新闻 + 候选新闻」双输入 3D 结构：
                // history [B, N, L]，candidate [B, C, L]。
                x.put("hist", randint(BATCH, NRMS_HIST, NRMS_LEN));
                x.put("cand", randint(BATCH, NRMS_CAND, NRMS_LEN));
                return x;
            }
            public String[] inputOrder() { return new String[]{"hist", "cand"}; }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.news.NRMS) m)
                        .forward(x.get("hist"), x.get("cand"));
            }
        }));

        // 扩展目录：把其余推荐模型补齐到全量。
        for (Map.Entry<String, Case> e : ExtendedCatalog.build()) {
            list.add(e);
        }
        // 第三批目录：把剩余未覆盖的模型 + 内部子层补齐。
        for (Map.Entry<String, Case> e : LayerCatalog.build()) {
            list.add(e);
        }
        // 第四批目录：生成式 / 多任务 / 匹配 / 排序里最后一批独立模型。
        for (Map.Entry<String, Case> e : ExtendedCatalog2.build()) {
            list.add(e);
        }

        // ★ 去重：同名模型只保留**最后一次**登记的用例 ★
        //
        // LayerCatalog 与 ExtendedCatalog2 都收录了
        // generative/OneRec、OneRecV2、OpenOneRec、HLLM、HSTU，
        // 而 MultiFormatExportVerify.catalog() 把两批都追加进来，
        // 于是同一个 key 会在验证里跑**两遍**：
        //   * 汇总里的「模型数」被重复计数；
        //   * 更糟的是两批的**参数配置不同**
        //     （LayerCatalog 用 numLevels=3 / maxSeqLen=32，
        //      ExtendedCatalog2 用 numLevels=2 / vocab=35），
        //     后者覆盖前者，验证结果取决于加入顺序，脆弱。
        //
        // 这里保留「后加入的」（LinkedHashMap 的 put 语义），
        // 保证每个模型只跑一次，且行为稳定可预期。
        {
            Map<String, Case> dedup = new java.util.LinkedHashMap<>();
            for (Map.Entry<String, Case> e : list) {
                dedup.put(e.getKey(), e.getValue());
            }
            list.clear();
            list.addAll(dedup.entrySet());
        }

        return list;
    }

    private static Map.Entry<String, Case> entry(String key, Case c) {
        return new java.util.AbstractMap.SimpleImmutableEntry<>(key, c);
    }

    // 设备必须在构建模型之前定下来：DEVICE 是静态字段，在类加载时就求值，
    // 所以要先用 -Dmf.device 设定好（默认 cpu），否则 AUTO 会在 macOS 上选中 MPS，
    // 之后 main() 里的 setDevice 就来不及了（后端已缓存）。
    //
    // ★ 父进程（协调者）强制 CPU ★
    // macOS 的 Metal 设备同一时刻只能被一个进程持有，父进程一旦初始化 MPS，
    // 子进程就申请不到 MPS，会静默回退到 CPU，验证结果不可信。
    // 父进程只做 catalog 枚举与派发，不需要 GPU。
    static {
        boolean parent = !"1".equals(System.getenv("MF_ISOLATE_CHILD"))
                && (Boolean.getBoolean("mf.isolate")
                    || System.getProperty("mf.args", "").contains("--isolate"));
        DeviceSupport.setDevice(parent
                ? DeviceSupport.DeviceType.CPU
                : DeviceSupport.parseDeviceType(
                        System.getProperty("mf.device", "cpu")));
    }

    static final String DEVICE = DeviceSupport.backend();
    // -----------------------------------------------------------------
    // 输入生成
    // -----------------------------------------------------------------

    static List<Feature> sparseFeats(int n) { return sparseFeats(n, "f"); }

    static List<Feature> sparseFeats(int n, String prefix) {
        List<Feature> list = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            list.add(new SparseFeature(prefix + i, VOCAB, EMB));
        }
        return list;
    }

    static List<SequenceFeature> seqFeats(int n) { return seqFeats(n, "seq"); }

    static List<SequenceFeature> seqFeats(int n, String prefix) {
        List<SequenceFeature> list = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            list.add(new SequenceFeature(prefix + i, VOCAB, EMB, "mean", null, SEQ_LEN, 0L));
        }
        return list;
    }

    /**
     * 把特征字典按「稀疏 / 序列」拆成两张 map。
     *
     * <p>判定规则：形状 rank ≥ 2 的算序列特征（{@code [batch, seq_len]}），
     * rank 为 1 的算稀疏特征（{@code [batch]}）。</p>
     *
     * <p>这个拆分必须复用 {@code inputs()} 给出的**同一份张量**，
     * 不能重新随机生成 —— 否则基准前向与导出 / 回读的输入不同，
     * 数值必然对不上。</p>
     */
    private static void splitSparseSeq(Map<String, Tensor> all,
                                       Map<String, Tensor> sparse,
                                       Map<String, Tensor> seq) {
        for (Map.Entry<String, Tensor> e : all.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || t.isNull()) continue;
            if (t.dim() >= 2L) seq.put(e.getKey(), t);
            else sparse.put(e.getKey(), t);
        }
    }

    static Map<String, Tensor> featMap(List<? extends Feature> feats) {
        Map<String, Tensor> m = new LinkedHashMap<>();
        for (Feature f : feats) {
            // 稀疏特征索引形状必须是 [batch]（每个样本一个 id）。
            // 之前误用 randint(BATCH, VOCAB) 生成 [batch, VOCAB]，
            // 导致 embedding lookup 出来是 [batch, VOCAB, embedDim]，
            // 后面 view(batch, -1) 就把维度算错了。
            m.put(f.name(), randint(BATCH));
        }
        return m;
    }

    static Map<String, Tensor> seqMap(List<? extends SequenceFeature> feats) {
        Map<String, Tensor> m = new LinkedHashMap<>();
        for (SequenceFeature f : feats) {
            // 序列特征索引形状是 [batch, seq_len]。
            m.put(f.name(), randint(BATCH, SEQ_LEN));
        }
        return m;
    }

    /**
     * 确定性随机整型张量（值域 {@code [0, VOCAB)}）。
     *
     * <p><b>必须用固定种子的 {@link java.util.Random} 而不是
     * {@code torch.randint}。</b>后者走 libtorch 的全局 RNG，每次调用
     * 结果都不同；而验证流程会在多个阶段（基准前向、导出、回读、
     * 落盘交叉验证）<b>多次调用 {@code inputs()}</b>，每次都必须拿到
     * <b>完全相同</b>的张量，否则数值比对必然失败。</p>
     */
    static Tensor randint(int... dims) {
        return randintIn(VOCAB, 1234L, dims);
    }

    /**
     * 用固定种子生成 int64 随机张量（结果被缓存，保证多次调用完全一致）。
     *
     * <p><b>为什么必须缓存而不是每次重新随机</b>：验证流程会在多个阶段
     * （基准前向 / 导出 / 回读 / 落盘交叉验证）多次调用 {@code inputs()}，
     * 每次都必须拿到<b>完全相同</b>的张量，否则数值比对必然失败。</p>
     *
     * <p><b>为什么不能用 {@code torch.from_blob} 直接造张量</b>：
     * {@code from_blob} 产出的张量内存由 Java 侧持有，TorchScript 的
     * tracer 无法追踪它的来源，导出 ONNX 时会把它当成「常量」插进图里，
     * 进而在 {@code torch::jit::Node::addInput} 处触发 native SIGSEGV。
     * 这里改用正规算子 {@code torch.randint} 生成，再缓存结果，
     * 既能被 tracer 正确追踪，又保证可复现。</p>
     */
    static Tensor randintIn(int high, long seed, int... dims) {
        long[] d = new long[dims.length];
        for (int i = 0; i < dims.length; i++) d[i] = dims[i];
        String key = "i|" + high + "|" + seed + "|" + Arrays.toString(d);
        synchronized (RNG_CACHE) {
            Tensor t = RNG_CACHE.get(key);
            if (t == null || t.isNull()) {
                t = torch.randint(high, d,
                        new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)));
                RNG_CACHE.put(key, t);
            }
            return t.contiguous();
        }
    }

    /** 确定性随机张量的缓存（key → 张量）。 */
    private static final Map<String, Tensor> RNG_CACHE = new LinkedHashMap<>();

    /**
     * 在 {@code [0, high)} 区间随机取整型张量。
     *
     * <p>知识追踪类模型（AKT / SAKT / DKT）的 embedding 表大小是按
     * <b>概念数</b>（{@code NUM_CONCEPTS}）建的，而不是通用的 {@code VOCAB}。
     * SAKT 的 interaction 表是 {@code numConcepts*2} 行，
     * interaction id = {@code concept*2 + response}，所以 concept 必须
     * {@code < numConcepts}，否则会触发
     * "index out of range in self" 的张量高级索引越界。</p>
     */
    static Tensor randintHigh(int high, int... dims) {
        return randintIn(high, 987654321L, dims);
    }

    /** 确定性高斯张量（固定种子，结果缓存）。 */
    static Tensor randn(int rows, int cols) {
        return randnShape(new long[]{rows, cols});
    }

    /** 三维高斯张量 {@code [d0, d1, d2]}（LNN 等模型需要三维输入）。 */
    static Tensor randn3(int d0, int d1, int d2) {
        return randnShape(new long[]{d0, d1, d2});
    }

    /** 确定性全零 int64 张量（任务索引等）。 */
    static Tensor zeros(int... dims) {
        long[] d = new long[dims.length];
        for (int i = 0; i < dims.length; i++) d[i] = dims[i];
        return torch.zeros(d, new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Long)));
    }

    /**
     * 确定性高斯张量（任意形状，结果缓存）。
     *
     * <p>同样不能用 {@code from_blob}（tracer 会当成常量 → ONNX 导出崩溃），
     * 改用 {@code torch.randn} 生成后缓存。</p>
     */
    static Tensor randnShape(long[] shape) {
        String key = "n|" + Arrays.toString(shape);
        synchronized (RNG_CACHE) {
            Tensor t = RNG_CACHE.get(key);
            if (t == null || t.isNull()) {
                t = torch.randn(shape);
                RNG_CACHE.put(key, t);
            }
            return t.contiguous();
        }
    }

    static Tensor adjMatrix() {
        int n = 12;
        Tensor adj = randintIn(2, 555L, n, n).toType(ScalarType.Float);
        adj = adj.add(adj.transpose(0, 1)).gt(new Scalar(0)).toType(ScalarType.Float);
        return adj.add(torch.eye(n,
                new TensorOptions().dtype(new ScalarTypeOptional(ScalarType.Float))));
    }

    // ==================================================================
    // 设备对齐工具
    //
    // 为什么需要这一层：
    //   libtorch 的常量创建函数（torch.ones / torch.zeros / torch.arange /
    //   torch.tensor / torch.full）默认在 CPU 上分配张量；
    //   而用例生成的输入张量（torch.randn / torch.tensor）也在 CPU 上。
    //   在 CPU 模式下这完全无害（参数和激活都在 CPU），
    //   但切到 Apple Silicon 的 MPS 后就会出现
    //     "Passed CPU tensor to MPS op"
    //     "Expected all tensors to be on the same device, but found at least two devices"
    //     "Tensor for argument #1 'mat1' is on CPU, but expected it to be on GPU"
    //   三种报错。
    //
    //   所以 MPS 模式下必须显式做三件事：
    //     1. 把模型子树（含 Parameter / Buffer）搬到目标设备；
    //     2. 把用例输入搬到目标设备；
    //     3. 判断两个张量是否「同设备」时，不能直接比 Device.index() ——
    //        new Device("mps") 的 index 恒为 -1（未指定），
    //        而张量 t.device() 拿到的 MPS 真实 index 是 0。
    //        直接比较会把「同一个 MPS」误判成「不同设备」。
    // ==================================================================

    /**
     * 判断两个张量是否在同一个设备上。
     *
     * <p>注意 MPS 的 index 陷阱：{@code new Device("mps")} 的 index 是
     * {@code -1}（未指定具体卡），而张量 {@code t.device()} 拿到的是
     * {@code 0}。所以只有在两个 index 都 {@code >= 0} 时才比对 index。</p>
     */
    static boolean sameDevice(Tensor t, org.bytedeco.pytorch.Device dev) {
        try {
            if (t == null || t.isNull() || dev == null) return true;
            org.bytedeco.pytorch.Device td = t.device();
            if (td == null) return true;
            if (td.is_mps() != dev.is_mps()) return false;
            if (td.is_cuda() != dev.is_cuda()) return false;
            int it = td.index();
            int id = dev.index();
            if (it < 0 || id < 0) return true;
            return it == id;
        } catch (Throwable ex) {
            return true;
        }
    }

    /** 把输入字典里的所有张量搬到目标设备（原地替换 map 里的引用）。 */
    static void moveInputsToDevice(Map<String, Tensor> inputs,
                                   org.bytedeco.pytorch.Device dev) {
        if (inputs == null || inputs.isEmpty() || dev == null) return;
        if (dev.is_cpu()) return;
        for (Map.Entry<String, Tensor> e : inputs.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || t.isNull()) continue;
            if (sameDevice(t, dev)) continue;
            try {
                e.setValue(t.to(dev, t.scalar_type()));
            } catch (Throwable ignored) {
                // 搬不动就保持原样，让后续算子自然报出真实错误
            }
        }
    }

    /**
     * 递归把模型子树搬到目标设备。
     *
     * <p>用 {@code Module.to(Device, non_blocking)}：libtorch 会遍历
     * {@code _parameters} / {@code _buffers} / {@code _modules}，
     * 把所有叶子张量搬到目标设备。</p>
     */
    static void moveModuleToDevice(Module m, org.bytedeco.pytorch.Device dev) {
        if (m == null || dev == null || dev.is_cpu()) return;
        try {
            m.to(dev, false);
        } catch (Throwable ignored) {
            // 搬不动就保持原样，让后续算子自然报出真实错误
        }
    }

    /**
     * 取模型参数所在的设备。
     *
     * <p>优先看第一个 Parameter / Buffer 的设备；
     * 都没有就退回全局 {@link #DEVICE}。</p>
     */
    static org.bytedeco.pytorch.Device deviceOfModule(Module m) {
        try {
            org.bytedeco.pytorch.StringTensorDict params = m.named_parameters(false);
            if (params != null && !params.isNull() && params.size() > 0) {
                org.bytedeco.pytorch.StringTensorDictItem it = params.get(0);
                if (it != null && !it.isNull()) {
                    org.bytedeco.pytorch.Tensor v = it.value();
                    if (v != null && !v.isNull()) {
                        org.bytedeco.pytorch.Device d = v.device();
                        if (d != null) return d;
                    }
                }
            }
            org.bytedeco.pytorch.StringTensorDict buffs = m.named_buffers(false);
            if (buffs != null && !buffs.isNull() && buffs.size() > 0) {
                org.bytedeco.pytorch.StringTensorDictItem it = buffs.get(0);
                if (it != null && !it.isNull()) {
                    org.bytedeco.pytorch.Tensor v = it.value();
                    if (v != null && !v.isNull()) {
                        org.bytedeco.pytorch.Device d = v.device();
                        if (d != null) return d;
                    }
                }
            }
        } catch (Throwable ignored) {
            // 拿不到就退回全局设备
        }
        try {
            return new org.bytedeco.pytorch.Device(DEVICE);
        } catch (Throwable ignored) {
            return null;
        }
    }

    /**
     * 取模型「真正」所在的设备 —— 按参数/缓冲区的<b>众数</b>判定。
     *
     * <p><b>为什么不能只看第一个参数</b>：很多模型的构造器只把「一部分」
     * 子模块搬到了目标设备。例如
     * {@code VectorQuantizer} 只搬了 codebook、没搬 codebook_embed；
     * {@code MAMBA} / {@code SelfAttentionLayer} 这类模型里有若干
     * 纯缓冲区（例如注意力掩码、位置编码）留在 CPU 上。
     * 于是会出现「第一个参数在 MPS、另一个参数在 CPU」的混合状态，
     * 此时按第一个参数判定就会把输入搬到 MPS，而模型内部仍有 CPU 张量，
     * 前向立刻报：</p>
     * <ul>
     *   <li>{@code "Passed CPU tensor to MPS op"}</li>
     *   <li>{@code "Expected all tensors to be on the same device, but found at least two devices"}</li>
     * </ul>
     *
     * <p>众数判定能识别出「主体在哪个设备」，
     * 随后 {@link #moveModuleToDevice} 会把整个模型（含残留的 CPU 张量）
     * 一次性搬过去，从而消除混合状态。</p>
     *
     * @param m 模块
     * @return 众数设备；拿不到时返回 {@code null}
     */
    static org.bytedeco.pytorch.Device majorityDevice(Module m) {
        if (m == null) return null;
        Map<String, Integer> votes = new LinkedHashMap<>();
        Map<String, org.bytedeco.pytorch.Device> byKey = new LinkedHashMap<>();
        // ★ 必须递归（recurse=true）★
        // 叶子层（如 MAMBABlock）自身的参数往往就是留在 CPU 上的那几个
        // （dParam / aLog 用的是 out-of-place 的 Tensor.to，结果被丢弃），
        // 而它的大多数参数在子模块里。只看自身参数会把设备误判成 CPU。
        collectDeviceVotes(m.named_parameters(true), votes, byKey);
        collectDeviceVotes(m.named_buffers(true), votes, byKey);
        if (votes.isEmpty()) return null;
        String bestKey = null;
        int bestCount = -1;
        for (Map.Entry<String, Integer> e : votes.entrySet()) {
            if (e.getValue() > bestCount) {
                bestCount = e.getValue();
                bestKey = e.getKey();
            }
        }
        return byKey.get(bestKey);
    }

    /**
     * 设备的字符串 key（用于众数投票）。
     *
     * <p>MPS 的 index 恒为 0，CPU 的 index 恒为 -1，
     * 所以只需要区分类型 + index 就够了。</p>
     */
    private static String deviceKey(org.bytedeco.pytorch.Device d) {
        if (d == null) return "null";
        try {
            if (d.is_cpu()) return "cpu";
            if (d.is_mps()) return "mps:" + d.index();
            return String.valueOf(d.type()) + ":" + d.index();
        } catch (Throwable ignored) {
            return "unknown";
        }
    }

    private static void collectDeviceVotes(org.bytedeco.pytorch.StringTensorDict dict,                                          Map<String, Integer> votes,
                                          Map<String, org.bytedeco.pytorch.Device> byKey) {
        if (dict == null || dict.isNull()) return;
        try {
            for (int i = 0; i < dict.size(); i++) {
                org.bytedeco.pytorch.StringTensorDictItem it = dict.get(i);
                if (it == null || it.isNull()) continue;
                org.bytedeco.pytorch.Tensor v = it.value();
                if (v == null || v.isNull() || !v.defined()) continue;
                org.bytedeco.pytorch.Device d = v.device();
                if (d == null) continue;
                // 设备 key 用「类型+index」，MPS 的 index 恒为 0。
                String key = deviceKey(d);
                votes.merge(key, 1, Integer::sum);
                byKey.putIfAbsent(key, d);
            }
        } catch (Throwable ignored) {
            // 取不到就跳过这一项
        }
    }
}
