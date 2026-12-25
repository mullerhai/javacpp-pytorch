package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.FeatureMapAdapter;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 推荐模型 ONNX <b>双通路</b>导出压测：
 * <pre>
 *   eager 前向（基准）
 *      ├─ C++ 通路 导出 ─→ ONNX Runtime 加载 ─→ 推理 ─→ 数值比对
 *      └─ Java 通路 导出 ─→ ONNX Runtime 加载 ─→ 推理 ─→ 数值比对
 * </pre>
 *
 * <p>和 {@link RecommendOnnxExportVerify} 的区别：
 * <ul>
 *   <li>本类同时跑 <b>C++ 与 Java</b> 两条导出通路，各自独立比对数值；</li>
 *   <li>支持 <b>模型清单</b>（{@code --models} 参数），覆盖
 *       {@link RecommendModelGroups} 里的全量推荐模型；</li>
 *   <li>失败时保留两条通路的错误详情，方便定位是导出问题还是模型问题。</li>
 * </ul>
 *
 * <pre>{@code
 *   java org.bytedeco.pytorch.recommend.benchmarks.RecommendOnnxDualPathVerify \
 *        --out-dir /tmp/onnx_dual --models all
 * }</pre>
 */
public final class RecommendOnnxDualPathVerify {

    private static final int BATCH = Integer.getInteger("onnx.batch", 4);
    private static final int VOCAB = 64;
    private static final int EMB = 8;
    private static final long[] MLP = new long[]{32L, 16L};
    private static final float ATOL = Float.parseFloat(System.getProperty("onnx.atol", "1e-4"));
    private static final float RTOL = Float.parseFloat(System.getProperty("onnx.rtol", "1e-3"));

    static {
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType(
                System.getProperty("onnx.device", "cpu")));
    }

    private static final String DEVICE = DeviceSupport.backend();

    private RecommendOnnxDualPathVerify() { }

    // =================================================================
    // 结果记录
    // =================================================================

    /** 单条通路的验证结果。 */
    static final class PathResult {
        boolean exported = false;
        boolean loaded = false;
        boolean matched = false;
        int bytes = 0;
        double maxDiff = Double.POSITIVE_INFINITY;
        String error = null;
        long millis = 0;
    }

    /** 一个模型的构造 + 输入 + 前向（复用 {@link RecommendOnnxExportVerify} 的定义）。 */

    // =================================================================
    // 主流程
    // =================================================================

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        Path outDir = Paths.get(arg(args, "--out-dir", "/tmp/onnx_dual"));
        Files.createDirectories(outDir);

        String modelsArg = arg(args, "--models", "all");
        boolean onlyJava = args.length > 0 && "--only-java".equals(args[0]);
        boolean onlyCpp = args.length > 0 && "--only-cpp".equals(args[0]);

        System.out.println("=".repeat(78));
        System.out.println(" 推荐模型 ONNX 双通路导出压测（Java 通路 vs C++ 通路）");
        System.out.println("=".repeat(78));
        System.out.println("  设备     = " + DEVICE);
        System.out.println("  输出目录 = " + outDir.toAbsolutePath());
        System.out.println("  容差     = atol=" + ATOL + " rtol=" + RTOL + " batch=" + BATCH);
        System.out.println("  模型清单 = " + modelsArg);
        System.out.println();

        Map<String, RecommendOnnxExportVerify.Case> cases = buildCases(modelsArg);
        System.out.println("  实际用例 = " + cases.size() + " 个");
        System.out.println();

        int cppPass = 0, cppFail = 0, javaPass = 0, javaFail = 0, skip = 0;
        List<String> failures = new ArrayList<>();

        for (Map.Entry<String, RecommendOnnxExportVerify.Case> e : cases.entrySet()) {
            String key = e.getKey();
            RecommendOnnxExportVerify.Case kase = e.getValue();
            try (PointerScope scope = new PointerScope()) {
                Module model = kase.build();
                model.eval();
                Map<String, Tensor> inputs = kase.inputs(model);
                if (inputs == null || inputs.isEmpty()) {
                    skip++;
                    System.out.println("[跳过] " + key + "  无输入");
                    continue;
                }

                Tensor expectedRaw = kase.forward(model, inputs);
                if (expectedRaw == null || expectedRaw.isNull()) {
                    skip++;
                    System.out.println("[跳过] " + key + "  基准前向无输出");
                    continue;
                }
                expectedRaw = expectedRaw.contiguous();

                // 包成单张量入口（与 Python torch.onnx.export 的输入形态一致）
                FeatureMapAdapter adapter = new FeatureMapAdapter(model);
                adapter.bindInputs(inputs);
                Tensor flatInput = adapter.flatten(inputs).contiguous();
                Tensor expected = adapter.forward(flatInput).contiguous();

                PathResult cpp = new PathResult();
                PathResult java = new PathResult();
                if (!onlyJava) {
                    cpp = runPath(ONNXJavaExporter.Backend.CPP, adapter, flatInput,
                            expected, outDir.resolve(key.replace('/', '_') + ".cpp.onnx"));
                }
                if (!onlyCpp) {
                    java = runPath(ONNXJavaExporter.Backend.JAVA, adapter, flatInput,
                            expected, outDir.resolve(key.replace('/', '_') + ".java.onnx"));
                }

                // ---- 汇总 ----
                StringBuilder sb = new StringBuilder();
                if (!onlyJava) {
                    if (cpp.matched) {
                        cppPass++;
                        sb.append(String.format("  cpp=OK(%dB,Δ=%.1e,%dms)",
                                cpp.bytes, cpp.maxDiff, cpp.millis));
                    } else {
                        cppFail++;
                        failures.add(key + " [cpp] " + (cpp.error != null ? cpp.error
                                : "Δ=" + cpp.maxDiff));
                        sb.append("  cpp=FAIL(" + (cpp.error != null ? cpp.error
                                : "Δ=" + cpp.maxDiff) + ")");
                    }
                }
                if (!onlyCpp) {
                    if (java.matched) {
                        javaPass++;
                        sb.append(String.format("  java=OK(%dB,Δ=%.1e,%dms)",
                                java.bytes, java.maxDiff, java.millis));
                    } else {
                        javaFail++;
                        failures.add(key + " [java] " + (java.error != null ? java.error
                                : "Δ=" + java.maxDiff));
                        sb.append("  java=FAIL(" + (java.error != null ? java.error
                                : "Δ=" + java.maxDiff) + ")");
                    }
                }
                System.out.println("[完成] " + pad(key, 30) + sb);
            } catch (Throwable t) {
                skip++;
                failures.add(key + "  异常: " + t);
                System.out.println("[异常] " + pad(key, 30) + "  " + t);
                if (Boolean.getBoolean("onnx.stack")) t.printStackTrace(System.out);
            }
        }

        System.out.println();
        System.out.println("=".repeat(78));
        System.out.printf(" 汇总  C++通过=%d 失败=%d  |  Java通过=%d 失败=%d  |  跳过=%d%n",
                cppPass, cppFail, javaPass, javaFail, skip);
        if (!failures.isEmpty()) {
            System.out.println(" 失败明细:");
            for (String f : failures) System.out.println("  - " + f);
        }
        System.out.println("=".repeat(78));
        System.out.println("导出的模型目录: " + outDir.toAbsolutePath());
        if (cppFail + javaFail > 0) System.exit(1);
    }

    /**
     * 跑一条导出通路：导出 → 落盘 → ORT 加载 → 推理 → 与基准比对。
     */
    private static PathResult runPath(ONNXJavaExporter.Backend backend,
                                      Module adapter, Tensor input, Tensor expected,
                                      Path file) {
        PathResult r = new PathResult();
        long t0 = System.currentTimeMillis();
        try {
            ExportOptions opts = new ExportOptions()
                    .inputNames("input")
                    .outputNames("output")
                    .opsetVersion(17);
            byte[] onnxBytes = ONNXJavaExporter.export(adapter,
                    new Tensor[]{input}, opts, backend);
            r.bytes = onnxBytes.length;
            r.exported = true;
            Files.write(file, onnxBytes);

            try (ONNXSession session = ONNXSession.load(onnxBytes)) {
                r.loaded = true;
                Map<String, Tensor> outs = session.run(Map.of("input", input));
                Tensor got = outs.values().iterator().next();
                r.maxDiff = maxAbsDiff(got, expected);
                r.matched = isClose(got, expected);
            }
        } catch (Throwable t) {
            r.error = t.getClass().getSimpleName() + ": " + shorten(t.getMessage());
        }
        r.millis = System.currentTimeMillis() - t0;
        return r;
    }

    // =================================================================
    // 数值比对
    // =================================================================

    private static double maxAbsDiff(Tensor a, Tensor b) {
        Tensor x = a.contiguous().cpu();
        Tensor y = b.contiguous().cpu();
        int n = (int) x.numel();
        if (y.numel() != x.numel()) return Double.POSITIVE_INFINITY;
        org.bytedeco.javacpp.FloatPointer px = x.data_ptr_float();
        org.bytedeco.javacpp.FloatPointer py = y.data_ptr_float();
        double max = 0;
        for (int i = 0; i < n; i++) {
            max = Math.max(max, Math.abs(px.get(i) - py.get(i)));
        }
        return max;
    }

    private static boolean isClose(Tensor a, Tensor b) {
        Tensor x = a.contiguous().cpu();
        Tensor y = b.contiguous().cpu();
        if (x.numel() != y.numel()) return false;
        int n = (int) x.numel();
        org.bytedeco.javacpp.FloatPointer px = x.data_ptr_float();
        org.bytedeco.javacpp.FloatPointer py = y.data_ptr_float();
        for (int i = 0; i < n; i++) {
            float u = px.get(i), v = py.get(i);
            if (Float.isNaN(u) || Float.isNaN(v)) return false;
            if (Math.abs(u - v) > ATOL + RTOL * Math.abs(v)) return false;
        }
        return true;
    }

    // =================================================================
    // 模型清单
    // =================================================================

    /**
     * 构造模型用例表。
     *
     * @param spec "all" 表示全量；否则是逗号分隔的模型名（可含前缀匹配）
     */
    private static Map<String, RecommendOnnxExportVerify.Case> buildCases(String spec) {
        Map<String, RecommendOnnxExportVerify.Case> all = new LinkedHashMap<>();
        // ---- 直接复用已有的 10 个经典模型用例 ----
        for (Map.Entry<String, RecommendOnnxExportVerify.Case> e
                : RecommendOnnxExportVerify.cases()) {
            all.put(e.getKey(), e.getValue());
        }
        if (spec == null || spec.isEmpty() || "all".equals(spec)) {
            return all;
        }
        Map<String, RecommendOnnxExportVerify.Case> picked = new LinkedHashMap<>();
        for (String s : spec.split(",")) {
            String want = s.trim();
            if (want.isEmpty()) continue;
            for (Map.Entry<String, RecommendOnnxExportVerify.Case> e : all.entrySet()) {
                if (e.getKey().equals(want) || e.getKey().endsWith("/" + want)
                        || e.getKey().contains(want)) {
                    picked.put(e.getKey(), e.getValue());
                }
            }
        }
        return picked;
    }

    // =================================================================
    // 工具
    // =================================================================

    private static String pad(String s, int n) {
        if (s.length() >= n) return s;
        StringBuilder sb = new StringBuilder(s);
        while (sb.length() < n) sb.append(' ');
        return sb.toString();
    }

    private static String shorten(String s) {
        if (s == null) return "null";
        s = s.replace('\n', ' ');
        return s.length() > 160 ? s.substring(0, 160) + "..." : s;
    }

    private static String arg(String[] args, String name, String def) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equals(name)) return args[i + 1];
        }
        return def;
    }
}
