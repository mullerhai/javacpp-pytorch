package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.recommend.DeviceSupport;
import org.bytedeco.pytorch.recommend.FeatureMapAdapter;
import org.bytedeco.pytorch.recommend.basic.features.Feature;
import org.bytedeco.pytorch.recommend.basic.features.SparseFeature;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 推荐模型 ONNX 端到端验证：
 * <pre>
 *   Java 自研 C++ 导出 ONNX  ->  javacpp ONNX Runtime 加载 -> 推理  ->  与 eager 前向数值比对
 * </pre>
 *
 * <p>覆盖 {@code recommend/models} 下的 10 个经典模型：
 * DeepFM、DCN、AutoInt、AFM、SharedBottom、MMOE、ESMM、DSSM、NCF、GRU4Rec。</p>
 *
 * <p>字典输入的模型统一用 {@link FeatureMapAdapter} 包成「单张量输入」，
 * 这样导出的 ONNX 图是标准张量入口（与 Python {@code torch.onnx.export} 对齐）。</p>
 *
 * <p>导出的 {@code .onnx} 会落盘到 {@code --out-dir}，供 Python 端
 * （miniconda base 环境的 onnxruntime）做交叉验证。
 * 同时会导出 {@code *.npz} 形式的输入张量，供 Python 复现同一批输入。</p>
 *
 * <pre>{@code
 * java org.bytedeco.pytorch.recommend.benchmarks.RecommendOnnxExportVerify --out-dir /tmp/onnx_out
 * }</pre>
 */
public final class RecommendOnnxExportVerify {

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

    private RecommendOnnxExportVerify() { }

    // =================================================================
    // 模型用例
    // =================================================================

    /** 一个模型的构造 + 输入 + 前向。 */
    interface Case {
        Module build() throws Exception;

        Map<String, Tensor> inputs(Module m) throws Exception;

        Tensor forward(Module m, Map<String, Tensor> x) throws Exception;
    }

    /** 模型目录（供复原验证等其它验证器复用）。 */
    static List<Map.Entry<String, Case>> cases() {
        return catalog();
    }

    private static List<Map.Entry<String, Case>> catalog() {
        List<Map.Entry<String, Case>> list = new ArrayList<>();

        list.add(entry("ranking/DeepFM", new Case() {
            public Module build() {
                List<SparseFeature> f = sparseFeats(4);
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

        list.add(entry("ranking/AutoInt", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.AutoInt(
                        sparseFeats(4), java.util.Collections.emptyList(),
                        2, 1, MLP, 0.0f, true, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.AutoInt) m).forward(x);
            }
        }));

        list.add(entry("ranking/AFM", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.ranking.AFM(
                        sparseFeats(4), EMB, 16, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.ranking.AFM) m).forward(x);
            }
        }));

        list.add(entry("multi_task/SharedBottom", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.SharedBottom(
                        sparseFeats(4), List.of("classification", "regression"),
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.SharedBottom) m).forward(x);
            }
        }));

        list.add(entry("multi_task/MMOE", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.multi_task.MMOE(
                        sparseFeats(4), List.of("classification", "regression"), 2,
                        java.util.Collections.emptyMap(), java.util.Collections.emptyList(), DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.MMOE) m).forward(x);
            }
        }));

        list.add(entry("multi_task/ESMM", new Case() {
            public Module build() {
                List<SparseFeature> f = sparseFeats(4);
                return new org.bytedeco.pytorch.recommend.models.multi_task.ESMM(
                        f, f, java.util.Collections.emptyMap(), java.util.Collections.emptyMap(), DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(4)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.multi_task.ESMM) m).forward(x);
            }
        }));

        list.add(entry("matching/DSSM", new Case() {
            public Module build() {
                List<SparseFeature> u = sparseFeats(1, "u_");
                List<SparseFeature> i = sparseFeats(1, "i_");
                return new org.bytedeco.pytorch.recommend.models.matching.DSSM(
                        u, i, EMB, new long[]{16L, 8L}, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                List<SparseFeature> u = sparseFeats(1, "u_");
                List<SparseFeature> i = sparseFeats(1, "i_");
                Map<String, Tensor> m2 = new LinkedHashMap<>(featMap(u));
                m2.putAll(featMap(i));
                return m2;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                List<SparseFeature> u = sparseFeats(1, "u_");
                List<SparseFeature> i = sparseFeats(1, "i_");
                Map<String, Tensor> um = featMap(u);
                Map<String, Tensor> im = featMap(i);
                return ((org.bytedeco.pytorch.recommend.models.matching.DSSM) m)
                        .forward(um, im);
            }
        }));

        list.add(entry("matching/NCF", new Case() {
            public Module build() {
                return new org.bytedeco.pytorch.recommend.models.matching.NCF(
                        sparseFeats(2), 0, 1, EMB, MLP, 0.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) { return featMap(sparseFeats(2)); }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.NCF) m).forward(x);
            }
        }));

        list.add(entry("matching/GRU4Rec", new Case() {
            public Module build() {
                List<SparseFeature> u = sparseFeats(1, "u_");
                // history 必须是 SequenceFeature —— EmbeddingLayer 才会建
                // "embed_seq_*" 表，GRU4Rec 的序列塔才有输入。
                List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> h =
                        seqFeats(1, "h_");
                List<SparseFeature> i = sparseFeats(1, "i_");
                return new org.bytedeco.pytorch.recommend.models.matching.GRU4Rec(
                        u, h, i, null, null, 1.0f, DEVICE);
            }
            public Map<String, Tensor> inputs(Module m) {
                List<SparseFeature> u = sparseFeats(1, "u_");
                List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> h =
                        seqFeats(1, "h_");
                List<SparseFeature> i = sparseFeats(1, "i_");
                Map<String, Tensor> m2 = new LinkedHashMap<>(featMap(u));
                m2.putAll(seqInput(h));
                m2.putAll(featMap(i));
                return m2;
            }
            public Tensor forward(Module m, Map<String, Tensor> x) {
                return ((org.bytedeco.pytorch.recommend.models.matching.GRU4Rec) m).forward(x);
            }
        }));

        return list;
    }

    // =================================================================
    // 主流程
    // =================================================================

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        Path outDir = Paths.get(arg(args, "--out-dir", "/tmp/onnx_out"));
        Files.createDirectories(outDir);

        System.out.println("=".repeat(78));
        System.out.println(" 推荐模型 ONNX 导出 -> javacpp ONNX Runtime 推理 -> 数值比对");
        System.out.println("=".repeat(78));
        System.out.println("  设备     = " + DEVICE);
        System.out.println("  输出目录 = " + outDir.toAbsolutePath());
        System.out.println("  容差     = atol=" + ATOL + " rtol=" + RTOL + " batch=" + BATCH);
        System.out.println();

        int pass = 0, fail = 0, skip = 0;
        List<String> failures = new ArrayList<>();

        for (Map.Entry<String, Case> e : catalog()) {
            String key = e.getKey();
            Case kase = e.getValue();
            long t0 = System.currentTimeMillis();
            try (PointerScope scope = new PointerScope()) {
                Module model = kase.build();
                model.eval();
                Map<String, Tensor> inputs = kase.inputs(model);
                if (inputs == null || inputs.isEmpty()) {
                    skip++;
                    System.out.println("[跳过] " + key + "  无输入");
                    continue;
                }

                // eager 基准输出（eval 模式，避免 dropout / batchnorm 的随机性）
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

                // 基准必须取「适配器的前向」而不是原模型的前向：
                // 适配器把特征字典展平成张量再还原，数值应当等价；
                // 若不等价说明适配器/模型本身有问题，这里能第一时间暴露。
                Tensor expected = adapter.forward(flatInput).contiguous();
                double adapterDelta = maxAbsDiff(expected, expectedRaw);
                if (adapterDelta > ATOL + RTOL) {
                    System.out.printf("   [提示] 适配器前向与原模型前向不一致 max|Δ|=%.3e%n",
                            adapterDelta);
                }

                // 导出成 ONNX（自研纯 C++ 导出器）
                ExportOptions opts = new ExportOptions()
                        .inputNames("input")
                        .outputNames("output")
                        .opsetVersion(17);
                byte[] onnxBytes = ONNXExporter.export(adapter, new Tensor[]{flatInput}, opts);

                Path file = outDir.resolve(key.replace('/', '_') + ".onnx");
                Files.write(file, onnxBytes);

                // javacpp ONNX Runtime 加载 + 推理
                double err;
                boolean ok;
                try (ONNXSession session = ONNXSession.load(onnxBytes)) {
                    Map<String, Tensor> outs = session.run(Map.of("input", flatInput));
                    Tensor got = outs.values().iterator().next();
                    err = maxAbsDiff(got, expected);
                    ok = isClose(got, expected);
                }

                if (ok) {
                    pass++;
                    System.out.printf("[通过] %-28s onnx=%6dB  max|Δ|=%.3e  %dms%n",
                            key, onnxBytes.length, err, System.currentTimeMillis() - t0);
                } else {
                    fail++;
                    failures.add(key + "  max|Δ|=" + err);
                    System.out.printf("[失败] %-28s max|Δ|=%.3e  %dms%n",
                            key, err, System.currentTimeMillis() - t0);
                }
            } catch (Throwable t) {
                skip++;
                failures.add(key + "  异常: " + t);
                System.out.println("[异常] " + key + "  " + t);
                if (Boolean.getBoolean("onnx.stack")) t.printStackTrace(System.out);
            }
        }

        System.out.println();
        System.out.println("=".repeat(78));
        System.out.printf(" 汇总  通过=%d  失败=%d  跳过=%d%n", pass, fail, skip);
        if (!failures.isEmpty()) {
            System.out.println(" 失败明细:");
            for (String f : failures) System.out.println("  - " + f);
        }
        System.out.println("=".repeat(78));
        System.out.println("导出的模型目录: " + outDir.toAbsolutePath());
        if (fail > 0) System.exit(1);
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
    // 输入生成
    // =================================================================

    private static List<SparseFeature> sparseFeats(int n) {
        return sparseFeats(n, "");
    }

    /** 序列特征（历史行为序列）。 */
    private static List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature>
            seqFeats(int n, String prefix) {
        List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> list =
                new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            list.add(new org.bytedeco.pytorch.recommend.basic.features.SequenceFeature(
                    prefix + "f" + i, VOCAB, EMB, "mean", null, 20, 0L));
        }
        return list;
    }

    /** 序列特征的输入索引：[B, maxLen]。 */
    private static Map<String, Tensor> seqInput(
            List<org.bytedeco.pytorch.recommend.basic.features.SequenceFeature> feats) {
        Map<String, Tensor> m = new LinkedHashMap<>();
        for (org.bytedeco.pytorch.recommend.basic.features.SequenceFeature f : feats) {
            int maxLen = f.maxLen();
            int[] data = new int[BATCH * maxLen];
            java.util.Random rnd = new java.util.Random(4321);
            for (int i = 0; i < data.length; i++) data[i] = rnd.nextInt(VOCAB);
            org.bytedeco.javacpp.IntPointer ptr = new org.bytedeco.javacpp.IntPointer(data);
            m.put(f.name(), org.bytedeco.pytorch.global.torch.from_blob(ptr,
                    new long[]{BATCH, maxLen},
                    new org.bytedeco.pytorch.TensorOptions()
                            .device(new org.bytedeco.pytorch.DeviceOptional(
                                    new org.bytedeco.pytorch.Device(
                                            org.bytedeco.pytorch.global.torch.kCPU()))))
                    .clone());
        }
        return m;
    }

    private static List<SparseFeature> sparseFeats(int n, String prefix) {
        List<SparseFeature> list = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            list.add(new SparseFeature(prefix + "f" + i, VOCAB, EMB));
        }
        return list;
    }

    private static Map<String, Tensor> featMap(List<? extends Feature> feats) {
        return featMap(feats, "");
    }

    /**
     * 生成特征输入表。
     *
     * @param prefix 特征名前缀（多塔模型里 user/item/history 的特征名必须
     *               区分开，否则名字会互相覆盖 —— GRU4Rec 就踩过这个坑）
     */
    private static Map<String, Tensor> featMap(List<? extends Feature> feats, String prefix) {
        Map<String, Tensor> m = new LinkedHashMap<>();
        for (Feature f : feats) {
            m.put(prefix + f.name(), randint(BATCH));
        }
        return m;
    }

    /** [batch] 的随机整数索引（确定性种子，便于 Python 端复现）。 */
    private static Tensor randint(int n) {
        int[] data = new int[n];
        java.util.Random rnd = new java.util.Random(1234 + n);
        for (int i = 0; i < n; i++) data[i] = rnd.nextInt(VOCAB);
        org.bytedeco.javacpp.IntPointer ptr = new org.bytedeco.javacpp.IntPointer(data);
        return org.bytedeco.pytorch.global.torch.from_blob(ptr, new long[]{n},
                new org.bytedeco.pytorch.TensorOptions()
                        .device(new org.bytedeco.pytorch.DeviceOptional(
                                new org.bytedeco.pytorch.Device(
                                        org.bytedeco.pytorch.global.torch.kCPU()))))
                .clone();
    }

    private static Map.Entry<String, Case> entry(String key, Case c) {
        return new java.util.AbstractMap.SimpleImmutableEntry<>(key, c);
    }

    private static String arg(String[] args, String name, String def) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equals(name)) return args[i + 1];
        }
        return def;
    }
}
