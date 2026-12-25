package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.export.HfModelConfig;
import org.bytedeco.pytorch.export.ModelStructureReconstructor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.recommend.DeviceSupport;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * <b>模型结构复原验证</b>：从 config.json + safetensors 复原模型，
 * 零拷贝灌权重，然后与原模型逐位比对推理结果。
 *
 * <pre>{@code
 * java org.bytedeco.pytorch.recommend.benchmarks.RecommendReconstructVerify --out-dir /tmp/recon_out
 * }</pre>
 */
public final class RecommendReconstructVerify {

    private static final float ATOL = Float.parseFloat(System.getProperty("recon.atol", "1e-5"));
    private static final float RTOL = Float.parseFloat(System.getProperty("recon.rtol", "1e-4"));

    static {
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType(
                System.getProperty("recon.device", "cpu")));
    }

    private RecommendReconstructVerify() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        Path outDir = Paths.get(arg(args, "--out-dir", "/tmp/recon_out"));
        Files.createDirectories(outDir);

        System.out.println("=".repeat(86));
        System.out.println(" 模型结构复原验证：config.json + safetensors -> Module -> 零拷贝灌权重 -> 推理比对");
        System.out.println("=".repeat(86));
        System.out.println("  设备     = " + DeviceSupport.backend());
        System.out.println("  输出目录 = " + outDir.toAbsolutePath());
        System.out.println("  容差     = atol=" + ATOL + " rtol=" + RTOL);
        System.out.println();

        int pass = 0, fail = 0, skip = 0;
        List<String> failures = new ArrayList<>();
        List<String> log = new ArrayList<>();

        // 复用 ONNX 验证的模型目录
        for (Map.Entry<String, RecommendOnnxExportVerify.Case> e : catalog()) {
            String key = e.getKey();
            long t0 = System.currentTimeMillis();
            try (PointerScope scope = new PointerScope()) {
                Module model = e.getValue().build();
                model.eval();
                Map<String, Tensor> inputs = e.getValue().inputs(model);
                if (inputs == null || inputs.isEmpty()) {
                    skip++;
                    System.out.println("[跳过] " + key + "  无输入");
                    continue;
                }

                // ---- 基准输出 ----
                Tensor expected = e.getValue().forward(model, inputs);
                if (expected == null) {
                    skip++;
                    System.out.println("[跳过] " + key + "  无输出");
                    continue;
                }

                // ---- 导出 config.json + safetensors ----
                File dir = outDir.resolve(key.replace('/', '_')).toFile();
                HfModelConfig.export(model, dir, "recommend", "RecommendModel", null, 0L, null, null);

                // ---- 复原 ----
                Module recon = ModelStructureReconstructor.reconstruct(dir);
                ModelStructureReconstructor.Report rep = ModelStructureReconstructor.lastReport();
                int injected = HfModelConfig.loadAsModuleZeroCopy(recon, dir, true);

                // ---- 推理比对 ----
                Tensor got = e.getValue().forward(recon, inputs);
                double err = maxAbsDiff(got, expected);
                boolean ok = isClose(got, expected);

                String status = ok ? "通过" : "失败";
                System.out.printf("[%s] %-28s 策略=%-8s 注入=%3d  层数=%3d  max|Δ|=%.3e  %dms%n",
                        status, key, rep.strategy, injected, rep.built, err,
                        System.currentTimeMillis() - t0);
                log.add(String.format("[%s] %-28s strategy=%s injected=%d built=%d fallback=%d "
                                + "structureMatches=%s maxDiff=%.3e failures=%s",
                        status, key, rep.strategy, injected, rep.built, rep.fallback,
                        rep.structureMatches, err, rep.failures));

                if (ok) {
                    pass++;
                } else {
                    fail++;
                    failures.add(key + "  max|Δ|=" + err + "  " + rep);
                }
            } catch (Throwable t) {
                skip++;
                failures.add(key + "  异常: " + t);
                System.out.println("[异常] " + key + "  " + t);
                if (Boolean.getBoolean("recon.stack")) t.printStackTrace(System.out);
            }
        }

        System.out.println();
        System.out.println("=".repeat(86));
        System.out.printf(" 汇总  通过=%d  失败=%d  跳过=%d%n", pass, fail, skip);
        if (!failures.isEmpty()) {
            System.out.println(" 失败明细:");
            for (String f : failures) System.out.println("  - " + f);
        }
        System.out.println("=".repeat(86));

        Files.write(outDir.resolve("reconstruct_report.txt"),
                String.join("\n", log).getBytes("UTF-8"));
        System.out.println("报告: " + outDir.resolve("reconstruct_report.txt"));
        if (fail > 0) System.exit(1);
    }

    // =================================================================
    // 模型目录（与 ONNX 验证保持一致）
    // =================================================================

    private static List<Map.Entry<String, RecommendOnnxExportVerify.Case>> catalog() {
        return RecommendOnnxExportVerify.cases();
    }

    // =================================================================
    // 数值比对
    // =================================================================

    static double maxAbsDiff(Tensor a, Tensor b) {
        if (a == null || b == null) return Double.POSITIVE_INFINITY;
        Tensor x = a.contiguous().cpu();
        Tensor y = b.contiguous().cpu();
        if (y.numel() != x.numel()) return Double.POSITIVE_INFINITY;
        int n = (int) x.numel();
        org.bytedeco.javacpp.FloatPointer px = x.data_ptr_float();
        org.bytedeco.javacpp.FloatPointer py = y.data_ptr_float();
        double max = 0;
        for (int i = 0; i < n; i++) {
            max = Math.max(max, Math.abs(px.get(i) - py.get(i)));
        }
        return max;
    }

    static boolean isClose(Tensor a, Tensor b) {
        if (a == null || b == null) return false;
        Tensor x = a.contiguous().cpu();
        Tensor y = b.contiguous().cpu();
        if (y.numel() != x.numel()) return false;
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

    static String arg(String[] args, String name, String def) {
        for (int i = 0; i < args.length - 1; i++) {
            if (args[i].equals(name)) return args[i + 1];
        }
        return def;
    }
}
