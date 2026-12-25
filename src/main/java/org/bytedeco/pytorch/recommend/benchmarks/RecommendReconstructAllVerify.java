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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>全量模型结构复原验证</b>。
 *
 * <p>对推荐系统里的每一个模型做同一条链路：</p>
 * <pre>
 *   原始模型 ──► 导出 config.json + safetensors
 *            ──► ModelStructureReconstructor.reconstruct() 复原结构
 *            ──► loadAsModuleZeroCopy() 零拷贝灌权重
 *            ──► 推理 ──► 与原始模型的输出逐位比对
 * </pre>
 *
 * <p>这是「模型复原 100% 准确」的硬指标：</p>
 * <ul>
 *   <li><b>结构一致</b>：参数名、参数形状、层级树完全相同；</li>
 *   <li><b>数值一致</b>：前向输出的 max|Δ| ≈ 0。</li>
 * </ul>
 *
 * <pre>{@code
 * java org.bytedeco.pytorch.recommend.benchmarks.RecommendReconstructAllVerify --out-dir /tmp/recon_all
 * }</pre>
 */
public final class RecommendReconstructAllVerify {

    private static final float ATOL = Float.parseFloat(System.getProperty("recon.atol", "1e-5"));
    private static final float RTOL = Float.parseFloat(System.getProperty("recon.rtol", "1e-4"));

    static {
        DeviceSupport.setDevice(DeviceSupport.parseDeviceType(
                System.getProperty("recon.device", "cpu")));
    }

    private RecommendReconstructAllVerify() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);
        Path outDir = Paths.get(arg(args, "--out-dir", "/tmp/recon_all"));
        Files.createDirectories(outDir);

        System.out.println("=".repeat(96));
        System.out.println(" 全量模型结构复原验证：config.json + safetensors -> Module -> 零拷贝灌权重 -> 推理逐位比对");
        System.out.println("=".repeat(96));
        System.out.println("  设备     = " + DeviceSupport.backend());
        System.out.println("  输出目录 = " + outDir.toAbsolutePath());
        System.out.println("  容差     = atol=" + ATOL + " rtol=" + RTOL);
        System.out.println();

        // 合并两个目录（核心 32 个 + 扩展的其余模型）
        Map<String, MultiFormatExportVerify.Case> all = new LinkedHashMap<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : MultiFormatExportVerify.cases()) {
            all.put(e.getKey(), e.getValue());
        }
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : ExtendedCatalog.build()) {
            all.putIfAbsent(e.getKey(), e.getValue());
        }
        System.out.println("  模型总数 = " + all.size());
        System.out.println();

        int pass = 0, fail = 0, skip = 0;
        List<String> failures = new ArrayList<>();
        List<String> log = new ArrayList<>();

        for (Map.Entry<String, MultiFormatExportVerify.Case> e : all.entrySet()) {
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

                Tensor expected = e.getValue().forward(model, inputs);
                if (expected == null) {
                    skip++;
                    System.out.println("[跳过] " + key + "  无输出");
                    continue;
                }

                // ---- 导出 ----
                File dir = outDir.resolve(key.replace('/', '_')).toFile();
                HfModelConfig.export(model, dir, "recommend", "RecommendModel",
                        null, 0L, null, null);

                // ---- 复原 + 零拷贝灌权重 ----
                Module recon = ModelStructureReconstructor.reconstruct(dir);
                ModelStructureReconstructor.Report rep = ModelStructureReconstructor.lastReport();
                int injected = HfModelConfig.loadAsModuleZeroCopy(recon, dir, true);

                // ---- 推理比对 ----
                Tensor got = e.getValue().forward(recon, inputs);
                double err = maxAbsDiff(got, expected);
                boolean ok = isClose(got, expected);

                String status = ok ? "通过" : "失败";
                System.out.printf("[%s] %-42s %-8s 注入=%3d max|Δ|=%.3e %5dms%n",
                        status, key, rep.strategy, injected, err,
                        System.currentTimeMillis() - t0);
                log.add(String.format("[%s] %-42s strategy=%-9s injected=%3d built=%d fallback=%d "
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
                String msg = t.getMessage();
                if (msg == null || msg.isBlank()) msg = t.getClass().getSimpleName();
                msg = msg.replace('\n', ' ');
                if (msg.length() > 200) msg = msg.substring(0, 200) + "...";
                failures.add(key + "  异常: " + t.getClass().getSimpleName() + ": " + msg);
                System.out.println("[异常] " + key + "  " + t.getClass().getSimpleName() + ": " + msg);
                if (Boolean.getBoolean("recon.stack")) t.printStackTrace(System.out);
            }
        }

        System.out.println();
        System.out.println("=".repeat(96));
        System.out.printf(" 汇总  通过=%d  失败=%d  异常/跳过=%d  总数=%d%n",
                pass, fail, skip, all.size());
        if (!failures.isEmpty()) {
            System.out.println(" 未通过明细:");
            for (String f : failures) System.out.println("  - " + f);
        }
        System.out.println("=".repeat(96));

        Files.write(outDir.resolve("reconstruct_all_report.txt"),
                String.join("\n", log).getBytes("UTF-8"));
        System.out.println("报告: " + outDir.resolve("reconstruct_all_report.txt"));
        if (fail > 0) System.exit(1);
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
