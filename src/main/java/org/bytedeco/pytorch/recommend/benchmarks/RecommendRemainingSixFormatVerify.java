package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.javacpp.Loader;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * <b>第三组：不在「第一组已通过模型」清单里的剩余模型</b>的六种格式全流程验证。</li>
 *
 * <p>这批模型此前因为原生崩溃（SIGSEGV）、ONNX 不支持的 ATen 算子、
 * 推理数值对不上等原因被排除在第一组之外。随着设备一致性问题的系统性修复，
 * 这批模型里的绝大多数已经具备跑通全部六种格式的条件。</p>
 *
 * <p>清单不是硬编码的，而是在运行时从
 * {@link MultiFormatExportVerify#catalog()} 与
 * {@link RecommendPassedSixFormatVerify#PASSED_MODELS} 求差集得到的 ——
 * 这样第一组清单变动时，第三组会自动跟随，不会出现「清单过期、模型漏跑」。</p>
 *
 * <pre>{@code
 * java org.bytedeco.pytorch.recommend.benchmarks.RecommendRemainingSixFormatVerify \
 *      --out-dir /tmp/mf_rest
 * }</pre>
 */
public final class RecommendRemainingSixFormatVerify {

    private RecommendRemainingSixFormatVerify() { }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.pytorch.presets.torch.class);

        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_rest"));
        List<MultiFormatExportVerify.Format> formats = new ArrayList<>(
                Arrays.asList(MultiFormatExportVerify.Format.values()));
        List<String> only = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            String a = args[i];
            if ("--out-dir".equals(a) && i + 1 < args.length) {
                outDir = Paths.get(args[++i]);
            } else if ("--formats".equals(a) && i + 1 < args.length) {
                formats = MultiFormatExportVerify.parseFormatsPublic(args[++i]);
            } else if (!a.startsWith("--")) {
                only.add(a);
            }
        }

        Files.createDirectories(outDir);

        // 运行时求差集：第一组已通过的模型从这一组里剔除。
        Set<String> passed = new LinkedHashSet<>(RecommendPassedSixFormatVerify.PASSED_MODELS);
        List<String> remaining = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : MultiFormatExportVerify.catalog()) {
            if (!passed.contains(e.getKey())) remaining.add(e.getKey());
        }

        System.out.println("=".repeat(78));
        System.out.println(" 第三组：剩余模型（第一组之外）× 六种格式全流程");
        System.out.println("=".repeat(78));
        System.out.printf("  输出目录 = %s%n", outDir.toAbsolutePath());
        System.out.printf("  格式     = %s%n", formats);
        System.out.printf("  模型数   = %d%n", remaining.size());
        System.out.println();
        System.out.println("  模型清单：");
        for (String m : remaining) System.out.println("    - " + m);
        System.out.println();
        System.out.println("  下一步：python scripts/verify_formats_python.py --model-dir "
                + outDir.toAbsolutePath());
        System.out.println();

        List<Map.Entry<String, MultiFormatExportVerify.Case>> cases = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : MultiFormatExportVerify.catalog()) {
            if (!remaining.contains(e.getKey())) continue;
            if (!only.isEmpty() && !only.contains(e.getKey())) continue;
            cases.add(e);
        }

        int rc = MultiFormatExportVerify.runSelected(
                cases, formats, outDir, "第三组/剩余模型");
        System.out.println();
        System.out.println("  Python 交叉验证命令：");
        System.out.printf("    python scripts/verify_formats_python.py --model-dir %s%n",
                outDir.toAbsolutePath());
        System.exit(rc);
    }

    /**
     * 走「三段式流水线」入口（推荐使用）。
     *
     * <p>本入口会依次启动：清单生成器 → 编排器 → 各子进程。
     * 每一段都是独立进程，这样父进程永远不会占住 Metal 设备，
     * 子进程才能真正在 MPS 上跑（否则会静默回退到 CPU）。</p>
     */
    public static int runPipeline(Path outDir, LinkedHashSet<String> modelKeys,
                                  List<String> formats, String tag) throws Exception {
        return VerifyPipeline.run(outDir, modelKeys, formats, tag,
                System.getProperty("mf.device", "mps"));
    }
}
