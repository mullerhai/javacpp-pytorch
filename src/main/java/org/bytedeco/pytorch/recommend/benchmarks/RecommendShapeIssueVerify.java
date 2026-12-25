package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * 「第二组：形状 / 维度推断问题模型」的验证器。
 *
 * <p>本组模型的共同特征是：<b>模型本身的 forward 逻辑有 bug</b>（在 TorchScript
 * 追踪阶段就抛出 shape 相关的异常），或者 <b>导出后的图里 Reshape/Expand 的形状
 * 常量推不出来</b>，导致 ONNX Runtime 推理阶段报维度不匹配。</p>
 *
 * <p>这一组的失败<b>不是</b>转换器的锅，而是模型代码里的维度算错了。
 * 修的原则：<b>改模型代码，用标准 ATen 算子表达正确的形状</b>，
 * 让官方 ONNX 转换器自然产出合法的图 —— 绝不手工改 ONNX 产物。</p>
 *
 * <table border="1">
 *   <caption>本组模型与已知症状</caption>
 *   <tr><th>模型</th><th>症状</th></tr>
 *   <tr><td>ranking/LNN</td><td>bmm 要求 3D 张量，但传入的是 2D</td></tr>
 *   <tr><td>ranking/BSTEncoderLayer</td><td>某维长度 4 与 2 不匹配</td></tr>
 *   <tr><td>ranking/DINActivationUnit</td><td>expand 的 size 维数少于张量维数</td></tr>
 *   <tr><td>ranking/TransformerDCN</td><td>addmm 的 mat1/mat2 形状乘不起来</td></tr>
 *   <tr><td>generative/LLM4RecEncoderLayer</td><td>导出后 Reshape 的 shape 常量不匹配</td></tr>
 *   <tr><td>knowledge_tracing/layers/CosinePositionalEmbedding</td><td>图输入名与实际输入名不一致</td></tr>
 * </table>
 *
 * <p>用法：</p>
 * <pre>
 *   mvn exec:java -Dexec.mainClass=...RecommendShapeIssueVerify
 * </pre>
 */
public final class RecommendShapeIssueVerify {

    private RecommendShapeIssueVerify() { }

    /**
     * 形状 / 维度推断有问题的模型清单（6 个）。
     *
     * <p>与第一组（{@link RecommendPassedSixFormatVerify#PASSED_MODELS}）
     * 和第三组（{@link RecommendCrashNumericVerify}）互斥，三组加起来
     * 等于全量 161 个模型。</p>
     */
    public static final List<String> SHAPE_ISSUE_MODELS = Arrays.asList(
        "ranking/LNN",
        "ranking/BSTEncoderLayer",
        "ranking/DINActivationUnit",
        "ranking/TransformerDCN",
        "generative/LLM4RecEncoderLayer",
        "knowledge_tracing/layers/CosinePositionalEmbedding"
    );

    public static void main(String[] args) throws Exception {
        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_shape"));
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

        System.out.println("=".repeat(78));
        System.out.println(" 第二组：形状 / 维度推断问题模型");
        System.out.println("=".repeat(78));
        System.out.printf("  输出目录 = %s%n", outDir.toAbsolutePath());
        System.out.printf("  格式     = %s%n", formats);
        System.out.printf("  模型数   = %d%n", SHAPE_ISSUE_MODELS.size());
        System.out.println();
        System.out.println("  修复原则：改模型代码 / 标准 ATen 算子，不改 ONNX 产物。");
        System.out.println();

        List<Map.Entry<String, MultiFormatExportVerify.Case>> cases = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.catalog()) {
            if (!SHAPE_ISSUE_MODELS.contains(e.getKey())) continue;
            if (!only.isEmpty() && !only.contains(e.getKey())) continue;
            cases.add(e);
        }

        if (only.isEmpty() && cases.size() != SHAPE_ISSUE_MODELS.size()) {
            System.out.printf("  [提示] 清单里有 %d 个模型，但 catalog 只匹配到 %d 个；"
                            + "缺失的模型名：%s%n",
                    SHAPE_ISSUE_MODELS.size(), cases.size(),
                    diff(SHAPE_ISSUE_MODELS, keys(cases)));
        }

        int rc = MultiFormatExportVerify.runSelected(
                cases, formats, outDir, "第二组/形状问题");
        System.exit(rc);
    }

    private static List<String> keys(
            List<Map.Entry<String, MultiFormatExportVerify.Case>> cases) {
        List<String> out = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e : cases) out.add(e.getKey());
        return out;
    }

    private static String diff(List<String> want, List<String> have) {
        List<String> missing = new ArrayList<>();
        for (String w : want) if (!have.contains(w)) missing.add(w);
        return missing.toString();
    }
}
