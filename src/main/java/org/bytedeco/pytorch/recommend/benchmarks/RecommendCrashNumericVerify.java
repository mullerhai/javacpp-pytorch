package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * 「第三组：崩溃 / 算子不支持 / 数值偏差模型」的验证器。
 *
 * <p>本组包含三类问题，修复难度递增：</p>
 *
 * <table border="1">
 *   <caption>三类问题</caption>
 *   <tr><th>类别</th><th>模型</th><th>症状</th></tr>
 *   <tr><td rowspan="5">原生崩溃</td>
 *       <td>bio/DnaSeqCnn</td><td>子进程 SIGSEGV（退出码 134）</td></tr>
 *   <tr><td>generative/HLLM</td><td>子进程 SIGSEGV（退出码 134）</td></tr>
 *   <tr><td>generative/HSTU</td><td>子进程 SIGSEGV（退出码 134）</td></tr>
 *   <tr><td>news/DKN</td><td>子进程 SIGSEGV（退出码 134）</td></tr>
 *   <tr><td>pharma/DeepDTA</td><td>子进程 SIGSEGV（退出码 134）</td></tr>
 *   <tr><td rowspan="5">图 / 算子问题</td>
 *       <td>generative/LLM4Rec</td><td>requires_grad 的张量被当常量插入</td></tr>
 *   <tr><td>generative/LLM4RecEncoderLayer</td><td>导出后 Reshape 的 shape 常量不匹配</td></tr>
 *   <tr><td>generative/OneRec</td><td>数值偏差 7.8e-1</td></tr>
 *   <tr><td>generative/OneRecV2</td><td>数值偏差 8.1e-1</td></tr>
 *   <tr><td>generative/OpenOneRec</td><td>数值偏差 7.9e-1</td></tr>
 *   <tr><td rowspan="4">数值偏差</td>
 *       <td>generative/HLLMTransformerBlock</td><td>最大绝对偏差 NaN</td></tr>
 *   <tr><td>knowledge_tracing/StableTransformerBlock</td><td>最大绝对偏差 1.86e-2</td></tr>
 *   <tr><td>news/LSTUR</td><td>最大绝对偏差 1.55</td></tr>
 *   <tr><td>ranking/ETA</td><td>最大绝对偏差 1.96e-2</td></tr>
 * </table>
 *
 * <p>其中 {@code matching/PointWiseFeedForward} 偶发退出码 137（OOM kill），
 * 属于环境资源问题，单列在 {@link #ENV_ISSUE_MODELS} 里，默认一并跑但不做断言。</p>
 *
 * <p><b>修复原则</b>：</p>
 * <ul>
 *   <li>算子不支持 → 在<b>转换器</b>里补齐官方 ONNX 算子映射
 *       （例如 dropout → ONNX {@code Dropout}、unsafe_chunk → {@code Slice} +
 *       {@code Concat}、ListUnpack → 直接消除 prim 节点）；</li>
 *   <li>原生崩溃 → 定位到具体的 TorchScript 节点，必要时在模型层改写成
 *       等价的标准 ATen 写法；</li>
 *   <li>数值偏差 → 优先怀疑算子<b>参数设置</b>（如 attention mask 的 dtype、
 *       eps、normalization 轴、dropout 是否真的关掉），而不是硬调容差。</li>
 * </ul>
 *
 * <p>用法：</p>
 * <pre>
 *   mvn exec:java -Dexec.mainClass=...RecommendCrashNumericVerify
 * </pre>
 */
public final class RecommendCrashNumericVerify {

    private RecommendCrashNumericVerify() { }

    /** 原生崩溃（SIGSEGV / SIGKILL）的模型清单。 */
    public static final List<String> CRASH_MODELS = Arrays.asList(
        "bio/DnaSeqCnn",
        "generative/HLLM",
        "generative/HSTU",
        "news/DKN",
        "pharma/DeepDTA"
    );

    /** ONNX 导出阶段报「不支持的 ATen / prim 算子」或图结构错误的模型清单。 */
    public static final List<String> UNSUPPORTED_OP_MODELS = Arrays.asList(
        "generative/LLM4Rec",
        "generative/LLM4RecEncoderLayer",
        "generative/OneRec",
        "generative/OneRecV2",
        "generative/OpenOneRec"
    );

    /** 导出成功但推理数值对不上的模型清单。 */
    public static final List<String> NUMERIC_ISSUE_MODELS = Arrays.asList(
        "generative/HLLMTransformerBlock",
        "knowledge_tracing/StableTransformerBlock",
        "news/LSTUR",
        "ranking/ETA"
    );

    /** 环境资源问题（偶发 OOM kill），单独归类。 */
    public static final List<String> ENV_ISSUE_MODELS = Arrays.asList(
    );

    /** 本组全部模型（三类问题合起来）。 */
    public static final List<String> ALL_MODELS = new ArrayList<>();

    static {
        ALL_MODELS.addAll(CRASH_MODELS);
        ALL_MODELS.addAll(UNSUPPORTED_OP_MODELS);
        ALL_MODELS.addAll(NUMERIC_ISSUE_MODELS);
        ALL_MODELS.addAll(ENV_ISSUE_MODELS);
    }

    public static void main(String[] args) throws Exception {
        Path outDir = Paths.get(System.getProperty("mf.out", "/tmp/mf_crash"));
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
        System.out.println(" 第三组：崩溃 / 算子不支持 / 数值偏差模型");
        System.out.println("=".repeat(78));
        System.out.printf("  输出目录 = %s%n", outDir.toAbsolutePath());
        System.out.printf("  格式     = %s%n", formats);
        System.out.printf("  模型数   = %d (崩溃 %d / 算子 %d / 数值 %d / 环境 %d)%n",
                ALL_MODELS.size(), CRASH_MODELS.size(), UNSUPPORTED_OP_MODELS.size(),
                NUMERIC_ISSUE_MODELS.size(), ENV_ISSUE_MODELS.size());
        System.out.println();

        List<Map.Entry<String, MultiFormatExportVerify.Case>> cases = new ArrayList<>();
        for (Map.Entry<String, MultiFormatExportVerify.Case> e
                : MultiFormatExportVerify.catalog()) {
            if (!ALL_MODELS.contains(e.getKey())) continue;
            if (!only.isEmpty() && !only.contains(e.getKey())) continue;
            cases.add(e);
        }

        if (only.isEmpty() && cases.size() != ALL_MODELS.size()) {
            System.out.printf("  [提示] 清单里有 %d 个模型，但 catalog 只匹配到 %d 个；"
                            + "缺失的模型名：%s%n",
                    ALL_MODELS.size(), cases.size(),
                    diff(ALL_MODELS, keys(cases)));
        }

        int rc = MultiFormatExportVerify.runSelected(
                cases, formats, outDir, "第三组/崩溃与数值");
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
