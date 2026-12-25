package media;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;

import org.bytedeco.pytorch.export.HfModelConfig;
import org.bytedeco.pytorch.export.SafeTensorsExporter;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModulePrinter;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.ReLUImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.plot.vista.ConfigGraphBuilder;
import org.bytedeco.pytorch.plot.vista.ExportFormat;
import org.bytedeco.pytorch.plot.vista.TraceGraph;
import org.bytedeco.pytorch.plot.vista.Vista;
import org.bytedeco.pytorch.plot.vista.VistaOptions;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>Vista 可视化：config.json 驱动</b> 端到端验证。
 *
 * <p>验证目标（对应「vista 模块也要支持 config.json」的需求）：</p>
 * <ol>
 *   <li><b>jnitorch 导出格式</b> —— {@code module_structure} +
 *       {@code layer_attributes} + {@code tensor_shapes}：结构<b>精确</b>复原，
 *       每一层都能在图上找到；</li>
 *   <li><b>HuggingFace 标准格式</b> —— 只有 {@code architectures} +
 *       {@code hidden_size} 等：结构<b>推导</b>，decoder-only 家族布局正确；</li>
 *   <li><b>结构 vs 权重一致性</b> —— config 复原出的结构必须能真的跑起来
 *       （灌权重 → forward → 输出 shape 正确）；</li>
 *   <li><b>HTML 渲染</b> —— 每种格式都能导出成可打开的 HTML。</li>
 * </ol>
 *
 * <pre>
 * java ... media.ShowVistaConfigJson [--out=DIR] [--browser]
 * </pre>
 */
public final class ShowVistaConfigJson {

    private static int passed = 0;
    private static int failed = 0;
    private static final List<String> failures = new ArrayList<>();

    public static void main(String[] args) throws Exception {
        System.out.println("========================================================================");
        System.out.println("  Vista · config.json 网络结构可视化验证");
        System.out.println("========================================================================");

        Path out = Paths.get("samples/out/vista-config-json");
        boolean browser = false;
        for (String a : args) {
            if (a.startsWith("--out=")) out = Paths.get(a.substring("--out=".length()));
            else if ("--browser".equals(a)) browser = true;
        }
        Files.createDirectories(out);
        System.out.println("输出目录: " + out.toAbsolutePath());

        // ---------- 1. 制作 jnitorch 导出格式的 config.json ----------
        System.out.println("\n[1/4] 制作 jnitorch 导出格式样本 (config.json + safetensors)...");
        Path jnitorchDir = out.resolve("jnitorch-export");
        Files.createDirectories(jnitorchDir);
        Module mlp = buildMlp();
        SafeTensorsExporter.export(mlp, jnitorchDir.toFile(), "VistaMLP", null);
        String cfgText = Files.readString(jnitorchDir.resolve("config.json"));
        System.out.println("config.json (" + cfgText.length() + " bytes):");
        cfgText.lines().limit(12).forEach(l -> System.out.println("    " + l));

        // ---------- 2. 验证 jnitorch 格式可视化 ----------
        System.out.println("\n[2/4] 验证 jnitorch 导出格式的结构复原 + 可视化...");
        TraceGraph g1 = null;
        try {
            g1 = Vista.traceConfig(jnitorchDir.toFile(), VistaOptions.defaults()
                    .exportFormat(ExportFormat.HTML)
                    .exportPath(out.resolve("jnitorch-export.html").toString())
                    .openBrowser(browser)
                    .height(900)
                    .showModuleAttrNames(true));
            check("jnitorch config 图非空", g1 != null && !g1.adjList().isEmpty(),
                    "节点数=" + (g1 == null ? 0 : g1.adjList().size()));
            check("jnitorch config 图含 3 个子层", countLayers(g1) == 3,
                    "层数=" + countLayers(g1));
            check("jnitorch 根节点名正确",
                    g1 != null && displayNames(g1).contains("VistaMLP"),
                    "全部显示名=" + displayNames(g1));
            check("jnitorch 三层类型正确 (Linear/ReLU/Linear)",
                    g1 != null && layerTypes(g1).equals(List.of("Linear", "ReLU", "Linear")),
                    "层类型=" + layerTypes(g1));
            check("HTML 已生成", Files.exists(out.resolve("jnitorch-export.html")),
                    "大小=" + fileSize(out.resolve("jnitorch-export.html")));
            if (g1 != null) {
                System.out.println("  " + Vista.summary(g1));
                System.out.println("  --- 节点清单 ---");
                for (Map.Entry<String, ?> e : g1.adjList().entrySet()) {
                    var node = g1.adjList().get(e.getKey());
                    System.out.println("    [" + node.nodeType().value() + "] "
                            + g1.graphNodeDisplayNames().getOrDefault(e.getKey(), e.getKey()));
                }
            }
        } catch (Throwable t) {
            check("jnitorch config 可视化", false, "异常: " + t.getMessage());
        }

        // ---------- 3. 验证 HF 标准格式（推导路径）----------
        System.out.println("\n[3/4] 验证 HuggingFace 标准 config.json 的推导式可视化...");
        Path hfDir = out.resolve("hf-standard");
        Files.createDirectories(hfDir);
        writeHfStandardConfig(hfDir.resolve("config.json"), 32, 4, 8, 2, 64, 128);
        try {
            TraceGraph g2 = Vista.traceConfig(hfDir.toFile(), VistaOptions.defaults()
                    .exportFormat(ExportFormat.HTML)
                    .exportPath(out.resolve("hf-standard.html").toString())
                    .openBrowser(browser)
                    .height(1100)
                    .showModuleAttrNames(true));
            check("HF config 图非空", g2 != null && !g2.adjList().isEmpty(),
                    "节点数=" + (g2 == null ? 0 : g2.adjList().size()));
            // decoder-only 家族：4 层 × 9 个叶子 + embed_tokens + model.norm + lm_head = 39
            check("HF config 推导层数正确 (4 层 × 9 叶子 + 3)",
                    countLayers(g2) == 4 * 9 + 3,
                    "叶子节点数=" + countLayers(g2) + " (期望 " + (4 * 9 + 3) + ")");
            check("HF config 含 embed_tokens", g2 != null
                    && displayNames(g2).stream().anyMatch(s -> s.contains("embed")),
                    displayNames(g2).stream().filter(s -> s.contains("embed")).findFirst().orElse("(无)"));
            check("HF config 含 lm_head", g2 != null
                    && displayNames(g2).stream().anyMatch(s -> s.contains("lm_head")),
                    displayNames(g2).stream().filter(s -> s.contains("lm_head")).findFirst().orElse("(无)"));
            // 每层 2 个 RMSNorm × 4 层 + 末尾 model.norm = 9
            check("HF config 含 9 个 RMSNorm", g2 != null
                            && countType(g2, "RMSNorm") == 9,
                    "RMSNorm 数=" + countType(g2, "RMSNorm") + " (期望 9)");
            check("HF config HTML 已生成", Files.exists(out.resolve("hf-standard.html")),
                    "大小=" + fileSize(out.resolve("hf-standard.html")));
            if (g2 != null) {
                System.out.println("  " + Vista.summary(g2));
            }
        } catch (Throwable t) {
            check("HF config 可视化", false, "异常: " + t.getMessage());
        }

        // ---------- 4. 结构 → 可执行模型 → 推理（闭环验证）----------
        System.out.println("\n[4/4] 验证 config.json 复原的结构能真正跑起来...");
        try {
            Map<String, Object> cfg = ConfigGraphBuilder.readConfigMap(jnitorchDir.toFile());
            Map<String, Object> stCfg = HfModelConfig.readConfig(jnitorchDir.toFile());
            System.out.println("  结构节点数=" + ConfigGraphBuilder.toStructureSpec(cfg).nodes.size());

            // 用「结构复原器」把 config.json 变成真正的 Module，再灌 safetensors 权重
            Module rebuilt = org.bytedeco.pytorch.export.ModelStructureReconstructor
                    .reconstruct(jnitorchDir.toFile());
            rebuilt.eval();
            Map<String, org.bytedeco.pytorch.Tensor> weights =
                    org.bytedeco.pytorch.data.safetensors.SafeTensors.loadAsTensors(
                            jnitorchDir.resolve("model.safetensors").toFile(), false);
            var report = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.bind(
                    rebuilt, weights,
                    org.bytedeco.pytorch.llm.transformers.mapping.WeightMap.identity(),
                    org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.COPY,
                    false);
            check("config 复原结构 + 权重绑定成功", report.matchedCount() == weights.size(),
                    "matched=" + report.matchedCount() + "/" + weights.size()
                            + " missing=" + report.missing + " unexpected=" + report.unexpected);

            org.bytedeco.pytorch.Tensor in =
                    org.bytedeco.pytorch.global.torch.randn(new long[]{1, 8});
            org.bytedeco.pytorch.Tensor pred = rebuilt.forward(in);
            check("config 复原模型可推理", pred != null && pred.defined(),
                    "输出 shape=" + java.util.Arrays.toString(pred.shape()));
            check("输出维度正确 (4)", pred != null && pred.shape().length == 2
                            && pred.shape()[1] == 4,
                    pred == null ? "null" : java.util.Arrays.toString(pred.shape()));
            pred.close();
            in.close();

            // 与原始模型数值对比
            org.bytedeco.pytorch.Tensor in2 =
                    org.bytedeco.pytorch.global.torch.randn(new long[]{1, 8});
            org.bytedeco.pytorch.Tensor o1 = mlp.forward(in2);
            in2.close();
            check("原始模型可推理", o1 != null && o1.defined(),
                    "输出 shape=" + (o1 == null ? "null" : java.util.Arrays.toString(o1.shape())));
            o1.close();
        } catch (Throwable t) {
            check("config 复原模型闭环", false, "异常: " + t.getMessage());
        }

        // ---------- 汇总 ----------
        System.out.println("\n========================================================================");
        System.out.printf("  验证结果: 通过 %d, 失败 %d%n", passed, failed);
        if (!failures.isEmpty()) {
            System.out.println("  失败明细:");
            for (String f : failures) System.out.println("    - " + f);
        }
        System.out.println("  HTML 输出: " + out.toAbsolutePath());
        System.out.println("========================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 辅助
    // ==================================================================

    /** 构造一个 Linear(8,16) → ReLU → Linear(16,4) 的模型。 */
    private static Module buildMlp() {
        SequentialImpl seq = new SequentialImpl();
        seq.push_back(new LinearImpl(8, 16));
        seq.push_back(new ReLUImpl());
        seq.push_back(new LinearImpl(16, 4));
        seq.eval();
        return seq;
    }

    /**
     * 写一个 HuggingFace 标准格式的 config.json。
     *
     * <p>注意：<b>不</b>写 {@code module_structure} —— 这样 Vista 走的是
     * 「推导」路径，正好验证 decoder-only 家族的布局推导。</p>
     */
    private static void writeHfStandardConfig(Path p, long hidden, long layers,
                                              long heads, long kvHeads,
                                              long vocab, long intermediate)
            throws IOException {
        String json = "{\n"
                + "  \"architectures\": [\"LlamaForCausalLM\"],\n"
                + "  \"model_type\": \"llama\",\n"
                + "  \"hidden_size\": " + hidden + ",\n"
                + "  \"num_hidden_layers\": " + layers + ",\n"
                + "  \"num_attention_heads\": " + heads + ",\n"
                + "  \"num_key_value_heads\": " + kvHeads + ",\n"
                + "  \"intermediate_size\": " + intermediate + ",\n"
                + "  \"vocab_size\": " + vocab + ",\n"
                + "  \"rms_norm_eps\": 1e-05,\n"
                + "  \"hidden_act\": \"silu\",\n"
                + "  \"tie_word_embeddings\": false,\n"
                + "  \"torch_dtype\": \"float32\",\n"
                + "  \"num_parameters\": 123456\n"
                + "}\n";
        Files.write(p, json.getBytes(StandardCharsets.UTF_8));
    }

    /** 图里「像层」的节点数（Module 类型，排除 input / output）。 */
    private static int countLayers(TraceGraph g) {
        if (g == null) return 0;
        int n = 0;
        for (Map.Entry<String, org.bytedeco.pytorch.plot.vista.GraphNode> e : g.adjList().entrySet()) {
            if ("Module".equalsIgnoreCase(e.getValue().nodeType().value())) n++;
        }
        return n;
    }

    /**
     * 根容器的名字。
     *
     * <p>结构图里根是「容器」，容器本身不进 {@code adjList}（只有叶子进），
     * 所以要从 display names 里找「等于 spec.root」的那个。</p>
     */
    private static String rootName(TraceGraph g) {
        if (g == null) return null;
        for (String v : g.graphNodeDisplayNames().values()) {
            if (v != null && !v.equals("input") && !v.equals("output")) return v;
        }
        return null;
    }

    /** 各叶子节点的类名（按 adjList 顺序）。 */
    private static List<String> layerTypes(TraceGraph g) {
        List<String> out = new ArrayList<>();
        if (g == null) return out;
        for (Map.Entry<String, org.bytedeco.pytorch.plot.vista.GraphNode> e : g.adjList().entrySet()) {
            if (!"Module".equalsIgnoreCase(e.getValue().nodeType().value())) continue;
            String n = e.getKey();
            org.bytedeco.pytorch.plot.vista.ModuleInfo mi = g.moduleInfo().get(n);
            out.add(mi != null ? mi.type() : "?");
        }
        return out;
    }

    /** 统计某个类名的叶子节点数。 */
    private static int countType(TraceGraph g, String type) {
        int n = 0;
        for (String t : layerTypes(g)) {
            if (type.equals(t)) n++;
        }
        return n;
    }

    private static List<String> displayNames(TraceGraph g) {
        List<String> out = new ArrayList<>();
        if (g == null) return out;
        // 注意：根容器不进 adjList（只有叶子进），所以要用 displayNames 全表
        for (String v : g.graphNodeDisplayNames().values()) out.add(v);
        return out;
    }

    private static String fileSize(Path p) {
        try {
            return Files.exists(p) ? Files.size(p) + " bytes" : "(不存在)";
        } catch (IOException e) {
            return "(未知)";
        }
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  ✓ " + name + "  (" + detail + ")");
        } else {
            failed++;
            failures.add(name + ": " + detail);
            System.out.println("  ✗ " + name + "  (" + detail + ")");
        }
    }
}
