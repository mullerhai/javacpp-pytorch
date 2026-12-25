package org.bytedeco.pytorch.recommend.benchmarks;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.OpSchema;
import org.bytedeco.onnx.OpSchemaRegistry;

/**
 * 用<b>官方 ONNX schema 注册表</b>（{@code org.bytedeco.onnx.OpSchemaRegistry}）
 * 校验 Java 导出的每个 ONNX 模型。
 *
 * <h2>为什么需要这一层</h2>
 *
 * <p>ONNX Runtime 只在<b>加载并运行</b>时才报 schema 错误
 * （"No Op registered for XXX with domain_version of 17"、
 * "Node has input size 3 not in range [min=2, max=2]"）。
 * 那时候整个导出已经白跑了。</p>
 *
 * <p>{@code OpSchemaRegistry} 是 <b>官方 ONNX 的 schema 元数据</b>
 * （与 Python {@code onnx.defs} 同源），可以在导出后立刻、离线地检查：</p>
 *
 * <ul>
 *   <li>算子在目标 opset 下是否存在（{@code since_version <= opset}）；</li>
 *   <li>输入个数是否在 [min_input, max_input] 范围内；</li>
 *   <li>输出个数是否在 [min_output, max_output] 范围内；</li>
 *   <li>属性名是否是该算子在该 opset 下允许的属性。</li>
 * </ul>
 *
 * <p>这样就<b>不需要手工维护任何算子映射表</b> —— 官方 schema 就是唯一真相。</p>
 *
 * <h2>用法</h2>
 *
 * <pre>{@code
 * java org.bytedeco.pytorch.recommend.benchmarks.OnnxSchemaValidate --dir /tmp/mf_onnx
 * }</pre>
 */
public final class OnnxSchemaValidate {

    private OnnxSchemaValidate() {
    }

    public static void main(String[] args) throws Exception {
        Loader.load(org.bytedeco.onnx.global.onnx.class);

        String dir = null;
        for (String a : args) {
            if (a.startsWith("--dir=")) {
                dir = a.substring("--dir=".length());
            } else if (!a.startsWith("-")) {
                dir = a;
            }
        }
        if (dir == null) {
            System.out.println("用法: OnnxSchemaValidate --dir <导出目录>");
            return;
        }
        Path root = Paths.get(dir);
        if (!Files.isDirectory(root)) {
            System.out.println("[错误] 目录不存在: " + root);
            return;
        }

        int total = 0;
        int passed = 0;
        List<String> failures = new ArrayList<>();
        Set<String> allOps = new HashSet<>();

        List<Path> models = new ArrayList<>();
        try (java.util.stream.Stream<Path> s = Files.list(root)) {
            s.filter(p -> p.resolve("model.onnx").toFile().isFile()).forEach(models::add);
        }
        models.sort(java.util.Comparator.comparing(p -> p.getFileName().toString()));

        for (Path d : models) {
            Path m = d.resolve("model.onnx");
            total++;
            List<String> problems;
            Set<String> ops = new HashSet<>();
            try {
                problems = validate(m, ops);
            } catch (Throwable t) {
                problems = List.of("读取/解析失败: " + t);
            }
            allOps.addAll(ops);
            if (problems.isEmpty()) {
                passed++;
                System.out.printf("[通过] %-34s opset 校验通过%n", d.getFileName());
            } else {
                failures.add(d.getFileName() + " -> " + String.join("; ", problems));
                System.out.printf("[失败] %s%n", d.getFileName());
                for (String p : problems) {
                    System.out.println("        - " + p);
                }
            }
        }

        System.out.println("=".repeat(80));
        System.out.printf("官方 OpSchemaRegistry 校验: 模型=%d 通过=%d 失败=%d%n",
                total, passed, total - passed);
        System.out.printf("导出中用到的官方算子种类: %d 种 -> %s%n",
                allOps.size(), allOps);
        System.out.println("=".repeat(80));
        if (!failures.isEmpty()) {
            System.out.println("失败明细:");
            for (String f : failures) {
                System.out.println("  - " + f);
            }
        }
    }

    /**
     * 用官方 schema 校验一个 ONNX 模型文件。
     *
     * @param modelPath .onnx 文件
     * @param opsUsed   出参：收集模型里用到的算子名
     * @return 问题列表；空列表表示合法
     */
    /** 节点名（proto 里可能没有 name 字段）。 */
    private static String nodeName(NodeProto node) {
        BytePointer p = node.name();
        return (p == null || p.isNull()) ? "<unnamed>" : p.getString();
    }

    public static List<String> validate(Path modelPath, Set<String> opsUsed) throws Exception {
        List<String> problems = new ArrayList<>();

        byte[] bytes = Files.readAllBytes(modelPath);
        ModelProto model = new ModelProto();
        if (!model.ParseFromString(new BytePointer(bytes))) {
            problems.add("protobuf 解析失败");
            return problems;
        }
        GraphProto g = model.graph();
        if (g == null || g.isNull()) {
            problems.add("模型里没有 graph");
            return problems;
        }

        // opset 版本：默认 domain（ai.onnx）
        int opset = 0;
        for (int i = 0; i < model.opset_import_size(); i++) {
            // domain 字段为空串时 proto 里可能返回 null —— 那就是默认域 ai.onnx。
            BytePointer domPtr = model.opset_import(i).domain();
            String domain = (domPtr == null || domPtr.isNull()) ? "" : domPtr.getString();
            if (domain.isEmpty() || domain.equals("ai.onnx")) {
                opset = (int) model.opset_import(i).version();
            }
        }

        Map<String, OpSchema> cache = new HashMap<>();

        for (int i = 0; i < g.node_size(); i++) {
            NodeProto node = g.node(i);
            BytePointer opPtr = node.op_type();
            String op = (opPtr == null || opPtr.isNull()) ? "" : opPtr.getString();
            opsUsed.add(op);

            OpSchema schema = cache.get(op);
            if (schema == null) {
                schema = OpSchemaRegistry.Instance().GetSchema(op, opset);
                cache.put(op, schema);
            }
            if (schema == null || schema.isNull()) {
                // 该 opset 下没有这个算子（可能 opset 太老）。
                OpSchema any = OpSchemaRegistry.Schema(op);
                if (any == null || any.isNull()) {
                    problems.add("算子 '" + op + "' 在官方 schema 里不存在");
                } else {
                    problems.add(String.format(
                            "算子 '%s' 需要 opset >= %d，当前 opset %d",
                            op, any.since_version(), opset));
                }
                continue;
            }

            int minIn = schema.min_input();
            int maxIn = schema.max_input();
            int nIn = node.input_size();
            if (nIn < minIn || (maxIn > 0 && nIn > maxIn)) {
                problems.add(String.format(
                        "节点 '%s' (op=%s) 输入个数 %d 不在允许范围 [%d, %d]",
                        nodeName(node), op, nIn, minIn, maxIn));
            }

            int minOut = schema.min_output();
            int maxOut = schema.max_output();
            int nOut = node.output_size();
            if (nOut < minOut || (maxOut > 0 && nOut > maxOut)) {
                problems.add(String.format(
                        "节点 '%s' (op=%s) 输出个数 %d 不在允许范围 [%d, %d]",
                        nodeName(node), op, nOut, minOut, maxOut));
            }

            // 属性名必须在该算子 schema 的允许集合内
            Set<String> allowed = new HashSet<>();
            org.bytedeco.onnx.StringAttributeMap attrs = schema.attributes();
            if (attrs != null && !attrs.isNull() && !attrs.empty()) {
                org.bytedeco.onnx.StringAttributeMap.Iterator it = attrs.begin();
                org.bytedeco.onnx.StringAttributeMap.Iterator end = attrs.end();
                while (!it.equals(end)) {
                    allowed.add(it.first().getString());
                    it.increment();
                }
            }
            for (int a = 0; a < node.attribute_size(); a++) {
                AttributeProto attr = node.attribute(a);
                String an = attr.name().getString();
                if (!allowed.isEmpty() && !allowed.contains(an)) {
                    problems.add(String.format(
                            "节点 '%s' (op=%s) 含未注册属性 '%s'", nodeName(node), op, an));
                }
            }
        }

        return problems;
    }
}
