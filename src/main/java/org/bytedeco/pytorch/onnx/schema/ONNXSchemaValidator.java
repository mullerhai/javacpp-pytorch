/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx.schema;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.OperatorSetIdProto;

/**
 * 基于官方 ONNX schema 的模型校验器。
 *
 * <h2>校验内容</h2>
 *
 * <ol>
 *   <li><b>算子存在性</b>：节点里的算子在目标 opset 下是否有官方 schema；</li>
 *   <li><b>输入 / 输出个数</b>：是否落在 schema 的
 *       {@code [min_input, max_input]} 区间内；</li>
 *   <li><b>属性合法性</b>：节点用到的属性名在该形态下是否被官方 schema 声明；</li>
 *   <li><b>官方 Verify</b>：直接调用 {@code OpSchema.Verify(NodeProto)}，
 *       把 ONNX 官方自己的判定结果也纳入报告。</li>
 * </ol>
 *
 * <p>第 4 条是关键：官方 {@code Verify} 会做类型检查、属性必填检查、
 * 单态性检查等，本类不重复实现，直接复用。</p>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * ONNXSchemaValidator v = new ONNXSchemaValidator();
 * System.out.println(v.validate("/tmp/model.onnx"));
 * if (!v.validate("/tmp/model.onnx").isValid()) { ... }
 * }</pre>
 *
 * @see ONNXSchemaRegistry
 */
public final class ONNXSchemaValidator {

    /** 一次校验的结果。 */
    public static final class Result {
        private final boolean valid;
        private final int nodeCount;
        private final int errorCount;
        private final int warningCount;
        private final List<String> errors;
        private final List<String> warnings;
        private final String report;

        Result(boolean valid, int nodeCount, int errorCount, int warningCount,
               List<String> errors, List<String> warnings, String report) {
            this.valid = valid;
            this.nodeCount = nodeCount;
            this.errorCount = errorCount;
            this.warningCount = warningCount;
            this.errors = errors;
            this.warnings = warnings;
            this.report = report;
        }

        /** 是否完全没有错误（警告不影响）。 */
        public boolean isValid() { return valid; }

        public int getNodeCount() { return nodeCount; }

        public int getErrorCount() { return errorCount; }

        public int getWarningCount() { return warningCount; }

        public List<String> getErrors() { return errors; }

        public List<String> getWarnings() { return warnings; }

        /** 完整的中文校验报告。 */
        public String getReport() { return report; }

        @Override
        public String toString() { return report; }
    }

    private final ONNXSchemaRegistry registry;

    public ONNXSchemaValidator() {
        this(ONNXSchemaRegistry.getInstance());
    }

    public ONNXSchemaValidator(ONNXSchemaRegistry registry) {
        this.registry = registry != null ? registry : ONNXSchemaRegistry.getInstance();
    }

    // -----------------------------------------------------------------
    // 模型校验
    // -----------------------------------------------------------------

    /** 校验一个 ONNX 模型文件。 */
    public Result validate(String modelPath) {
        File f = new File(modelPath);
        if (!f.exists()) {
            String msg = "[ONNX schema 校验] 模型不存在: " + modelPath;
            return new Result(false, 0, 1, 0,
                    java.util.Collections.singletonList(msg),
                    java.util.Collections.emptyList(), msg + "\n");
        }
        try {
            return validate(Files.readAllBytes(f.toPath()));
        } catch (Exception e) {
            String msg = "[ONNX schema 校验] 读取模型失败: " + e;
            return new Result(false, 0, 1, 0,
                    java.util.Collections.singletonList(msg),
                    java.util.Collections.emptyList(), msg + "\n");
        }
    }

    /** 校验一份 ONNX ModelProto 字节。 */
    public Result validate(byte[] modelBytes) {
        List<String> errors = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        StringBuilder sb = new StringBuilder();

        ModelProto model = new ModelProto();
        if (!model.ParseFromString(new BytePointer(modelBytes))) {
            String msg = "模型 protobuf 解析失败";
            errors.add(msg);
            return new Result(false, 0, 1, 0, errors, warnings, msg + "\n");
        }

        // opset_import：域 -> 版本
        Map<String, Integer> opsets = new LinkedHashMap<>();
        for (int i = 0; i < model.opset_import_size(); i++) {
            OperatorSetIdProto o = model.opset_import(i);
            String dom = o.domain() != null && !o.domain().isNull()
                    ? o.domain().getString() : ONNXSchemaRegistry.DOMAIN_ONNX;
            if (dom.isEmpty()) {
                dom = ONNXSchemaRegistry.DOMAIN_ONNX;
            }
            opsets.put(dom, (int) o.version());
        }
        int defaultOpset = opsets.getOrDefault(
                ONNXSchemaRegistry.DOMAIN_ONNX, 0);

        GraphProto g = model.graph();
        if (g == null || g.isNull()) {
            String msg = "模型里没有 graph";
            errors.add(msg);
            return new Result(false, 0, 1, 0, errors, warnings, msg + "\n");
        }

        sb.append("\n================ ONNX Schema 模型校验 ================\n");
        sb.append("producer   : ").append(model.has_producer_name()
                ? model.producer_name().getString() : "(未声明)").append('\n');
        sb.append("ir_version : ").append(model.ir_version()).append('\n');
        sb.append("opset      : ").append(opsetString(opsets)).append('\n');
        sb.append("节点数     : ").append(g.node_size()).append('\n');
        sb.append("----------------------------------------------------\n");

        int nodeCount = g.node_size();
        for (int i = 0; i < g.node_size(); i++) {
            NodeProto node = g.node(i);
            String opType = node.op_type().getString();
            String dom = node.domain() != null && !node.domain().isNull()
                    ? node.domain().getString() : "";
            if (dom.isEmpty()) {
                dom = ONNXSchemaRegistry.DOMAIN_ONNX;
            }
            int opset = opsets.getOrDefault(dom, defaultOpset);
            String nodeName = node.name() != null && !node.name().isNull()
                    ? node.name().getString() : (opType + "_" + i);

            ONNXOpSchema schema = registry.lookup(opType, opset, dom);
            if (schema == null) {
                // contrib 域（如 com.microsoft::MatMulNBits）不在官方 schema 里，
                // 属于 ONNX Runtime 的私有算子，只做提示不算错误。
                if (ONNXSchemaRegistry.DOMAIN_COM_MICROSOFT.equals(dom)) {
                    warnings.add(nodeName + ": contrib 算子 " + dom + "::" + opType
                            + " 不在官方 schema 中（由 ONNX Runtime 提供实现）");
                    sb.append(String.format("  %-28s %-18s ~ contrib 算子%n",
                            opType, dom));
                    continue;
                }
                errors.add(nodeName + ": schema 里没有算子 " + dom + "::" + opType);
                sb.append(String.format("  %-28s %-18s ✗ 无此算子%n", opType, dom));
                continue;
            }

            // 1) 类级绑定：这个节点对应哪个 javacpp 胶水类、映射到哪个 ATen 算子。
            //    走 ONNXOpClassMapping（用 Class<?> 做 key，编译期已校验），
            //    而不是拿字符串去猜。
            ONNXOpClassMapping.Entry binding =
                    ONNXOpClassMapping.forOp(opType, opset, dom);
            String glueName = binding == null ? "(无)" : binding.getGlueClass().getSimpleName();
            String atenName = binding == null ? "(无)" : binding.getAtenOp();
            if (binding == null) {
                warnings.add(nodeName + ": 算子 " + dom + "::" + opType
                        + " 没有对应的胶水类绑定");
            } else if (binding.getRule() == null) {
                warnings.add(nodeName + ": 算子 " + dom + "::" + opType
                        + "（胶水类 " + glueName + "）没有 ATen 映射");
            }

            // 1) opset 是否够新
            if (schema.getSinceVersion() > opset) {
                errors.add(nodeName + ": 算子 " + opType + " 需要 opset "
                        + schema.getSinceVersion() + "，模型声明 opset " + opset);
                sb.append(String.format("  %-28s %-18s ✗ 需要 opset %d%n",
                        opType, dom, schema.getSinceVersion()));
                continue;
            }

            // 2) 输入 / 输出个数
            int nIn = node.input_size();
            int nOut = node.output_size();
            if (!schema.acceptsInputCount(nIn)) {
                errors.add(nodeName + ": 算子 " + opType + " 输入个数 " + nIn
                        + " 不在允许范围 [" + schema.getMinInputs() + ", "
                        + (schema.getMaxInputs() < 0 ? "inf" : schema.getMaxInputs())
                        + "]");
            }
            if (!schema.acceptsOutputCount(nOut)) {
                errors.add(nodeName + ": 算子 " + opType + " 输出个数 " + nOut
                        + " 不在允许范围 [" + schema.getMinOutputs() + ", "
                        + (schema.getMaxOutputs() < 0 ? "inf" : schema.getMaxOutputs())
                        + "]");
            }

            // 3) 属性合法性
            List<String> badAttrs = new ArrayList<>();
            for (int a = 0; a < node.attribute_size(); a++) {
                AttributeProto attr = node.attribute(a);
                if (attr == null || attr.isNull()) {
                    continue;
                }
                String an = attr.name() != null && !attr.name().isNull()
                        ? attr.name().getString() : "?";
                if (!schema.getAttributes().isEmpty() && !schema.hasAttribute(an)) {
                    badAttrs.add(an);
                }
            }
            if (!badAttrs.isEmpty()) {
                errors.add(nodeName + ": 算子 " + opType + " 出现未定义属性 "
                        + badAttrs + "（合法属性: " + schema.getAttributes() + "）");
            }

            // 4) 官方 Verify（按模型声明的 opset 取对应形态的 schema）
            String verifyError = officialVerify(schema, node, opset);
            if (verifyError != null) {
                errors.add(nodeName + ": 官方 Verify 失败: " + verifyError);
            }

            boolean bad = !schema.acceptsInputCount(nIn)
                    || !schema.acceptsOutputCount(nOut)
                    || !badAttrs.isEmpty()
                    || verifyError != null;
            sb.append(String.format("  %-28s %-18s %s  %s -> %s%n", opType, dom,
                    bad ? "✗" : "✓", glueName, atenName));
        }

        sb.append("----------------------------------------------------\n");
        sb.append("错误 ").append(errors.size())
          .append(" 条，警告 ").append(warnings.size()).append(" 条\n");
        for (String e : errors) {
            sb.append("  [错误] ").append(e).append('\n');
        }
        for (String w : warnings) {
            sb.append("  [警告] ").append(w).append('\n');
        }
        sb.append(errors.isEmpty()
                ? "结论：模型内所有算子均通过官方 ONNX schema 校验。\n"
                : "结论：模型存在 " + errors.size() + " 处 schema 不合规。\n");
        sb.append("==============================================\n");

        return new Result(errors.isEmpty(), nodeCount, errors.size(),
                warnings.size(), errors, warnings, sb.toString());
    }

    /**
     * 调用官方 {@code OpSchema::Verify(NodeProto)}。
     *
     * <p>官方 Verify 内部会抛 C++ 异常（onnx::ValidationError），JavaCPP
     * 默认把 C++ 异常转成 RuntimeException，这里捕获后转成错误文本。</p>
     *
     * <h3>★ 必须按模型声明的 opset 取 schema ★</h3>
     *
     * <p>{@code OpSchemaRegistry::Schema(op, domain)} 取的是该算子的
     * <b>最新形态</b>（当前是 opset 18+），而节点的合法性取决于
     * <b>模型声明的那个 opset</b>。两者不一致会误判：</p>
     *
     * <p>典型例子是 {@code ReduceMean}：</p>
     * <ul>
     *   <li>opset 13~17：{@code axes} 是<b>属性</b>，合法属性 = [axes, keepdims]；</li>
     *   <li>opset 18+：{@code axes} 改成<b>可选输入</b>，
     *       合法属性 = [noop_with_empty_axes, keepdims]。</li>
     * </ul>
     *
     * <p>用一个 opset 17 的模型（{@code ReduceMean(x, axes=[2], keepdims=1)}）
     * 去做 opset 18 的 schema 校验，就会得到：</p>
     * <pre>
     *   Unrecognized attribute: axes for operator ReduceMean
     * </pre>
     *
     * <p>而这恰恰是<b>完全合法</b>的 opset 17 模型 —— 于是 26 个模型被误判为
     * 「schema 不合规」，而 Python 官方 {@code onnx.checker} 全量通过。</p>
     *
     * <p>所以这里必须用带 opset 参数的重载
     * {@code GetSchema(op, opset, domain)}。</p>
     *
     * @param opset 模型为该节点所在域声明的 opset 版本
     */
    private String officialVerify(ONNXOpSchema snapshot, NodeProto node, int opset) {
        try {
            String opType = node.op_type().getString();
            String domain = node.domain() != null && !node.domain().isNull()
                    ? node.domain().getString() : "";
            // 用原生 schema 直接做校验（不走 Java 快照，避免丢失原生语义）。
            // ★ 关键：按模型声明的 opset 取对应形态，而不是最新形态。
            //
            // GetSchema 是 ISchemaRegistry 的**实例**方法，得先拿注册表单例。
            org.bytedeco.onnx.ISchemaRegistry reg =
                    org.bytedeco.onnx.OpSchemaRegistry.Instance();
            org.bytedeco.onnx.OpSchema nativeSchema =
                    reg.GetSchema(opType, opset, domain);
            if (nativeSchema == null || nativeSchema.isNull()) {
                // 该 opset 下没有这个形态，退回到「任意版本」再试一次；
                // 还拿不到就说明算子不存在，已经在上面报过了。
                nativeSchema = org.bytedeco.onnx.OpSchemaRegistry.Schema(opType, domain);
            }
            if (nativeSchema == null || nativeSchema.isNull()) {
                return null;  // 算子不存在，已经在上面报过了
            }
            nativeSchema.Verify(node);
            return null;
        } catch (Throwable t) {
            String msg = t.getMessage();
            if (msg == null || msg.isEmpty()) {
                msg = t.getClass().getSimpleName();
            }
            return msg;
        }
    }

    private static String opsetString(Map<String, Integer> opsets) {
        if (opsetS_empty(opsets)) {
            return "(未声明)";
        }
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Integer> e : opsets.entrySet()) {
            if (sb.length() > 0) {
                sb.append(", ");
            }
            sb.append(e.getKey()).append('=').append(e.getValue());
        }
        return sb.toString();
    }

    private static boolean opsetS_empty(Map<String, Integer> m) {
        return m == null || m.isEmpty();
    }

    // -----------------------------------------------------------------
    // 与 C++ 侧实现的交叉校验
    // -----------------------------------------------------------------

    /**
     * 交叉校验：Java 侧查到的官方 schema vs C++ 侧翻译器的实现清单。
     *
     * @param sourceRoot 项目根目录（含 {@code src/main/resources/...}）
     * @return 中文报告
     */
    public static String crossCheck(String sourceRoot) {
        File mapFile = new File(sourceRoot,
                "src/main/resources/org/bytedeco/pytorch/include/onnx_op_map.h");
        File implFile = new File(sourceRoot,
                "src/main/resources/org/bytedeco/pytorch/include/onnx_import_impl.h");

        java.util.Set<String> cppImplemented = new java.util.TreeSet<>();
        collectPatterns(mapFile,
                "\\{\"([A-Za-z0-9_]+)\",\\s*\"[^\"]+\",\\s*OpKind::[A-Z_]+\\}",
                cppImplemented);
        collectPatterns(implFile, "op\\s*==\\s*\"([A-Za-z0-9_]+)\"",
                cppImplemented);

        ONNXSchemaRegistry reg = ONNXSchemaRegistry.getInstance();
        StringBuilder sb = new StringBuilder();
        sb.append("\n================ ONNX Schema 交叉校验 ================\n");
        sb.append("官方 schema 算子数（ai.onnx 最新形态） : ")
          .append(reg.listOperators(ONNXSchemaRegistry.DOMAIN_ONNX).size()).append('\n');
        sb.append("C++ 翻译器已实现算子数                 : ")
          .append(cppImplemented.size()).append('\n');
        sb.append("Java 映射表条目数                     : ")
          .append(ONNXAtenOpMap.size()).append('\n');

        List<String> javaMissingInCpp = new ArrayList<>();
        for (String op : ONNXAtenOpMap.rules().keySet()) {
            if (!cppImplemented.contains(op)) {
                javaMissingInCpp.add(op);
            }
        }
        List<String> cppMissingInJava = new ArrayList<>();
        for (String op : cppImplemented) {
            if (!ONNXAtenOpMap.isSupported(op)) {
                cppMissingInJava.add(op);
            }
        }
        sb.append("Java 表有但 C++ 未实现 : ").append(javaMissingInCpp.size()).append('\n');
        sb.append("C++ 有但 Java 表没有   : ").append(cppMissingInJava.size()).append('\n');
        if (!javaMissingInCpp.isEmpty()) {
            sb.append("  Java 表有但 C++ 未实现: ").append(javaMissingInCpp).append('\n');
        }
        if (!cppMissingInJava.isEmpty()) {
            sb.append("  C++ 有但 Java 表没有  : ").append(cppMissingInJava).append('\n');
        }
        sb.append("======================================================\n");
        return sb.toString();
    }

    private static void collectPatterns(File f, String regex,
                                        java.util.Set<String> out) {
        if (f == null || !f.exists()) {
            return;
        }
        try {
            String text = new String(Files.readAllBytes(f.toPath()),
                    StandardCharsets.UTF_8);
            java.util.regex.Matcher m =
                    java.util.regex.Pattern.compile(regex).matcher(text);
            while (m.find()) {
                out.add(m.group(1));
            }
        } catch (Exception e) {
            System.err.println("[ONNX schema 交叉校验] 读取 " + f + " 失败: " + e);
        }
    }
}
