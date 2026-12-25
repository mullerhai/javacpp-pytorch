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
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.onnx.AttributeProto;
import org.bytedeco.onnx.GraphProto;
import org.bytedeco.onnx.ModelProto;
import org.bytedeco.onnx.NodeProto;
import org.bytedeco.onnx.OperatorSetIdProto;
import org.bytedeco.pytorch.nn.Module;

/**
 * ONNX 导入 / 导出 / 加载 / 推理的<b>统一 schema 映射入口</b>。
 *
 * <h2>职责</h2>
 *
 * <p>本类是 Java 侧唯一的 ONNX 算子 schema 门面，把四条通路都接到
 * 同一份官方 schema（{@code org.bytedeco:onnx}）上：</p>
 * <ol>
 *   <li><b>导出</b>：{@link #validateExport(byte[])} —— 导出后立即用官方
 *       schema 校验产出的图，提前发现 {@code INVALID_GRAPH}；</li>
 *   <li><b>导入</b>：{@link #checkImportable(String)} —— 判断一个 ONNX 模型
 *       能否被自研翻译器（{@code onnx_import_impl.h}）处理；</li>
 *   <li><b>加载</b>：{@link #validate(String)} —— 加载前校验；</li>
 *   <li><b>推理</b>：{@link #describe(String)} —— 推理前的算子清单 / 类型
 *       约束速查。</li>
 * </ol>
 *
 * <h2>与 C++ 转换器的关系</h2>
 *
 * <p>C++ 的 {@code onnx_aten_converter.h}（ATen → ONNX）与
 * {@code onnx_import_impl.h}（ONNX → ATen）<b>原样保留</b>，
 * 它们是真正干活的图构造器；本类只负责 Java 侧的 schema 映射、校验与查询，
 * 数据全部来自 JavaCPP onnx preset 的官方 C++ schema 注册表，
 * 所以「Java 查到的」与「C++ 转换时用的」是同一份语义。</p>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * // 导出后校验
 * byte[] onnx = ONNXExporter.export(m, inputs, opts);
 * ONNXSchemaMapper.getInstance().validateExport(onnx);
 *
 * // 加载前校验
 * ONNXSchemaMapper.getInstance().validate("model.onnx");
 * }</pre>
 *
 * @see ONNXSchemaRegistry
 * @see ONNXSchemaValidator
 * @see ONNXAtenOpMap
 */
public final class ONNXSchemaMapper {

    private static volatile ONNXSchemaMapper instance;

    private final ONNXSchemaRegistry registry;
    private final ONNXSchemaValidator validator;

    private ONNXSchemaMapper() {
        this.registry = ONNXSchemaRegistry.getInstance();
        this.validator = new ONNXSchemaValidator(this.registry);
    }

    /** 获取全局单例。 */
    public static ONNXSchemaMapper getInstance() {
        if (instance == null) {
            synchronized (ONNXSchemaMapper.class) {
                if (instance == null) {
                    instance = new ONNXSchemaMapper();
                }
            }
        }
        return instance;
    }

    /** 底层 schema 注册表。 */
    public ONNXSchemaRegistry getRegistry() { return registry; }

    /** 底层校验器。 */
    public ONNXSchemaValidator getValidator() { return validator; }

    // -----------------------------------------------------------------
    // 1) 导出通路
    // -----------------------------------------------------------------

    /**
     * 校验刚导出的 ONNX 字节。
     *
     * <p>导出后立刻做一次官方 schema 校验，是把「导出成功但模型加载时
     * 才报 {@code INVALID_GRAPH}」这类问题提前到导出现场的唯一办法。</p>
     *
     * @param onnxBytes 导出的 ModelProto 字节
     * @return 校验结果
     */
    public ONNXSchemaValidator.Result validateExport(byte[] onnxBytes) {
        return validator.validate(onnxBytes);
    }

    /**
     * 导出后校验，失败直接抛异常。
     *
     * @param onnxBytes 导出的 ModelProto 字节
     * @throws IllegalStateException 校验不通过时抛出，消息里带完整报告
     */
    public void requireValidExport(byte[] onnxBytes) {
        ONNXSchemaValidator.Result r = validator.validate(onnxBytes);
        if (!r.isValid()) {
            throw new IllegalStateException(
                    "[ONNX 导出校验] 导出的模型不符合官方 ONNX schema:\n" + r.getReport());
        }
    }

    // -----------------------------------------------------------------
    // 2) 导入通路
    // -----------------------------------------------------------------

    /**
     * 判断一个 ONNX 模型能否被自研翻译器（{@code onnx_import_impl.h}）处理。
     *
     * <p>判据是「图里出现的每个算子，都在 Java 侧的 ONNX→ATen 映射表里
     * （即 C++ 侧有实现）」。不能处理的算子会被列出来。</p>
     *
     * @param modelPath .onnx 文件路径
     * @return 中文报告
     */
    public String checkImportable(String modelPath) {
        File f = new File(modelPath);
        if (!f.exists()) {
            return "[ONNX 导入检查] 模型不存在: " + modelPath + "\n";
        }
        try {
            ModelProto model = new ModelProto();
            byte[] bytes = Files.readAllBytes(f.toPath());
            if (!model.ParseFromString(new BytePointer(bytes))) {
                return "[ONNX 导入检查] 模型解析失败: " + modelPath + "\n";
            }
            GraphProto g = model.graph();
            if (g == null || g.isNull()) {
                return "[ONNX 导入检查] 模型里没有 graph: " + modelPath + "\n";
            }
            Set<String> unsupported = new LinkedHashSet<>();
            Set<String> used = new LinkedHashSet<>();
            for (int i = 0; i < g.node_size(); i++) {
                NodeProto n = g.node(i);
                String op = n.op_type().getString();
                used.add(op);
                if (!ONNXAtenOpMap.isSupported(op)) {
                    unsupported.add(op);
                }
            }
            StringBuilder sb = new StringBuilder();
            sb.append("\n======== ONNX 导入可行性检查 ========\n");
            sb.append("模型      : ").append(modelPath).append('\n');
            sb.append("节点数    : ").append(g.node_size()).append('\n');
            sb.append("算子种类  : ").append(used.size()).append('\n');
            sb.append("自研翻译器可处理 : ")
              .append(used.size() - unsupported.size()).append(" / ").append(used.size()).append('\n');
            if (!unsupported.isEmpty()) {
                sb.append("不支持的算子（自研翻译器缺实现，仍可用原生 ONNX Runtime 跑）:\n");
                for (String u : unsupported) {
                    sb.append("  - ").append(u).append('\n');
                }
            } else {
                sb.append("全部算子均可由自研翻译器处理。\n");
            }
            sb.append("=====================================\n");
            return sb.toString();
        } catch (Exception e) {
            return "[ONNX 导入检查] 解析模型失败: " + e + "\n";
        }
    }

    // -----------------------------------------------------------------
    // 3) 加载通路
    // -----------------------------------------------------------------

    /** 加载前校验一个模型文件。 */
    public ONNXSchemaValidator.Result validate(String modelPath) {
        return validator.validate(modelPath);
    }

    /** 加载前校验，失败直接抛异常。 */
    public void requireValid(String modelPath) {
        ONNXSchemaValidator.Result r = validator.validate(modelPath);
        if (!r.isValid()) {
            throw new IllegalStateException(
                    "[ONNX 加载校验] 模型不符合官方 ONNX schema:\n" + r.getReport());
        }
    }

    // -----------------------------------------------------------------
    // 4) 推理通路
    // -----------------------------------------------------------------

    /**
     * 打印一个模型里的算子清单与各算子的输入 / 输出类型约束。
     *
     * <p>推理出问题时，用它可以快速确认「这个算子在当前 opset 下到底
     * 期望什么 dtype」。</p>
     *
     * @param modelPath .onnx 文件路径
     * @return 中文描述
     */
    public String describe(String modelPath) {
        File f = new File(modelPath);
        if (!f.exists()) {
            return "[ONNX 算子清单] 模型不存在: " + modelPath + "\n";
        }
        try {
            ModelProto model = new ModelProto();
            byte[] bytes = Files.readAllBytes(f.toPath());
            if (!model.ParseFromString(new BytePointer(bytes))) {
                return "[ONNX 算子清单] 模型解析失败: " + modelPath + "\n";
            }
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
            GraphProto g = model.graph();
            Map<String, Integer> counts = new LinkedHashMap<>();
            for (int i = 0; i < g.node_size(); i++) {
                counts.merge(g.node(i).op_type().getString(), 1, Integer::sum);
            }
            StringBuilder sb = new StringBuilder();
            sb.append("\n======== ONNX 算子清单 ========\n");
            sb.append("模型   : ").append(modelPath).append('\n');
            sb.append("opset  : ").append(opsetString(opsets)).append('\n');
            sb.append("算子种类: ").append(counts.size()).append('\n');
            sb.append("------------------------------------\n");
            for (Map.Entry<String, Integer> e : counts.entrySet()) {
                ONNXOpSchema s = registry.find(e.getKey());
                sb.append(String.format("  %-24s x%-5d", e.getKey(), e.getValue()));
                if (s == null) {
                    sb.append("  (官方 schema 无此算子)\n");
                } else {
                    sb.append("  since=").append(s.getSinceVersion())
                      .append("  输入=").append(s.getInputs())
                      .append("  属性=").append(s.getAttributes()).append('\n');
                }
            }
            sb.append("===============================\n");
            return sb.toString();
        } catch (Exception e) {
            return "[ONNX 算子清单] 解析模型失败: " + e + "\n";
        }
    }

    /**
     * 列出某个算子在指定 opset 下允许的属性名 —— 导出自定义算子时用来核对。
     */
    public Set<String> allowedAttributes(String opType, int opset, String domain) {
        ONNXOpSchema s = registry.lookup(opType, opset, domain);
        return s == null ? java.util.Collections.emptySet() : s.getAttributes();
    }

    /**
     * 列出某个算子在指定 opset 下允许的输入个数区间。
     */
    public int[] allowedInputCount(String opType, int opset, String domain) {
        ONNXOpSchema s = registry.lookup(opType, opset, domain);
        return s == null ? null
                : new int[]{s.getMinInputs(), s.getMaxInputs()};
    }

    private static String opsetString(Map<String, Integer> opsets) {
        if (opsets == null || opsets.isEmpty()) {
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
}
