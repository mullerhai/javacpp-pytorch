/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2.0, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.c10.*;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.jit.*;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper;

/**
 * ONNX 导出器 —— <b>C++ 与 Java 两条通路并行</b>。
 *
 * <h2>两套导出能力</h2>
 *
 * <p>本类同时提供两种导出实现，能力<b>并行可用</b>、互不干扰：</p>
 * <table border="1">
 *   <caption>两条导出通路的分工</caption>
 *   <tr><th></th><th>C++ 通路</th><th>Java 通路</th></tr>
 *   <tr><td>实现</td>
 *       <td>{@code onnx_aten_converter.h}（6385 行）+ libtorch
 *           {@code export_onnx()}</td>
 *       <td>{@link Translator}（纯 Java）+ javacpp
 *           {@code org.bytedeco:onnx} 的 {@link ModelProto}</td></tr>
 *   <tr><td>算子覆盖</td><td>极广（含大量特殊算子分支）</td>
 *       <td>受 {@link org.bytedeco.pytorch.onnx.schema.ONNXAtenToOnnxMap}
 *           约束，逐个节点按官方 schema 生成</td></tr>
 *   <tr><td>schema 依据</td><td>C++ 头文件静态表</td>
 *       <td><b>javacpp onnx preset 的官方 {@code OpSchemaRegistry}
 *           + 634 个胶水类</b></td></tr>
 *   <tr><td>特殊能力</td><td>external data、量化、动态 shape 改写</td>
 *       <td>导出即校验、逐节点可追溯到胶水类</td></tr>
 *   <tr><td>适合场景</td><td>生产导出、需要完整算子覆盖</td>
 *       <td>schema 一致性优先、需要逐算子审计</td></tr>
 * </table>
 *
 * <h2>后端选择</h2>
 *
 * <p>用 {@link Backend} 枚举选择，两条通路<b>默认值都是可用</b>：</p>
 * <pre>{@code
 * // 显式走 C++ 通路
 * byte[] a = ONNXJavaExporter.exportCpp(module, inputs, opts);
 *
 * // 显式走 Java 通路
 * byte[] b = ONNXJavaExporter.exportJava(module, inputs, opts);
 *
 * // 按后端选择（默认 JAVA，见 setDefaultBackend）
 * byte[] c = ONNXJavaExporter.export(module, inputs, opts, Backend.JAVA);
 *
 * // 两条都跑，比对产物（回归测试用）
 * ONNXJavaExporter.CompareResult r = ONNXJavaExporter.exportBoth(module, inputs, opts);
 * }</pre>
 *
 * <h2>默认后端</h2>
 *
 * <p>{@link #setDefaultBackend(Backend)} 可改全局默认，
 * 默认是 {@link Backend#JAVA} —— 走 javacpp onnx preset 的官方 schema，
 * 算子映射有 634 个胶水类做编译期保障。</p>
 *
 * @see ONNXExporter
 * @see Translator
 */
public final class ONNXJavaExporter {

    /** 导出后端。 */
    public enum Backend {
        /** C++ 通路：{@code onnx_aten_converter.h} + libtorch export_onnx。 */
        CPP("C++ (onnx_aten_converter.h)"),
        /** Java 通路：javacpp onnx preset 的官方 schema + 纯 Java 翻译。 */
        JAVA("Java (javacpp onnx 官方 schema)");

        private final String display;

        Backend(String display) {
            this.display = display;
        }

        /** 中文显示名。 */
        public String getDisplay() { return display; }
    }

    private static volatile Backend defaultBackend = Backend.JAVA;

    private ONNXJavaExporter() { }

    /**
     * 设置全局默认导出后端。
     *
     * <p>默认是 {@link Backend#JAVA}。</p>
     *
     * @param backend 后端；null 视为 {@link Backend#JAVA}
     */
    public static void setDefaultBackend(Backend backend) {
        defaultBackend = backend == null ? Backend.JAVA : backend;
    }

    /** 当前全局默认导出后端。 */
    public static Backend getDefaultBackend() {
        return defaultBackend;
    }

    // ==================================================================
    // 1. 统一入口（按后端分派）
    // ==================================================================

    /**
     * 用默认后端导出 eager 模块。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return ONNX ModelProto 字节
     */
    public static byte[] export(Module module, Tensor[] exampleInputs, ExportOptions options) {
        return export(module, exampleInputs, options, defaultBackend);
    }

    /**
     * 用指定后端导出 eager 模块。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param backend       后端；null 视为默认后端
     * @return ONNX ModelProto 字节
     */
    public static byte[] export(Module module, Tensor[] exampleInputs,
                                ExportOptions options, Backend backend) {
        Backend b = backend == null ? defaultBackend : backend;
        return b == Backend.CPP
                ? exportCpp(module, exampleInputs, options)
                : exportJava(module, exampleInputs, options);
    }

    /**
     * 用指定后端导出 TorchScript 模块。
     *
     * @param module        TorchScript 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param backend       后端；null 视为默认后端
     * @return ONNX ModelProto 字节
     */
    public static byte[] export(JitModule module, Tensor[] exampleInputs,
                                ExportOptions options, Backend backend) {
        Backend b = backend == null ? defaultBackend : backend;
        return b == Backend.CPP
                ? exportCpp(module, exampleInputs, options)
                : exportJava(module, exampleInputs, options);
    }

    // ==================================================================
    // 2. C++ 通路（原 ONNXExporter 能力，完整保留）
    // ==================================================================

    /**
     * <b>C++ 通路</b>：导出 eager 模块（走 {@code onnx_aten_converter.h}）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return ONNX ModelProto 字节
     */
    public static byte[] exportCpp(Module module, Tensor[] exampleInputs,
                                   ExportOptions options) {
        return ONNXExporter.export(module, exampleInputs, options);
    }

    /**
     * <b>C++ 通路</b>：导出 TorchScript 模块（走 {@code onnx_aten_converter.h}）。
     *
     * @param module        TorchScript 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return ONNX ModelProto 字节
     */
    public static byte[] exportCpp(JitModule module, Tensor[] exampleInputs,
                                   ExportOptions options) {
        return ONNXExporter.export(module, exampleInputs, options);
    }

    /**
     * <b>C++ 通路</b>：导出 eager 模块到文件。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param file          目标文件
     * @return 目标文件
     * @throws IOException 写文件失败
     */
    public static File exportCppToFile(Module module, Tensor[] exampleInputs,
                                       ExportOptions options, File file) throws IOException {
        return ONNXExporter.exportToFile(module, exampleInputs, options, file);
    }

    /**
     * <b>C++ 通路</b>：导出 TorchScript 模块到文件。
     *
     * @param module        TorchScript 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param file          目标文件
     * @return 目标文件
     * @throws IOException 写文件失败
     */
    public static File exportCppToFile(JitModule module, Tensor[] exampleInputs,
                                       ExportOptions options, File file) throws IOException {
        return ONNXExporter.exportToFile(module, exampleInputs, options, file);
    }

    /**
     * <b>C++ 通路</b>：打印转换后的 ONNX 图（调试用）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return 图的可读形式
     */
    public static String graphStringCpp(Module module, Tensor[] exampleInputs,
                                        ExportOptions options) {
        return ONNXExporter.graphString(module, exampleInputs, options);
    }

    /**
     * <b>C++ 通路</b>：打印转换后的 ONNX 图（调试用）。
     *
     * @param module  TorchScript 模块
     * @param options 导出选项
     * @return 图的可读形式
     */
    public static String graphStringCpp(JitModule module, ExportOptions options) {
        return ONNXExporter.graphString(module, options);
    }

    // ==================================================================
    // 3. Java 通路（javacpp onnx preset 官方 schema）
    // ==================================================================

    /**
     * <b>Java 通路</b>：导出 eager 模块（纯 Java 翻译 + 官方 schema 校验）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return ONNX ModelProto 字节
     */
    public static byte[] exportJava(Module module, Tensor[] exampleInputs,
                                    ExportOptions options) {
        return exportJavaWithReport(module, exampleInputs, options).getBytes();
    }

    /**
     * <b>Java 通路</b>：导出 TorchScript 模块（纯 Java 翻译 + 官方 schema 校验）。
     *
     * @param module        TorchScript 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return ONNX ModelProto 字节
     */
    public static byte[] exportJava(JitModule module, Tensor[] exampleInputs,
                                    ExportOptions options) {
        return exportJavaWithReport(module, exampleInputs, options).getBytes();
    }

    /**
     * <b>Java 通路</b>：导出 eager 模块并带回诊断信息。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return 导出结果
     */
    public static Result exportJavaWithReport(Module module, Tensor[] exampleInputs,
                                              ExportOptions options) {
        return exportJavaWithReport(module, exampleInputs, options, null);
    }

    /**
     * <b>Java 通路</b>：导出 eager 模块并带回诊断信息（可开外部数据）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param modelFileName 模型文件名（用于推导外部数据文件名）；可为 {@code null}
     * @return 导出结果
     */
    public static Result exportJavaWithReport(Module module, Tensor[] exampleInputs,
                                              ExportOptions options,
                                              String modelFileName) {
        ExportOptions o = options != null ? options : new ExportOptions();
        List<String> warnings = new ArrayList<>();
        List<String> unmapped = new ArrayList<>();

        Translator t = new Translator(o, warnings, unmapped);

        // ---- 外部数据（必须在写权重之前开启）----
        String dataFileName = null;
        if (o.useExternalData) {
            dataFileName = resolveExternalDataFileName(o, modelFileName);
            t.enableExternalData(dataFileName, o.externalDataThreshold);
        }

        // ---- 图输入 ----
        addGraphInputs(t, o, exampleInputs);

        // ---- 翻译 ATen 图 ----
        //
        // 用 ONNXExporter.script() 把 eager 模块转成 TorchScript 模块，
        // 再从它的 forward 图逐节点翻译。
        //
        // ★ script() 的图有两个特点，Translator 都有对应处理 ★
        //   1. inputs() 是 [self, argument_0, ...] —— self 是 ClassType
        //      输入，不是张量。Translator 用 isSelfInput() 跳过它，
        //      张量输入从下标 1 开始绑定。
        //   2. addmm 被规范化成 aten::linear(x, w, b)，权重布局是
        //      [out, in]。ONNX 的 MatMul 要 [in, out]，
        //      Translator 用 transposeInitializer() 在初始化器层面转置。
        JitModule jit = ONNXExporter.script(module, exampleInputs, "OnnxExportModule");
        int nodeCount = t.translateForwardGraph(jit);

        // ---- 图输出 ----
        for (String n : resolveGraphOutputs(t, o)) {
            addGraphOutput(t, o, n);
        }

        // ---- 组装 ModelProto ----
        byte[] bytes = assembleModel(t, o);

        // ---- 导出后校验 ----
        validateIfRequested(bytes, o);

        return new Result(bytes, nodeCount, warnings, unmapped,
                dataFileName, t.externalDataBytes());
    }

    /**
     * <b>Java 通路</b>：导出 TorchScript 模块并带回诊断信息。
     *
     * <p>权重取自 {@code weightSource}（通常是 eager 模块）——
     * {@code JitModule.parameters()} 的迭代器在 Java 侧会 SIGSEGV。</p>
     *
     * @param module        TorchScript 模块（提供 ATen 图）
     * @param weightSource  权重来源（eager 模块）；null 则不导出权重
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return 导出结果
     */
    public static Result exportJavaWithReport(JitModule module,
                                              org.bytedeco.pytorch.nn.Module weightSource,
                                              Tensor[] exampleInputs,
                                              ExportOptions options) {
        ExportOptions o = options != null ? options : new ExportOptions();
        List<String> warnings = new ArrayList<>();
        List<String> unmapped = new ArrayList<>();

        Translator t = new Translator(o, warnings, unmapped);

        // ---- 外部数据（必须在写权重之前开启）----
        String dataFileName = null;
        if (o.useExternalData) {
            dataFileName = resolveExternalDataFileName(o, null);
            t.enableExternalData(dataFileName, o.externalDataThreshold);
        }

        // ---- 权重（initializer）----
        int initCount = 0;
        if (weightSource != null) {
            initCount = t.exportModuleWeights(weightSource);
        }
        if (o.verbose) {
            System.out.println("[Java ONNX 导出] 初始化器: " + initCount + " 个");
        }

        // ---- 图输入 ----
        addGraphInputs(t, o, exampleInputs);

        // ---- 翻译 ATen 图 ----
        int nodeCount = t.translateForwardGraph(module);

        // ---- 图输出 ----
        for (String n : resolveGraphOutputs(t, o)) {
            addGraphOutput(t, o, n);
        }

        // ---- 组装 ModelProto ----
        byte[] bytes = assembleModel(t, o);

        // ---- 导出后校验 ----
        validateIfRequested(bytes, o);

        return new Result(bytes, nodeCount, warnings, unmapped,
                dataFileName, t.externalDataBytes());
    }

    /** 把示例输入写成图输入（带类型与形状）。 */
    private static void addGraphInputs(Translator t, ExportOptions o, Tensor[] exampleInputs) {
        List<String> inputNames = resolveInputNames(o, exampleInputs);
        for (int i = 0; i < inputNames.size(); i++) {
            int elemType = 0;
            long[] shape = null;
            if (exampleInputs != null && i < exampleInputs.length) {
                elemType = elemTypeOf(exampleInputs[i]);
                shape = exampleInputs[i].shape();
            }
            String name = inputNames.get(i);
            t.addGraphInput(name, elemType, shape, symbolicDimsOf(o, name));
        }
    }

    /**
     * 追加一个图输出（带类型与形状，支持符号维度）。
     *
     * <p><b>为什么必须带 shape</b>：ONNX 官方的 checker 规定图输出的
     * {@code value_info} 必须有完整的 {@code type}（含 {@code shape}），
     * 否则报：
     * <pre>
     *   Field 'shape' of 'type' is required but missing.
     * </pre>
     *
     * <p>形状取自翻译时记录的 ATen Value 类型；取不到时退化成
     * 「只带 elem_type、不带 shape」，此时 checker 仍会抱怨 ——
     * 但那说明形状信息在 ATen 侧就丢了，模型本身没法静态定型。</p>
     *
     * @param t    翻译器
     * @param o    导出选项
     * @param name 输出名
     */
    private static void addGraphOutput(Translator t, ExportOptions o, String name) {
        Map<Integer, String> sym = symbolicDimsOf(o, name);
        long[] shape = t.shapeOf(name);
        int elemType = t.elemTypeOf(name);
        if (shape == null || shape.length == 0) {
            // 没有形状信息 —— 至少写 elem_type，让 value_info 非空。
            t.addGraphOutput(name, elemType, null, sym);
            return;
        }
        t.addGraphOutput(name, elemType, shape, sym);
    }

    /**
     * 取某个张量的符号维度约束（维度下标 → 符号名）。
     *
     * <p>对齐 Python 的 {@code dynamic_shapes={"input": {0: batch}}}：
     * 名字匹配上的输入，其指定维度写成 ONNX 的 {@code dim_param}。</p>
     *
     * @param o    导出选项
     * @param name 张量名
     * @return 维度下标 → 符号名；没有约束时返回 {@code null}
     */
    private static Map<Integer, String> symbolicDimsOf(ExportOptions o, String name) {
        DynamicShapes ds = o.dynamicShapes;
        if (ds == null || ds.isEmpty() || name == null) {
            return null;
        }
        Map<Integer, Dim> dims = ds.forInput(name);
        if (dims.isEmpty()) {
            return null;
        }
        Map<Integer, String> out = new LinkedHashMap<>();
        for (Map.Entry<Integer, Dim> e : dims.entrySet()) {
            out.put(e.getKey(), e.getValue().getName());
        }
        return out;
    }

    /**
     * 决定图输出的名字。
     *
     * <p>Translator 在翻译节点时已经把「用户请求的输出名」直接写进
     * 节点的 output 里了，所以这里统一用 Translator 解析出来的名字 ——
     * 两者必须一致，否则 ONNX Runtime 按名字取输出会找不到。</p>
     *
     * <p>Translator 没解析出名字时（例如图翻译失败）退回用户指定的。</p>
     */
    private static List<String> resolveGraphOutputs(Translator t, ExportOptions o) {
        List<String> outputNames = t.resolveGraphOutputs();
        List<String> userNames = resolveOutputNames(o);
        if (!outputNames.isEmpty()) {
            return outputNames;
        }
        return userNames;
    }

    /** 组装 ModelProto 字节。 */
    private static byte[] assembleModel(Translator t, ExportOptions o) {
        List<int[]> opsets = new ArrayList<>();
        opsets.add(new int[]{0, (int) o.opsetVersion});
        for (Map.Entry<String, Integer> e : o.customOpsets.entrySet()) {
            opsets.add(new int[]{1, e.getValue()});
        }
        byte[] graph = t.encodeGraph(graphName(o));
        return ONNXProtoEncoder.encodeModel(graph, opsets,
                "javacpp-pytorch-java-exporter", "2.15.0", 8);
    }

    /** 按选项做导出后 schema 校验。 */
    private static void validateIfRequested(byte[] bytes, ExportOptions o) {
        if (!o.validateSchema) {
            return;
        }
        org.bytedeco.pytorch.onnx.schema.ONNXSchemaValidator.Result vr =
                ONNXSchemaMapper.getInstance().validateExport(bytes);
        if (vr.isValid()) {
            return;
        }
        if (o.schemaStrict) {
            throw new IllegalStateException(
                    "[Java ONNX 导出] 导出的模型不符合官方 ONNX schema:\n"
                    + vr.getReport());
        }
        System.err.println("[Java ONNX 导出] schema 校验警告:\n" + vr.getReport());
    }

    /** 图的名字。 */
    private static String graphName(ExportOptions o) {
        return o.graphName != null && !o.graphName.isEmpty() ? o.graphName : "main_graph";
    }

    /** ATen Tensor → ONNX elem_type（导出器用的简化版）。 */
    private static int elemTypeOf(Tensor t) {
        try {
            String n = t.scalar_type().toString();
            switch (n) {
                case "Float":  return org.bytedeco.onnx.TensorProto.FLOAT;
                case "Double": return org.bytedeco.onnx.TensorProto.DOUBLE;
                case "Half":   return org.bytedeco.onnx.TensorProto.FLOAT16;
                case "Long":   return org.bytedeco.onnx.TensorProto.INT64;
                case "Int":    return org.bytedeco.onnx.TensorProto.INT32;
                case "Short":  return org.bytedeco.onnx.TensorProto.INT16;
                case "Char":   return org.bytedeco.onnx.TensorProto.INT8;
                case "Byte":   return org.bytedeco.onnx.TensorProto.UINT8;
                case "Bool":   return org.bytedeco.onnx.TensorProto.BOOL;
                case "BFloat16": return org.bytedeco.onnx.TensorProto.BFLOAT16;
                // ---- FP8（ONNX opset 19+ 起支持）----
                case "Float8_e4m3fn":   return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN;
                case "Float8_e4m3fnuz": return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ;
                case "Float8_e5m2":     return org.bytedeco.onnx.TensorProto.FLOAT8E5M2;
                case "Float8_e5m2fnuz": return org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ;
                default: return org.bytedeco.onnx.TensorProto.FLOAT;
            }
        } catch (Throwable e) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
    }

    /**
     * <b>Java 通路</b>：导出 TorchScript 模块并带回诊断信息。
     *
     * @param module        TorchScript 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return 导出结果
     */
    public static Result exportJavaWithReport(JitModule module, Tensor[] exampleInputs,
                                              ExportOptions options) {
        return exportJavaWithReport(module, null, exampleInputs, options);
    }

    /**
     * <b>Java 通路</b>：导出 eager 模块并返回 <b>Python 风格的产物对象</b>。
     *
     * <p>对齐 Python 的：
     * <pre>{@code
     * prog = torch.onnx.export(model, (x,), opset_version=18)
     * prog.save("net.onnx")
     * }</pre>
     *
     * <p>开了 {@code externalData} 时，产物里带外部数据，
     * {@code save()} 会写出 {@code net.onnx} + {@code net.onnx_data}。</p>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param modelFileName 模型文件名（用于推导外部数据文件名）；可为 {@code null}
     * @return 导出产物
     */
    public static OnnxExportProgram exportProgram(Module module, Tensor[] exampleInputs,
                                                  ExportOptions options,
                                                  String modelFileName) {
        ExportOptions o = options != null ? options : new ExportOptions();
        Result r = exportJavaWithReport(module, exampleInputs, o, modelFileName);
        return new OnnxExportProgram(r.getBytes(), r.getNodeCount(), r.getWarnings(),
                r.getUnmapped(), r.getExternalDataFileName(), r.getExternalData(),
                o.dynamicShapes);
    }

    /**
     * ★ 把模块的浮点参数<b>原地</b>转成目标 dtype ★
     *
     * <p><b>为什么必须在 trace 之前做 ★</b><br>
     * Java 通路是「先 script() 出 TorchScript 图，再逐节点翻译成 ONNX」。
     * 图里每个节点的<b>类型标注</b>都来自 trace 时的 ATen 类型 ——
     * bf16 模型 trace 出来全是 bf16。</p>
     *
     * <p>如果只在写初始化器时转 dtype（{@link Translator#setTargetDtype}），
     * 就出现「<b>权重是 fp16，图里的类型标注还是 bf16</b>」的错配，
     * ONNX Runtime 逐个报类型错误：</p>
     *
     * <pre>
     * Type (tensor(bfloat16)) of output arg (out_0_5197) of node (Gather_5197)
     *   does not match expected type (tensor(float16))
     * Type parameter (T) of Optype (Add) bound to different types
     *   (tensor(float16) and tensor(float) in node (Add_5733))
     * </pre>
     *
     * <p>这些错误只能一个一个修（常量、Cast、ConstantOfShape…），既慢又脆。
     * 正确的做法是<b>先转参数再 trace</b> —— 图里的类型标注自然就是 fp16，
     * 全图自洽，一个类型错误都不会有。</p>
     *
     * <p><b>内存代价 ★</b>：bf16 → fp16 <b>同宽</b>（都是 2 字节），
     * 逐个参数原地转（{@code set_data} 释放旧 storage），
     * 峰值 = <b>1× 模型</b>，不比原来多。而 bf16 → fp32 是 2×模型，
     * 19.6GB 的模型转完是 39GB —— 16GB 机器直接 OOM，
     * 所以 fp32 路径只能保留「trace 后逐张量转」的老办法。</p>
     *
     * @param module    eager 模块
     * @param atenDtype 目标 ATen dtype；{@code null} 表示不转换
     * @return 被转换的张量与其原 dtype（用于还原）
     */
    private static List<Object[]> castModuleInPlace(Module module,
                                            org.bytedeco.pytorch.global.torch.ScalarType atenDtype) {
        List<Object[]> backup = new ArrayList<>();
        if (module == null || atenDtype == null) {
            return backup;
        }
        try {
            Map<String, Tensor> params =
                    org.bytedeco.pytorch.llm.transformers.loading.SafeNamedParameters
                            .collect(module);
            for (Map.Entry<String, Tensor> e : params.entrySet()) {
                Tensor v = e.getValue();
                if (v == null || !v.defined()) {
                    continue;
                }
                org.bytedeco.pytorch.global.torch.ScalarType st = v.scalar_type();
                if (!org.bytedeco.pytorch.torch.DType.isFloating(st)) {
                    continue;
                }
                if (st.intern() == atenDtype.intern()) {
                    continue;
                }
                v.requires_grad_(false);
                Tensor casted = v.to(atenDtype);
                v.set_data(casted);
                backup.add(new Object[]{v, st});
            }
        } catch (Throwable t) {
            // 转换失败不致命 —— 后面 trace 出来的图可能类型不齐，
            // 但至少还有机会跑通。
            System.out.println("[Java ONNX 导出] 预转换模块 dtype 失败（继续）: " + t);
        }
        return backup;
    }

    /** 还原 {@link #castModuleInPlace} 的 dtype 转换。 */
    private static void restoreModuleDtype(List<Object[]> backup) {
        if (backup == null) {
            return;
        }
        for (Object[] pair : backup) {
            try {
                Tensor v = (Tensor) pair[0];
                v.requires_grad_(false);
                v.set_data(v.to((org.bytedeco.pytorch.global.torch.ScalarType) pair[1]));
            } catch (Throwable ignored) {
            }
        }
    }

    /**
     * ★ 流式导出：外部数据直接写进磁盘，内存里不驻留权重 ★
     *
     * <p>与 {@link #exportProgram} 的区别：开了 {@code externalData} 时，
     * 权重不是先攒成内存里的 {@code byte[]} 再落盘，而是<b>直接写进
     * 目标目录下的外部数据文件</b>。</p>
     *
     * <p>为什么必须这样：大模型权重好几个 GB，走内存缓冲时同一份权重
     * 会在堆上出现 3 份（原始 {@code byte[]} + {@code ByteArrayOutputStream}
     * 内部缓冲 + {@code toByteArray()} 的结果），1GB 权重 → 3GB 堆占用，
     * 在 16GB 机器上直接 OOM。</p>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param modelFile     目标 .onnx 文件（外部数据写到同目录）
     * @return 导出产物（外部数据已落盘）
     * @throws IOException 写文件失败
     */
    public static OnnxExportProgram exportProgramToFile(Module module, Tensor[] exampleInputs,
                                                        ExportOptions options,
                                                        File modelFile) throws IOException {
        ExportOptions o = options != null ? options : new ExportOptions();
        File dir = modelFile.getAbsoluteFile().getParentFile();
        if (dir != null) {
            dir.mkdirs();
        }
        List<String> warnings = new ArrayList<>();
        List<String> unmapped = new ArrayList<>();

        Translator t = new Translator(o, warnings, unmapped);

        // ---- 外部数据：流式写盘 ----
        String dataFileName = null;
        if (o.useExternalData) {
            dataFileName = resolveExternalDataFileName(o, modelFile.getName());
            t.enableStreamingExternalData(dataFileName, o.externalDataThreshold, dir);
        }

        // ★ dtype 强制 ★
        //
        // ONNX 官方 opset 没有 bfloat16，ORT 的 CPU EP 会报
        // "Could not find an implementation for Mul(14) node"。
        // 所以 bf16 模型导出 ONNX 时必须转成 ORT 支持的浮点类型。
        //
        // ★★ fp16 必须「先转参数再 trace」★★
        // 见 castModuleInPlace 的说明：只在写初始化器时转 dtype 会让
        // 图里的类型标注（bf16）和权重（fp16）错配，ORT 逐节点报类型错误。
        // bf16 → fp16 同宽，逐参数原地转的峰值 = 1×模型，没有内存代价。
        //
        // fp32 是 2×宽度，19.6GB 的模型转完是 39GB —— 不能预转，
        // 只能保留「trace 后逐张量转」的老办法（Translator.targetDtype）。
        int targetDtype = resolveTargetDtype(o);
        if (targetDtype >= 0) {
            t.setTargetDtype(targetDtype);
        }
        List<Object[]> dtypeBackup = new ArrayList<>();
        if (targetDtype == org.bytedeco.onnx.TensorProto.FLOAT16) {
            dtypeBackup = castModuleInPlace(module,
                    org.bytedeco.pytorch.global.torch.ScalarType.Half);
            // ★ 注意：targetDtype 仍然保留 ★
            //
            // 它现在只用来决定「图里的常量 / Cast 的目标类型」——
            // 比如 prim::Constant[value=0.5] 这种 float 常量，
            // 默认会写成 tensor(float)，与 fp16 的图类型错配，
            // ORT 报 "Optype (Mul) bound to different types
            // (tensor(float16) and tensor(float))"。
            //
            // 权重本身已经是 fp16（预转过了），writeInitializer 会
            // 发现 cur == targetDtype 而跳过转换，不会白拷贝。
        }

        int nodeCount;
        try {
            // ---- 图输入 ----
            addGraphInputs(t, o, exampleInputs);

            // ---- 翻译 ATen 图 ----
            JitModule jit = ONNXExporter.script(module, exampleInputs, "OnnxExportModule");
            nodeCount = t.translateForwardGraph(jit);

            // ---- 图输出 ----
            for (String n : resolveGraphOutputs(t, o)) {
                addGraphOutput(t, o, n);
            }

            // ---- 组装 ModelProto ----
            byte[] bytes = assembleModel(t, o);

            // ---- 导出后校验 ----
            validateIfRequested(bytes, o);

            // ★ 关闭流 → 权重落盘 ★
            t.closeExternalData();

            OnnxExportProgram p = new OnnxExportProgram(bytes, nodeCount, warnings,
                    unmapped, dataFileName, null, o.dynamicShapes);
            p.markExternalDataOnDisk();
            return p;
        } finally {
            // 异常路径也要把流关掉（close 幂等）。
            try {
                t.closeExternalData();
            } catch (IOException ignored) {
            }
            // ★ 还原模块的 dtype ★
            // 必须还原 —— 否则紧接着的 AOTI 导出拿到的是 fp16 权重，
            // 产物体积虽然不变（fp16/bf16 同宽），但 dtype 与
            // Python PyTorch 的 bf16 产物对不上。
            restoreModuleDtype(dtypeBackup);
        }
    }

    /**
     * 解析 {@code force_dtype} 选项 → ONNX elem_type。
     *
     * @param o 导出选项
     * @return ONNX elem_type；{@code -1} 表示不转换
     */
    private static int resolveTargetDtype(ExportOptions o) {
        Object v = o.extraOptions.get("force_dtype");
        if (v == null) {
            return -1;
        }
        String s = String.valueOf(v).trim().toLowerCase(java.util.Locale.ROOT);
        // 注意：ONNX 的 elem_type 常量不是编译期常量，不能写在 switch label 里。
        if (s.equals("float32") || s.equals("float") || s.equals("fp32")) {
            return org.bytedeco.onnx.TensorProto.FLOAT;
        }
        if (s.equals("float16") || s.equals("half") || s.equals("fp16")) {
            return org.bytedeco.onnx.TensorProto.FLOAT16;
        }
        if (s.equals("double") || s.equals("float64")) {
            return org.bytedeco.onnx.TensorProto.DOUBLE;
        }
        if (s.equals("bfloat16")) {
            return org.bytedeco.onnx.TensorProto.BFLOAT16;
        }
        // ---- FP8（ONNX opset 19+ 起支持；ORT 的 CPU EP 从 1.17 起支持）----
        if (s.equals("float8_e4m3fn") || s.equals("fp8_e4m3") || s.equals("fp8")) {
            return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FN;
        }
        if (s.equals("float8_e5m2") || s.equals("fp8_e5m2") || s.equals("bf8")) {
            return org.bytedeco.onnx.TensorProto.FLOAT8E5M2;
        }
        if (s.equals("float8_e4m3fnuz")) {
            return org.bytedeco.onnx.TensorProto.FLOAT8E4M3FNUZ;
        }
        if (s.equals("float8_e5m2fnuz")) {
            return org.bytedeco.onnx.TensorProto.FLOAT8E5M2FNUZ;
        }
        return -1;
    }

    /**
     * 推导外部数据文件名。
     *
     * <p>对齐 Python 的 {@code big.onnx} → {@code big.onnx_data}：
     * 模型文件名去掉 {@code .onnx} 后缀，再加 {@code _data}。</p>
     *
     * @param o              导出选项
     * @param modelFileName  模型文件名
     * @return 外部数据文件名
     */
    static String resolveExternalDataFileName(ExportOptions o, String modelFileName) {
        if (o.externalDataFileName != null && !o.externalDataFileName.isEmpty()) {
            return o.externalDataFileName;
        }
        String base = modelFileName != null ? modelFileName : "model.onnx";
        int slash = Math.max(base.lastIndexOf('/'), base.lastIndexOf('\\'));
        if (slash >= 0) {
            base = base.substring(slash + 1);
        }
        if (base.endsWith(".onnx")) {
            base = base.substring(0, base.length() - ".onnx".length());
        }
        return base + ".onnx_data";
    }

    /**
     * <b>Java 通路</b>：导出 eager 模块到文件（自动处理外部数据）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param file          目标文件
     * @return 目标文件
     * @throws IOException 写文件失败
     */
    public static File exportJavaToFile(Module module, Tensor[] exampleInputs,
                                        ExportOptions options, File file) throws IOException {
        OnnxExportProgram p = exportProgram(module, exampleInputs, options, file.getName());
        p.save(file);
        return file;
    }

    /**
     * <b>Java 通路</b>：导出 TorchScript 模块到文件。
     *
     * @param module        TorchScript 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param file          目标文件
     * @return 目标文件
     * @throws IOException 写文件失败
     */
    public static File exportJavaToFile(JitModule module, Tensor[] exampleInputs,
                                        ExportOptions options, File file) throws IOException {
        byte[] bytes = exportJava(module, exampleInputs, options);
        save(bytes, file);
        return file;
    }

    /**
     * <b>Java 通路</b>：导出并同时把产物写到文件与内存。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param file          目标文件
     * @return 导出结果
     * @throws IOException 写文件失败
     */
    public static Result exportJavaToFileWithReport(Module module, Tensor[] exampleInputs,
                                                    ExportOptions options, File file)
            throws IOException {
        Result r = exportJavaWithReport(module, exampleInputs, options);
        save(r.getBytes(), file);
        return r;
    }

    // ==================================================================
    // 4. 双通路对照
    // ==================================================================

    /** 两条通路的导出结果对照。 */
    public static final class CompareResult {
        private final byte[] cppBytes;
        private final byte[] javaBytes;
        private final Result javaResult;
        private final String cppError;
        private final String javaError;

        CompareResult(byte[] cppBytes, byte[] javaBytes, Result javaResult,
                      String cppError, String javaError) {
            this.cppBytes = cppBytes;
            this.javaBytes = javaBytes;
            this.javaResult = javaResult;
            this.cppError = cppError;
            this.javaError = javaError;
        }

        /** C++ 通路的产物（失败时为 null）。 */
        public byte[] getCppBytes() { return cppBytes; }

        /** Java 通路的产物（失败时为 null）。 */
        public byte[] getJavaBytes() { return javaBytes; }

        /** Java 通路的详细结果。 */
        public Result getJavaResult() { return javaResult; }

        /** C++ 通路的错误信息（成功时为 null）。 */
        public String getCppError() { return cppError; }

        /** Java 通路的错误信息（成功时为 null）。 */
        public String getJavaError() { return javaError; }

        /** 两条通路是否都成功。 */
        public boolean bothSucceeded() {
            return cppError == null && javaError == null;
        }

        /** 两条通路的产物是否逐字节相同。 */
        public boolean identical() {
            if (cppBytes == null || javaBytes == null) {
                return false;
            }
            if (cppBytes.length != javaBytes.length) {
                return false;
            }
            for (int i = 0; i < cppBytes.length; i++) {
                if (cppBytes[i] != javaBytes[i]) {
                    return false;
                }
            }
            return true;
        }

        /** 中文对照报告。 */
        public String getReport() {
            StringBuilder sb = new StringBuilder();
            sb.append("\n========== ONNX 双通路导出对照 ==========\n");
            sb.append("C++ 通路 : ")
              .append(cppError == null ? "成功 (" + cppBytes.length + " 字节)"
                                       : "失败: " + cppError).append('\n');
            sb.append("Java 通路: ")
              .append(javaError == null ? "成功 (" + javaBytes.length + " 字节)"
                                        : "失败: " + javaError).append('\n');
            if (bothSucceeded()) {
                sb.append("产物逐字节相同: ").append(identical() ? "是" : "否").append('\n');
            }
            if (javaResult != null) {
                sb.append("Java 通路节点数: ").append(javaResult.getNodeCount()).append('\n');
            }
            sb.append("==========================================\n");
            return sb.toString();
        }
    }

    /**
     * <b>两条通路都跑一遍</b>，产出对照结果（回归测试 / 一致性审计用）。
     *
     * <p>任一条通路失败都不会抛异常，而是把错误记在结果里 ——
     * 这样一次调用就能看出两条通路的健康度。</p>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return 对照结果
     */
    public static CompareResult exportBoth(Module module, Tensor[] exampleInputs,
                                           ExportOptions options) {
        byte[] cpp = null;
        byte[] java = null;
        Result jr = null;
        String cppErr = null;
        String javaErr = null;
        try {
            cpp = exportCpp(module, exampleInputs, options);
        } catch (Throwable t) {
            cppErr = String.valueOf(t.getMessage());
        }
        try {
            jr = exportJavaWithReport(module, exampleInputs, options);
            java = jr.getBytes();
        } catch (Throwable t) {
            javaErr = String.valueOf(t.getMessage());
        }
        return new CompareResult(cpp, java, jr, cppErr, javaErr);
    }

    /**
     * <b>两条通路都跑一遍</b>并分别落盘（便于用 ONNX Runtime / Python 逐个比对）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @param cppFile       C++ 通路产物路径
     * @param javaFile      Java 通路产物路径
     * @return 对照结果
     * @throws IOException 写文件失败
     */
    public static CompareResult exportBothToFiles(Module module, Tensor[] exampleInputs,
                                                   ExportOptions options,
                                                   File cppFile, File javaFile)
            throws IOException {
        CompareResult r = exportBoth(module, exampleInputs, options);
        if (r.getCppBytes() != null) {
            save(r.getCppBytes(), cppFile);
        }
        if (r.getJavaBytes() != null) {
            save(r.getJavaBytes(), javaFile);
        }
        return r;
    }

    // ==================================================================
    // 5. 工具
    // ==================================================================

    /** 把 ONNX 字节写入文件。 */
    public static void save(byte[] onnxBytes, File file) throws IOException {
        try (java.io.OutputStream out = new java.io.FileOutputStream(file)) {
            out.write(onnxBytes);
        }
    }

    private static List<String> resolveInputNames(ExportOptions o, Tensor[] exampleInputs) {
        List<String> names = new ArrayList<>();
        if (o.inputNames != null && !o.inputNames.isEmpty()) {
            names.addAll(o.inputNames);
        } else {
            for (int i = 0; i < exampleInputs.length; i++) {
                names.add("input_" + i);
            }
        }
        return names;
    }

    private static List<String> resolveOutputNames(ExportOptions o) {
        List<String> names = new ArrayList<>();
        if (o.outputNames != null && !o.outputNames.isEmpty()) {
            names.addAll(o.outputNames);
        } else {
            names.add("output_0");
        }
        return names;
    }

    /** 导出结果 + 诊断信息。 */
    public static final class Result {
        private final byte[] bytes;
        private final int nodeCount;
        private final List<String> warnings;
        private final List<String> unmapped;
        /** 外部数据文件名（相对模型文件）；没开外部数据时为 null。 */
        private final String externalDataFileName;
        /** 外部数据字节；没开外部数据时为 null。 */
        private final byte[] externalData;

        Result(byte[] bytes, int nodeCount, List<String> warnings, List<String> unmapped) {
            this(bytes, nodeCount, warnings, unmapped, null, null);
        }

        Result(byte[] bytes, int nodeCount, List<String> warnings, List<String> unmapped,
               String externalDataFileName, byte[] externalData) {
            this.bytes = bytes;
            this.nodeCount = nodeCount;
            this.warnings = warnings;
            this.unmapped = unmapped;
            this.externalDataFileName = externalDataFileName;
            this.externalData = externalData;
        }

        /** ONNX ModelProto 字节。 */
        public byte[] getBytes() { return bytes; }

        /** 生成的节点数。 */
        public int getNodeCount() { return nodeCount; }

        /** 警告列表（非致命问题）。 */
        public List<String> getWarnings() { return warnings; }

        /** 没有 ONNX 映射而被跳过的 ATen 算子。 */
        public List<String> getUnmapped() { return unmapped; }

        /** 外部数据文件名（相对模型文件）；没开外部数据时为 null。 */
        public String getExternalDataFileName() { return externalDataFileName; }

        /** 外部数据字节；没开外部数据时为 null。 */
        public byte[] getExternalData() { return externalData; }

        /** 是否用了外部数据。 */
        public boolean hasExternalData() { return externalData != null; }

        /** 中文诊断报告。 */
        public String getReport() {
            StringBuilder sb = new StringBuilder();
            sb.append("\n=========== Java ONNX 导出诊断 ===========\n");
            sb.append("生成节点数   : ").append(nodeCount).append('\n');
            sb.append("模型字节数   : ").append(bytes.length).append('\n');
            if (externalData != null) {
                sb.append("外部数据文件 : ").append(externalDataFileName).append('\n');
                sb.append("外部数据字节 : ").append(externalData.length).append('\n');
            }
            sb.append("警告         : ").append(warnings.size()).append('\n');
            for (String w : warnings) {
                sb.append("   ").append(w).append('\n');
            }
            sb.append("★ 无 ONNX 映射的 ATen 算子 : ").append(unmapped.size()).append('\n');
            for (String u : unmapped) {
                sb.append("   ").append(u).append('\n');
            }
            sb.append("=============================================\n");
            return sb.toString();
        }
    }
}
