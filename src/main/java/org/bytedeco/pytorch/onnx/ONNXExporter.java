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
package org.bytedeco.pytorch.onnx;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;

import org.bytedeco.pytorch.ByteVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.StringVector;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleForwardBridge;
import org.bytedeco.pytorch.nn.ModuleForwardFunction;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaMapper;
import org.bytedeco.pytorch.onnx.schema.ONNXSchemaValidator;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 纯 C++ ONNX 导出器（不依赖 Python / CPython / libtorch_python）。
 *
 * <p>支持两种模型对象，与 Python 版 {@code torch.onnx.export()} 的语义一致：
 * <ul>
 *   <li>{@link Module} —— eager 模块（Java 子类实现 forward 也可）</li>
 *   <li>{@link JitModule} —— TorchScript 模块</li>
 * </ul>
 *
 * <p>用法：
 * <pre>
 * ExportOptions opts = new ExportOptions().inputNames("input").outputNames("output");
 * byte[] onnx = ONNXExporter.export(module, new Tensor[]{input}, opts);
 * ONNXExporter.save(onnx, new File("model.onnx"));
 * </pre>
 */
public final class ONNXExporter {
    private ONNXExporter() { }

    // ------------------------------------------------------------------
    // eager torch::nn::Module
    // ------------------------------------------------------------------

    /** 导出 eager 模块，返回 ONNX ModelProto 字节。 */
    public static byte[] export(Module module, Tensor[] exampleInputs, ExportOptions options) {
        ExportOptions o = options != null ? options : new ExportOptions();
        TensorVector inputs = new TensorVector();
        if (exampleInputs != null) {
            for (Tensor t : exampleInputs) inputs.push_back(t);
        }
        // 提供具体类型的 forward 回调，否则 C++ 侧的 torch::nn::Module& 无法
        // 正确分发到 SequentialImpl / LinearImpl 等具体类型（基类 forward 是非虚 shim）。
        ModuleForwardFunction forwardFn = ModuleForwardBridge.create(module);
        ByteVector bytes = export_nn_module_to_bytes_ex(
                module, inputs, o.opsetVersion,
                toStringVector(o.inputNames), toStringVector(o.outputNames),
                o.encodeDynamicAxes(),
                o.exportParams, o.keepInitializersAsInputs, o.doConstantFolding,
                o.addNodeNames, o.stripDocString, o.verbose,
                o.encodeExtraOptions(),
                forwardFn);
        byte[] out = toByteArray(bytes);
        validateIfRequested(out, o);
        return out;
    }

    /** 导出 eager 模块到文件。 */
    public static File exportToFile(Module module, Tensor[] exampleInputs, ExportOptions options, File file)
            throws IOException {
        ExportOptions o = options != null ? options : new ExportOptions();
        byte[] bytes = export(module, exampleInputs, o);
        bytes = postProcess(bytes, o);
        save(bytes, file);
        // 开了 external data 的话，libtorch 已经把权重写成了外部文件，
        // 这里把它们合并成单个 .onnx.data 并改写图里的 location/offset/length。
        if (isExternalData(o)) {
            File dataFile = new File(file.getPath() + ".data");
            ONNXExternalData.Result r =
                    ONNXExternalData.consolidate(bytes, file, dataFile);
            System.out.println("[ONNX 导出] external data 已合并: " + r);
        }
        return file;
    }

    /**
     * 导出后的图清理。
     *
     * <p>libtorch 侧的 DCE 只剪 {@code Constant} 节点，{@code aten::t}
     * 分支产生的重复 {@code MatMul} 会残留（实测 197 个）；同时
     * {@code keepInitializersAsInputs=true} 会让权重既进 initializer
     * 又留在 {@code graph.input}，ORT 就无法做常量折叠并刷一屏告警。
     *
     * <p>这里用纯 Java 的 {@link ONNXGraphCleaner} 做通用后向可达性 DCE，
     * 并把纯 initializer 从 {@code graph.input} 里摘掉。清理失败时
     * 原样返回，绝不产出损坏的模型。</p>
     */
    private static byte[] postProcess(byte[] bytes, ExportOptions o) {
        if (!o.graphCleanup) {
            return bytes;
        }
        try {
            ONNXGraphCleaner.Result r = ONNXGraphCleaner.clean(bytes);
            if (r.removedNodes() > 0 || r.removedInputs() > 0
                    || r.removedInitializers() > 0) {
                System.out.println("[ONNX 导出] 图清理: " + r);
            }
            return r.bytes();
        } catch (RuntimeException e) {
            System.out.println("[ONNX 导出] 图清理失败（保留原图）: " + e);
            return bytes;
        }
    }

    /** 打印 eager 模块转换后的 ONNX 图（调试用）。 */
    public static String graphString(Module module, Tensor[] exampleInputs, ExportOptions options) {
        ExportOptions o = options != null ? options : new ExportOptions();
        TensorVector inputs = new TensorVector();
        if (exampleInputs != null) {
            for (Tensor t : exampleInputs) inputs.push_back(t);
        }
        ModuleForwardFunction forwardFn = ModuleForwardBridge.create(module);
        return export_nn_module_to_graph_string(
                module, inputs, o.opsetVersion,
                toStringVector(o.inputNames), toStringVector(o.outputNames),
                forwardFn).getString();
    }

    // ------------------------------------------------------------------
    // TorchScript torch::jit::Module
    // ------------------------------------------------------------------

    /** 导出 TorchScript 模块，返回 ONNX ModelProto 字节。 */
    public static byte[] export(JitModule module, Tensor[] exampleInputs, ExportOptions options) {
        ExportOptions o = options != null ? options : new ExportOptions();
        TensorVector inputs = new TensorVector();
        if (exampleInputs != null) {
            for (Tensor t : exampleInputs) inputs.push_back(t);
        }
        ByteVector bytes = export_jit_module_to_bytes_ex(
                module, inputs, o.opsetVersion,
                toStringVector(o.inputNames), toStringVector(o.outputNames),
                o.encodeDynamicAxes(),
                o.exportParams, o.keepInitializersAsInputs, o.doConstantFolding,
                o.addNodeNames,                 o.stripDocString, o.verbose,
                o.encodeExtraOptions());
        byte[] out = toByteArray(bytes);
        validateIfRequested(out, o);
        return out;
    }

    /** 导出 TorchScript 模块到文件。 */
    public static File exportToFile(JitModule module, Tensor[] exampleInputs, ExportOptions options, File file)
            throws IOException {
        ExportOptions o = options != null ? options : new ExportOptions();
        byte[] bytes = export(module, exampleInputs, o);
        bytes = postProcess(bytes, o);
        save(bytes, file);
        // 开了 external data 的话，libtorch 已经把权重写成了外部文件，
        // 这里把它们合并成单个 .onnx.data 并改写图里的 location/offset/length。
        if (isExternalData(o)) {
            File dataFile = new File(file.getPath() + ".data");
            ONNXExternalData.Result r =
                    ONNXExternalData.consolidate(bytes, file, dataFile);
            System.out.println("[ONNX 导出] external data 已合并: " + r);
        }
        return file;
    }

    /** 是否开启了 external data（看 extraOptions 里的 external_data 开关）。 */
    private static boolean isExternalData(ExportOptions o) {
        Object v = o.extraOptions.get("external_data");
        if (v == null) return false;
        String s = String.valueOf(v);
        return "1".equals(s) || "true".equalsIgnoreCase(s);
    }

    /** 打印 TorchScript 模块转换后的 ONNX 图（调试用）。 */
    public static String graphString(JitModule module, ExportOptions options) {
        ExportOptions o = options != null ? options : new ExportOptions();
        return export_jit_module_to_graph_string(
                module, o.opsetVersion,
                toStringVector(o.inputNames), toStringVector(o.outputNames)).getString();
    }

    // ------------------------------------------------------------------
    // 工具方法
    // ------------------------------------------------------------------

    /**
     * 导出后按需用官方 ONNX schema 校验产出的图。
     *
     * <p>校验走 {@link ONNXSchemaMapper}，数据源是 javacpp
     * {@code org.bytedeco:onnx} 的官方 {@code OpSchemaRegistry}
     * （与 C++ 侧 {@code onnx_aten_converter.h} 用的是同一份语义）。</p>
     */
    private static void validateIfRequested(byte[] onnxBytes, ExportOptions o) {
        if (o == null || !o.validateSchema) {
            return;
        }
        ONNXSchemaValidator.Result r =
                ONNXSchemaMapper.getInstance().validateExport(onnxBytes);
        if (r.isValid()) {
            if (o.verbose) {
                System.out.println("[ONNX 导出校验] 通过: " + r.getNodeCount() + " 个节点");
            }
            return;
        }
        if (o.schemaStrict) {
            throw new IllegalStateException(
                    "[ONNX 导出校验] 导出的模型不符合官方 ONNX schema:\n"
                    + r.getReport());
        }
        System.err.println("[ONNX 导出校验] 警告（未中断导出）:\n" + r.getReport());
    }

    /** 校验 ONNX ModelProto 字节是否合法（非法则抛异常）。 */
    public static void check(byte[] onnxBytes) {
        // 注意：ByteVector.put(index, value) 不会自动扩容，越界会直接
        // 抛 "vector" 异常。这里用 ByteVector(byte[]) 构造函数一次性拷入。
        ByteVector v = new ByteVector(onnxBytes);
        check_onnx_proto_bytes(v);
    }

    /** 从 TorchScript 源码构造 JitModule（便于测试）。 */
    public static JitModule fromSource(String source, String className) {
        return make_jit_module_from_source(source, className);
    }

    /**
     * 把 eager 模块转成真正的 TorchScript 模块（{@link JitModule}）。
     *
     * <p>这是 Python 里 {@code torch.jit.script(module)} 的纯 C++ 等价物：
     * 先用 tracer 录下 forward 的 ATen 计算图，再挂成 CompilationUnit 里
     * 的 {@code forward} 方法。因此得到的 JitModule 可以：
     * <ul>
     *   <li>导出 ONNX（{@link #export(JitModule, Tensor[], ExportOptions)}）</li>
     *   <li>导出 AOT / TorchScript mobile 格式</li>
     *   <li>序列化成 {@code .pt} 后由 Python 的 {@code torch.jit.load} 读取</li>
     * </ul>
     *
     * <p>用法：
     * <pre>
     * JitModule jit = ONNXExporter.script(module, new Tensor[]{input}, "SimpleNet");
     * byte[] onnx = ONNXExporter.export(jit, new Tensor[]{input}, opts);
     * </pre>
     *
     * @param module         eager 模块（{@code torch::nn::Module}）
     * @param exampleInputs  示例输入，用于 trace
     * @param className      类名（自动加上 {@code __torch__.} 前缀，便于 Python 加载）
     */
    public static JitModule script(Module module, Tensor[] exampleInputs, String className) {
        return script(module, exampleInputs, className, -1);
    }

    /**
     * 把 eager 模块转成 TorchScript 模块，支持<b>动态序列长度</b>。
     *
     * <p><b>为什么需要动态序列长度</b>：Java / C++ 的 eager 代码用
     * {@code x.size(1)} 取序列长度，tracer 会把它求值成常量，于是
     * trace 时的序列长度（例如 7）被烘焙进图里：
     * <pre>
     *   aten::view(%x, ListConstruct(1, 7, 14, 64))
     * </pre>
     * 运行期换一个长度的 prompt 就崩：
     * <pre>
     *   "shape '[1, 7, 14, 64]' is invalid for input of size 25984"
     * </pre>
     *
     * <p>开启后（图里会出现 {@code aten::size(input, seq_dim)} 节点），
     * 同一个模块可以跑任意长度的输入。这与 Python
     * {@code torch.jit.script} 的产物结构一致。
     *
     * @param seqDim 序列长度在输入张量上的维度（1 = [B, T]）；
     *               <0 表示不改写（静态形状）
     */
    public static JitModule script(Module module, Tensor[] exampleInputs,
                                    String className, int seqDim) {
        TensorVector inputs = new TensorVector();
        if (exampleInputs != null) {
            for (Tensor t : exampleInputs) inputs.push_back(t);
        }
        ModuleForwardFunction forwardFn = ModuleForwardBridge.create(module);
        return make_jit_module_from_nn_module_dyn(
                module, inputs, className, forwardFn, seqDim);
    }

    /**
     * 把 eager 模块转成 TorchScript 模块，序列长度取输入张量的第 1 维
     * （即 [B, T] 布局的 T）。
     */
    public static JitModule scriptDynamic(Module module, Tensor[] exampleInputs,
                                           String className) {
        return script(module, exampleInputs, className, 1);
    }

    /** 把 eager 模块转成 TorchScript 模块（默认类名 "ScriptedModule"）。 */
    public static JitModule script(Module module, Tensor[] exampleInputs) {
        return script(module, exampleInputs, "ScriptedModule");
    }

    /** 把 ONNX 字节写入文件。 */
    public static void save(byte[] onnxBytes, File file) throws IOException {
        try (OutputStream out = new FileOutputStream(file)) {
            out.write(onnxBytes);
        }
    }

    private static StringVector toStringVector(java.util.List<String> names) {
        StringVector v = new StringVector();
        if (names != null) {
            for (String s : names) v.push_back(s);
        }
        return v;
    }

    private static byte[] toByteArray(ByteVector v) {
        // 注意：ByteVector.asByteBuffer() 的长度由 Pointer 的 capacity 决定，
        // 而 std::vector 的 capacity 通常不等于 size（std::vector 扩容策略）。
        // 所以必须按 size() 逐字节拷贝，否则会拿到错误长度的数据。
        long n = v.size();
        byte[] out = new byte[(int) n];
        for (int i = 0; i < n; i++) {
            out[i] = v.get(i);
        }
        return out;
    }
}
