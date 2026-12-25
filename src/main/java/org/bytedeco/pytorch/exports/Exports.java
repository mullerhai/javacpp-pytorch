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
package org.bytedeco.pytorch.exports;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.aot.AOTExporter;
import org.bytedeco.pytorch.data.pt.NativePT;
import org.bytedeco.pytorch.data.pt.PT;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.Dim;
import org.bytedeco.pytorch.onnx.DynamicShapes;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.onnx.ONNXJavaExporter;
import org.bytedeco.pytorch.onnx.OnnxExportProgram;

import java.io.File;
import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 多格式模型导入导出的<b>统一静态入口</b>。
 *
 * <p>本类把项目里所有模型文件格式的读写能力收敛到一个地方，
 * 调用方不需要知道底层是 {@link ONNXExporter}、{@link AOTExporter}、
 * {@link NativePT} 还是 safetensors / GGUF 的实现细节：</p>
 *
 * <table border="1">
 *   <caption>支持矩阵</caption>
 *   <tr><th>格式</th><th>导出（Module）</th><th>导出（JitModule）</th><th>导入</th></tr>
 *   <tr><td>NATIVE_PT</td><td>✓</td><td>✓（state_dict）</td><td>✓ → Module</td></tr>
 *   <tr><td>JIT_PT</td><td>✓（先 trace/script）</td><td>✓</td><td>✓ → JitModule</td></tr>
 *   <tr><td>AOT</td><td>✓</td><td>✓</td><td>✓ → JitModule</td></tr>
 *   <tr><td>ONNX</td><td>✓</td><td>✓</td><td>✓ → JitModule / Module</td></tr>
 *   <tr><td>SAFE_TENSORS</td><td>✓</td><td>✓</td><td>✓ → Module</td></tr>
 *   <tr><td>GGUF</td><td>✓</td><td>✓</td><td>✓ → Module / JitModule</td></tr>
 *   <tr><td>PICKLE</td><td>—</td><td>—</td><td>✓ → Object</td></tr>
 * </table>
 *
 * <p><b>典型用法</b>：</p>
 * <pre>
 * // 1) 导出成 Python 原生 pickle .pt（state_dict 形态）
 * Exports.export(ExportFormat.NATIVE_PT, module, new File("model.pt"));
 *
 * // 2) 导出成完整 nn.Module 树的原生 .pt（Python 可 torch.load 后直接推理）
 * Exports.exportModuleTree(ExportFormat.NATIVE_PT, module, new File("model_full.pt"));
 *
 * // 3) 导出成 ONNX
 * Exports.export(ExportFormat.ONNX, module, new File("model.onnx"),
 *                new Exports.Options().exampleInputs(input));
 *
 * // 4) 导出成 TorchScript 归档（Python torch.jit.load 可读）
 * Exports.export(ExportFormat.JIT_PT, module, new File("model_ts.pt"),
 *                new Exports.Options().exampleInputs(input));
 *
 * // 5) 一键导入（按后缀自动识别格式）
 * Object m = Exports.load(new File("model.onnx"));
 * </pre>
 */
public final class Exports {

    private Exports() { }

    // ------------------------------------------------------------------
    // 导出选项
    // ------------------------------------------------------------------

    /** 导出选项。 */
    public static final class Options {
        /** ONNX / AOT / JIT 导出所需的示例输入。 */
        public Tensor[] exampleInputs;
        /** ONNX opset 版本，默认 17。 */
        public long opsetVersion = 17;
        /** ONNX 输入名。 */
        public String[] inputNames;
        /** ONNX 输出名。 */
        public String[] outputNames;
        /** AOT 目标设备：cpu / mps / cuda / mpi。 */
        public String device = "cpu";
        /** AOT 是否冻结参数。 */
        public boolean freeze = true;
        /** AOT 是否做推理优化。 */
        public boolean optimize = false;
        /** AOT 是否输出移动端格式（.ptm）。 */
        public boolean mobile = true;
        /** safetensors / GGUF 的架构名。 */
        public String architecture = "llama";
        /** 额外写进 config.json 的字段。 */
        public Map<String, Object> extraConfig;
        /** TorchScript 类名（不含 {@code __torch__.} 前缀）。 */
        public String className = "ScriptedModule";
        /** 导出完整 nn.Module 树（而非仅 state_dict）。 */
        public boolean fullModuleTree = false;
        /** 动态形状约束（对齐 Python 的 {@code dynamic_shapes=...}）。 */
        public DynamicShapes dynamicShapes;
        /** 是否启用外部数据（对齐 Python 的 {@code external_data=True}）。 */
        public boolean externalData = false;
        /** 外部数据文件名（相对模型文件）；null 时自动推导。 */
        public String externalDataFileName;
        /** 外置阈值（字节）；<= 0 表示全部外置。 */
        public long externalDataThreshold = 0;
        /** 是否做导出后复检（对齐 Python 的 {@code verify=True}）。 */
        public boolean verify = false;
        /** 是否生成诊断报告（对齐 Python 的 {@code report=True}）。 */
        public boolean report = false;
        /** 报告产物目录（对齐 Python 的 {@code artifacts_dir=...}）。 */
        public String artifactsDir;
        /** 是否走 dynamo 通路（对齐 Python 的 {@code dynamo=True}）。 */
        public boolean dynamo = false;

        public Options exampleInputs(Tensor... inputs) {
            this.exampleInputs = inputs;
            return this;
        }
        public Options opsetVersion(long v) { this.opsetVersion = v; return this; }
        public Options inputNames(String... names) { this.inputNames = names; return this; }
        public Options outputNames(String... names) { this.outputNames = names; return this; }
        public Options device(String d) { this.device = d; return this; }
        public Options freeze(boolean b) { this.freeze = b; return this; }
        public Options optimize(boolean b) { this.optimize = b; return this; }
        public Options mobile(boolean b) { this.mobile = b; return this; }
        public Options architecture(String a) { this.architecture = a; return this; }
        public Options extraConfig(Map<String, Object> c) { this.extraConfig = c; return this; }
        public Options className(String c) { this.className = c; return this; }
        public Options fullModuleTree(boolean b) { this.fullModuleTree = b; return this; }
        /** 设置动态形状约束（对齐 Python 的 {@code dynamic_shapes=...}）。 */
        public Options dynamicShapes(DynamicShapes ds) { this.dynamicShapes = ds; return this; }
        /** 追加一条动态形状约束。 */
        public Options dynamicShape(String name, int dimIndex, Dim dim) {
            if (this.dynamicShapes == null) this.dynamicShapes = new DynamicShapes();
            this.dynamicShapes.of(name, dimIndex, dim);
            return this;
        }
        /** 开启外部数据（对齐 Python 的 {@code external_data=True}）。 */
        public Options externalData(boolean b) { this.externalData = b; return this; }
        /** 开启外部数据并指定文件名。 */
        public Options externalData(String fileName) {
            this.externalData = true;
            this.externalDataFileName = fileName;
            return this;
        }
        /** 外置阈值（字节）。 */
        public Options externalDataThreshold(long t) { this.externalDataThreshold = t; return this; }
        /** 开启导出后复检（对齐 Python 的 {@code verify=True}）。 */
        public Options verify(boolean b) { this.verify = b; return this; }
        /** 开启诊断报告（对齐 Python 的 {@code report=True}）。 */
        public Options report(boolean b) { this.report = b; return this; }
        /** 设置报告产物目录（对齐 Python 的 {@code artifacts_dir=...}）。 */
        public Options artifactsDir(String d) { this.artifactsDir = d; return this; }
        /** 设置是否走 dynamo 通路（对齐 Python 的 {@code dynamo=True}）。 */
        public Options dynamo(boolean b) { this.dynamo = b; return this; }
    }

    // ------------------------------------------------------------------
    // 导出：按格式分派
    // ------------------------------------------------------------------

    /**
     * 把 eager 模块导出成指定格式。
     *
     * @param format  目标格式
     * @param module  eager 模块
     * @param file    输出文件（SAFE_TENSORS 时视为输出目录）
     * @return 写出的文件（safetensors 返回权重文件本身）
     * @throws IOException 写文件失败
     */
    public static File export(ExportFormat format, Module module, File file)
            throws IOException {
        return export(format, module, file, new Options());
    }

    /**
     * 把 eager 模块导出成指定格式。
     *
     * @param format  目标格式
     * @param module  eager 模块
     * @param file    输出文件（SAFE_TENSORS 时视为输出目录）
     * @param options 导出选项
     * @return 写出的文件
     * @throws IOException 写文件失败
     */
    public static File export(ExportFormat format, Module module, File file,
                              Options options) throws IOException {
        if (format == null) throw new IllegalArgumentException("导出格式不能为 null");
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        Options o = options != null ? options : new Options();

        switch (format) {
            case NATIVE_PT: {
                if (o.fullModuleTree) {
                    // 完整 nn.Module 树（Python 侧 torch.load 后可直接 forward）
                    NativePT.save(ModuleTree.toNativeModel(module), file);
                } else {
                    // state_dict 形态（Python 侧 weights_only=True 可读）
                    ModelLoader.saveNativePt(module, file);
                }
                return file;
            }
            case JIT_PT: {
                // TorchScript 归档：Python 侧 torch.jit.load(path) 直接可用
                JitModule jit = toJit(module, o);
                jit.save(file.getAbsolutePath());
                return file;
            }
            case AOT: {
                AOTExporter.Options ao = new AOTExporter.Options()
                        .device(o.device).freeze(o.freeze)
                        .optimize(o.optimize).mobile(o.mobile);
                AOTExporter.export(module, o.exampleInputs, ao, file);
                return file;
            }
            case ONNX: {
                // ★ 默认走 Java 通路（纯 Java 翻译 + 官方 onnx schema 校验）★
                // C++ 通路（ONNXExporter）仍可通过 exportCppOnnx 显式调用。
                ExportOptions eo = toExportOptions(o);
                return ONNXJavaExporter.exportJavaToFile(
                        module, o.exampleInputs, eo, file);
            }
            case SAFE_TENSORS: {
                return org.bytedeco.pytorch.export.SafeTensorsExporter.export(
                        module, file, o.architecture, o.extraConfig);
            }
            case GGUF: {
                return org.bytedeco.pytorch.export.GGUFExporter.export(
                        module, file, o.architecture);
            }
            case PICKLE:
                throw new IOException("PICKLE 格式不支持从 Module 导出（只支持导入）");
            default:
                throw new IOException("未支持的导出格式: " + format);
        }
    }

    /**
     * 把 TorchScript 模块导出成指定格式。
     *
     * @param format  目标格式
     * @param module  TorchScript 模块
     * @param file    输出文件
     * @return 写出的文件
     * @throws IOException 写文件失败
     */
    public static File export(ExportFormat format, JitModule module, File file)
            throws IOException {
        return export(format, module, file, new Options());
    }

    /**
     * 把 TorchScript 模块导出成指定格式。
     *
     * @param format  目标格式
     * @param module  TorchScript 模块
     * @param file    输出文件
     * @param options 导出选项
     * @return 写出的文件
     * @throws IOException 写文件失败
     */
    public static File export(ExportFormat format, JitModule module, File file,
                              Options options) throws IOException {
        if (format == null) throw new IllegalArgumentException("导出格式不能为 null");
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        Options o = options != null ? options : new Options();

        switch (format) {
            case NATIVE_PT: {
                // TorchScript 没有 nn.Module 树，只能导出 state_dict
                ModelLoader.saveNativePt(module, file);
                return file;
            }
            case JIT_PT: {
                module.save(file.getAbsolutePath());
                return file;
            }
            case AOT: {
                AOTExporter.Options ao = new AOTExporter.Options()
                        .device(o.device).freeze(o.freeze)
                        .optimize(o.optimize).mobile(o.mobile);
                AOTExporter.export(module, ao, file);
                return file;
            }
            case ONNX: {
                // ★ 默认走 Java 通路（纯 Java 翻译 + 官方 onnx schema 校验）★
                // C++ 通路（ONNXExporter）仍可通过 exportCppOnnx 显式调用。
                ExportOptions eo = toExportOptions(o);
                return ONNXJavaExporter.exportJavaToFile(
                        module, o.exampleInputs, eo, file);
            }
            case SAFE_TENSORS: {
                return org.bytedeco.pytorch.export.SafeTensorsExporter.export(
                        module, file, o.architecture, o.extraConfig);
            }
            case GGUF: {
                return org.bytedeco.pytorch.export.GGUFExporter.export(
                        module, file, o.architecture);
            }
            case PICKLE:
                throw new IOException("PICKLE 格式不支持从模块导出（只支持导入）");
            default:
                throw new IOException("未支持的导出格式: " + format);
        }
    }

    // ------------------------------------------------------------------
    // ONNX：Python 风格入口（对齐 torch.onnx.export）
    // ------------------------------------------------------------------

    /**
     * 把 {@link Options} 翻译成 {@link ExportOptions}。
     *
     * @param o 导出选项
     * @return ONNX 导出选项
     */
    private static ExportOptions toExportOptions(Options o) {
        ExportOptions eo = new ExportOptions().opsetVersion(o.opsetVersion);
        if (o.inputNames != null) eo.inputNames(o.inputNames);
        if (o.outputNames != null) eo.outputNames(o.outputNames);
        eo.dynamicShapes(o.dynamicShapes);
        eo.useExternalData = o.externalData;
        eo.externalDataFileName = o.externalDataFileName;
        eo.externalDataThreshold = o.externalDataThreshold;
        eo.verify = o.verify;
        eo.report = o.report;
        eo.artifactsDir = o.artifactsDir;
        eo.dynamo = o.dynamo;
        return eo;
    }

    /**
     * <b>Python 风格的 ONNX 导出</b> —— 对齐 {@code torch.onnx.export}。
     *
     * <p>Python 侧：
     * <pre>{@code
     * torch.onnx.export(
     *     model, (x,), "net.onnx",
     *     input_names=["input"], output_names=["output"],
     *     opset_version=18,
     *     dynamo=True,
     *     external_data=False,
     *     verify=True,
     *     report=True,
     *     artifacts_dir="./onnx_artifacts",
     * )
     * }</pre>
     *
     * <p>Java 侧：
     * <pre>{@code
     * Exports.onnx(model, new Tensor[]{x}, new File("net.onnx"),
     *     new Exports.Options()
     *         .opsetVersion(18)
     *         .inputNames("input")
     *         .outputNames("output")
     *         .dynamo(true)
     *         .verify(true)
     *         .report(true)
     *         .artifactsDir("./onnx_artifacts"));
     * }</pre>
     *
     * <p><b>默认走 Java ONNX 通路</b>（纯 Java 翻译 + 官方 schema 校验）。</p>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入（对应 Python 的 {@code args} 元组）
     * @param file          输出文件（对应 Python 的 {@code f}）
     * @param options       导出选项
     * @return 输出文件
     * @throws IOException 写文件失败
     */
    public static File onnx(Module module, Tensor[] exampleInputs, File file,
                            Options options) throws IOException {
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        Options o = options != null ? options : new Options();
        ExportOptions eo = toExportOptions(o);
        // ★ 开了外部数据就走流式通路 ★
        //
        // 大模型权重好几个 GB，走内存缓冲时同一份权重会在堆上出现 3 份，
        // 直接 OOM。流式通路把权重直接写进磁盘文件，内存里只留图本体。
        OnnxExportProgram prog = eo.useExternalData
                ? ONNXJavaExporter.exportProgramToFile(
                        module, exampleInputs, eo, file)
                : ONNXJavaExporter.exportProgram(
                        module, exampleInputs, eo, file.getName());
        prog.save(file);
        maybeReport(prog, o);
        return file;
    }

    /**
     * <b>Python 风格的 ONNX 导出</b>（路径形式）。
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param path          输出路径
     * @param options       导出选项
     * @return 输出文件
     * @throws IOException 写文件失败
     */
    public static File onnx(Module module, Tensor[] exampleInputs, String path,
                            Options options) throws IOException {
        return onnx(module, exampleInputs, new File(path), options);
    }

    /**
     * <b>Python 风格的 ONNX 导出</b>，只返回产物对象（对应 Python 里
     * 不传 {@code f}、只拿 {@code prog} 的用法）。
     *
     * <pre>{@code
     * OnnxExportProgram prog = Exports.onnxProgram(model, new Tensor[]{x},
     *         new Exports.Options().opsetVersion(18));
     * prog.save("net.onnx");
     * }</pre>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param options       导出选项
     * @return 导出产物
     */
    public static OnnxExportProgram onnxProgram(Module module, Tensor[] exampleInputs,
                                                 Options options) {
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("模块不能为空");
        }
        Options o = options != null ? options : new Options();
        ExportOptions eo = toExportOptions(o);
        OnnxExportProgram prog = ONNXJavaExporter.exportProgram(
                module, exampleInputs, eo, "model.onnx");
        maybeReport(prog, o);
        return prog;
    }

    /**
     * <b>显式走 C++ 通路</b>导出 ONNX（保留旧行为）。
     *
     * <p>Java 通路是默认；需要与 libtorch 原生导出器逐字节比对时用这个。</p>
     *
     * @param module        eager 模块
     * @param exampleInputs 示例输入
     * @param file          输出文件
     * @param options       导出选项
     * @return 输出文件
     * @throws IOException 写文件失败
     */
    public static File exportCppOnnx(Module module, Tensor[] exampleInputs, File file,
                                     Options options) throws IOException {
        Options o = options != null ? options : new Options();
        ExportOptions eo = new ExportOptions().opsetVersion(o.opsetVersion);
        if (o.inputNames != null) eo.inputNames(o.inputNames);
        if (o.outputNames != null) eo.outputNames(o.outputNames);
        return ONNXExporter.exportToFile(module, exampleInputs, eo, file);
    }

    /** 按选项打印 / 落盘诊断报告。 */
    private static void maybeReport(OnnxExportProgram prog, Options o) {
        if (!o.report) {
            return;
        }
        String r = prog.getReport();
        System.out.println(r);
        if (o.artifactsDir != null && !o.artifactsDir.isEmpty()) {
            try {
                File dir = new File(o.artifactsDir);
                dir.mkdirs();
                java.nio.file.Files.write(
                        new File(dir, "onnx_export_report.txt").toPath(),
                        r.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            } catch (IOException e) {
                System.err.println("[ONNX 导出] 报告落盘失败: " + e.getMessage());
            }
        }
    }

    // ------------------------------------------------------------------
    // 导入
    // ------------------------------------------------------------------

    /**
     * 从文件导入模型，按后缀自动识别格式。
     *
     * <p>返回类型：</p>
     * <ul>
     *   <li>{@link JitModule} —— TorchScript / AOT / ONNX 文件</li>
     *   <li>{@link Module} —— safetensors / GGUF / 原生 pickle {@code .pt}</li>
     *   <li>{@link Object} —— 裸 pickle 文件</li>
     * </ul>
     *
     * @param file 模型文件
     * @return 模型对象
     * @throws IOException 读文件失败
     */
    public static Object load(File file) throws IOException {
        return load(ExportFormat.fromExtension(file), file);
    }

    /**
     * 从文件导入模型（路径形式）。
     */
    public static Object load(String path) throws IOException {
        return load(new File(path));
    }

    /**
     * 按指定格式导入模型。
     *
     * @param format 格式
     * @param file   模型文件
     * @return 模型对象
     * @throws IOException 读文件失败
     */
    public static Object load(ExportFormat format, File file) throws IOException {
        if (format == null) throw new IllegalArgumentException("格式不能为 null");
        if (!file.exists()) throw new IOException("文件不存在: " + file);

        switch (format) {
            case NATIVE_PT:
                return ModelLoader.loadNativePt(file);
            case JIT_PT:
                return ModelLoader.loadJit(file);
            case AOT:
                return AOTExporter.load(file);
            case ONNX:
                return ModelLoader.loadOnnx(file);
            case SAFE_TENSORS:
                return ModelLoader.loadModule(file);
            case GGUF:
                return ModelLoader.loadGguf(file);
            case PICKLE:
                return org.bytedeco.pytorch.data.pickle.Pickle.load(file);
            default:
                throw new IOException("未支持的导入格式: " + format);
        }
    }

    /**
     * 按指定格式导入模型（路径形式）。
     */
    public static Object load(ExportFormat format, String path) throws IOException {
        return load(format, new File(path));
    }

    /**
     * 导入成带 forward 的 TorchScript 模块（GGUF 会重建计算图）。
     *
     * @param format 格式
     * @param file   模型文件
     * @return TorchScript 模块
     * @throws IOException 读文件失败
     */
    public static JitModule loadAsJit(ExportFormat format, File file) throws IOException {
        switch (format) {
            case JIT_PT:      return ModelLoader.loadJit(file);
            case AOT:         return AOTExporter.load(file);
            case ONNX:        return ModelLoader.loadOnnx(file);
            case GGUF:        return ModelLoader.loadGgufAsJit(file);
            case NATIVE_PT: {
                // 原生 pickle 只有权重，没有计算图 —— trace 一遍得到 forward
                Module m = ModelLoader.loadNativePt(file);
                throw new IOException("原生 pickle .pt 只有权重，没有计算图；"
                        + "请用 Exports.export(ExportFormat.JIT_PT, ...) 生成可推理模型");
            }
            default:
                throw new IOException("该格式无法导入为 TorchScript 模块: " + format);
        }
    }

    /**
     * 导入成 eager 模块（权重容器）。
     *
     * @param format 格式
     * @param file   模型文件
     * @return eager 模块
     * @throws IOException 读文件失败
     */
    public static Module loadAsModule(ExportFormat format, File file) throws IOException {
        switch (format) {
            case NATIVE_PT:     return ModelLoader.loadNativePt(file);
            case SAFE_TENSORS: return ModelLoader.loadModule(file);
            case GGUF:          return ModelLoader.loadGguf(file);
            case ONNX:          return ModelLoader.loadOnnxAsModule(file);
            default:
                throw new IOException("该格式无法导入为 eager 模块: " + format);
        }
    }

    /**
     * 读取原生 pickle {@code .pt} 里的全部张量（扁平名 -> 张量数据）。
     *
     * @param file {@code .pt} 文件
     * @return 张量表
     * @throws IOException 读文件失败
     */
    public static Map<String, PT.TensorData> loadTensors(File file) throws IOException {
        return NativePT.loadTensors(file);
    }

    /**
     * 读取 safetensors 文件里的全部张量。
     *
     * @param file {@code .safetensors} 文件
     * @return 张量表
     * @throws IOException 读文件失败
     */
    public static Map<String, Tensor> loadSafeTensors(File file) throws IOException {
        return SafeTensors.loadAsTensors(file, /*zeroCopy=*/false);
    }

    // ------------------------------------------------------------------
    // 辅助
    // ------------------------------------------------------------------

    /** 把 eager 模块 trace 成 TorchScript 模块。 */
    private static JitModule toJit(Module module, Options o) {
        return ONNXExporter.script(module, o.exampleInputs, o.className);
    }

    /**
     * 打印各格式的 Python 侧加载方式（辅助信息）。
     *
     * @return 格式名 -> Python 加载方式
     */
    public static Map<String, String> pythonLoadHints() {
        Map<String, String> m = new LinkedHashMap<>();
        for (ExportFormat f : ExportFormat.values()) {
            m.put(f.key(), f.pythonHint());
        }
        return m;
    }
}
