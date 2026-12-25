/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.conversion;
import org.bytedeco.pytorch.nn.options.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.quantizer.*;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.aot.AOTExporter;
import org.bytedeco.pytorch.export.GGUFExporter;
import org.bytedeco.pytorch.export.SafeTensorsExporter;
import org.bytedeco.pytorch.exports.ExportFormat;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.quantizer.ModelQuantizer;
import org.bytedeco.pytorch.quantizer.QuantConfig;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * <b>模型格式 / 数据精度转换工具</b> —— 把一个模型在
 * 「六种格式 × 多种精度」之间自由转换。
 *
 * <p>本类是 {@link ModelQuantizer} / {@link QuantExporter} 的<b>统一门面</b>：
 * 它把「改精度」与「换格式」两件事组合成一个可链式的调用，同时补齐
 * Python 侧的 API 语义（{@code torch.Tensor.to} / {@code torch.save} /
 * {@code safetensors.torch.save_file} / {@code torch.onnx.export(dtype=)}）。</p>
 *
 * <h2>Python 对照</h2>
 * <pre>
 *   # Python
 *   model.half()                                  # 改精度
 *   torch.save(model.state_dict(), "m.pt")        # 原生 pickle
 *   torch.jit.save(scripted, "m_ts.pt")           # TorchScript 归档
 *   safetensors.torch.save_file(sd, "m.safetensors")
 *   torch.onnx.export(model, args, "m.onnx", dtype=torch.float16)
 *
 *   # 本项目
 *   ModelFormatConverter.convert(model, ExportFormat.NATIVE_PT, dir)
 *   ModelFormatConverter.toDtype(model, ModelDtype.FLOAT16)
 * </pre>
 *
 * <h2>六种格式的语义边界（务必分清）</h2>
 * <table border="1">
 *   <caption>格式语义</caption>
 *   <tr><th>格式</th><th>装的是什么</th><th>Python 侧读取</th></tr>
 *   <tr><td>{@link ExportFormat#NATIVE_PT}</td><td>state_dict（权重 + buffer）</td>
 *       <td>{@code torch.load(p, weights_only=True)}</td></tr>
 *   <tr><td>{@link ExportFormat#JIT_PT}</td><td>TorchScript 归档（<b>含计算图</b>）</td>
 *       <td>{@code torch.jit.load(p)}</td></tr>
 *   <tr><td>{@link ExportFormat#AOT}</td><td>AOT 归档（序列化后的 C++ 对象）</td>
 *       <td>{@code torch.jit.load(p)}</td></tr>
 *   <tr><td>{@link ExportFormat#ONNX}</td><td>ONNX 计算图</td>
 *       <td>{@code onnxruntime.InferenceSession(p)}</td></tr>
 *   <tr><td>{@link ExportFormat#SAFE_TENSORS}</td><td>权重张量（+ config.json）</td>
 *       <td>{@code safetensors.torch.load_file(p)}</td></tr>
 *   <tr><td>{@link ExportFormat#GGUF}</td><td>权重张量（ggml 布局）</td>
 *       <td>{@code gguf.GGUFReader(p)} / llama.cpp</td></tr>
 * </table>
 *
 * <p><b>关键区别</b>：{@code NATIVE_PT} 只装权重，<b>没有网络结构</b>；
 * {@code JIT_PT} / {@code ONNX} / {@code AOT} 装的是<b>计算图</b>。
 * 所以前者的回读必须配合「同结构的新实例」，后者的回读自带结构。</p>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * // 1) 只换格式
 * ModelFormatConverter.Result r = ModelFormatConverter.convert(
 *         model, ExportFormat.GGUF, new File("out/"), "qwen2");
 *
 * // 2) 先改精度再换格式
 * ModelFormatConverter.toDtype(model, ModelDtype.FLOAT16);
 * ModelFormatConverter.convert(model, ExportFormat.ONNX, outDir, "qwen2");
 *
 * // 3) 一步到位（精度 + 量化 + 格式）
 * ModelFormatConverter.Options opts = ModelFormatConverter.Options.builder()
 *         .dtype(ModelDtype.FLOAT16)
 *         .quantize(QuantConfig.int4GroupWise(128))
 *         .build();
 * ModelFormatConverter.convert(model, ExportFormat.SAFE_TENSORS, outDir, "qwen2", opts);
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class ModelFormatConverter {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private ModelFormatConverter() { }

    // ==================================================================
    // 转换选项
    // ==================================================================

    /** 转换选项。 */
    public static final class Options {
        /** 目标精度（null = 保持模型当前精度）。 */
        public ModelDtype dtype;
        /** 量化配置（null = 不量化）。 */
        public QuantConfig quantize;
        /** 目标精度用于量化时的计算精度（null = 与 dtype 相同）。 */
        public ModelDtype quantComputeDtype;
        /** ONNX 导出用的 opset。 */
        public long opsetVersion = 17;
        /** ONNX 是否用 external data（>2GiB 的模型必须开）。 */
        public boolean onnxExternalData = true;
        /** TorchScript 导出是否开启动态序列长度。 */
        public boolean jitDynamicShape = true;
        /** 序列长度所在维度。 */
        public int jitSeqDim = 1;
        /** AOT 导出设备。 */
        public String aotDevice = "cpu";
        /** 架构名（写进 config.json / GGUF metadata）。 */
        public String architecture = "llama";
        /** 示例输入（图格式导出必需）。 */
        public Tensor[] exampleInputs;
        /** 额外的 config.json 字段。 */
        public Map<String, Object> extraConfig = new LinkedHashMap<>();

        public Options dtype(ModelDtype d) { this.dtype = d; return this; }
        public Options quantize(QuantConfig c) { this.quantize = c; return this; }
        public Options quantComputeDtype(ModelDtype d) { this.quantComputeDtype = d; return this; }
        public Options opsetVersion(long v) { this.opsetVersion = v; return this; }
        public Options onnxExternalData(boolean b) { this.onnxExternalData = b; return this; }
        public Options jitDynamicShape(boolean b) { this.jitDynamicShape = b; return this; }
        public Options jitSeqDim(int d) { this.jitSeqDim = d; return this; }
        public Options aotDevice(String d) { this.aotDevice = d; return this; }
        public Options architecture(String a) { this.architecture = a; return this; }
        public Options exampleInputs(Tensor[] t) { this.exampleInputs = t; return this; }
        public Options extraConfig(Map<String, Object> m) { this.extraConfig = m; return this; }

        public static Options builder() { return new Options(); }

        /** 默认选项。 */
        public static Options defaults() { return new Options(); }
    }

    // ==================================================================
    // 转换结果
    // ==================================================================

    /** 一次转换的产物清单。 */
    public static final class Result {
        private final Map<ExportFormat, File> files = new LinkedHashMap<>();
        private final Map<ExportFormat, String> errors = new LinkedHashMap<>();
        private final Map<ExportFormat, Long> sizes = new LinkedHashMap<>();
        private ModelDtype appliedDtype;
        private ModelQuantizer.QuantizedModel quantized;

        /** 成功产出的文件。 */
        public Map<ExportFormat, File> files() { return files; }
        /** 失败的格式及原因。 */
        public Map<ExportFormat, String> errors() { return errors; }
        /** 各格式的字节数。 */
        public Map<ExportFormat, Long> sizes() { return sizes; }
        /** 实际生效的精度（null = 未改）。 */
        public ModelDtype appliedDtype() { return appliedDtype; }
        /** 量化结果（null = 未量化）。 */
        public ModelQuantizer.QuantizedModel quantized() { return quantized; }

        void record(ExportFormat f, File file) {
            files.put(f, file);
            sizes.put(f, file.length());
        }

        void recordError(ExportFormat f, String msg) { errors.put(f, msg); }

        /** 全部成功？ */
        public boolean allOk() { return errors.isEmpty() && !files.isEmpty(); }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder("ModelFormatConverter.Result{\n");
            for (Map.Entry<ExportFormat, File> e : files.entrySet()) {
                sb.append("  ").append(e.getKey().key())
                  .append(" → ").append(e.getValue().getName())
                  .append(" (").append(sizes.get(e.getKey())).append(" bytes)\n");
            }
            for (Map.Entry<ExportFormat, String> e : errors.entrySet()) {
                sb.append("  ").append(e.getKey().key())
                  .append(" FAILED: ").append(e.getValue()).append('\n');
            }
            if (appliedDtype != null) sb.append("  dtype = ").append(appliedDtype).append('\n');
            return sb.append('}').toString();
        }
    }

    // ==================================================================
    // 主入口
    // ==================================================================

    /**
     * 把模型转换成目标格式。
     *
     * @param module       源模型
     * @param target       目标格式
     * @param outDir       输出目录
     * @param architecture 架构名（写进 config.json / GGUF metadata）
     */
    public static Result convert(Module module, ExportFormat target, File outDir,
                                 String architecture) {
        return convert(module, target, outDir, architecture, Options.defaults());
    }

    /**
     * 把模型转换成目标格式（可同时改精度 / 量化）。
     *
     * @param module       源模型
     * @param target       目标格式
     * @param outDir       输出目录
     * @param architecture 架构名
     * @param options      转换选项
     */
    public static Result convert(Module module, ExportFormat target, File outDir,
                                 String architecture, Options options) {
        Result result = new Result();
        if (module == null || module.isNull()) {
            throw new IllegalArgumentException("源模块不能为空");
        }
        if (target == null) throw new IllegalArgumentException("目标格式不能为空");
        Options o = options != null ? options : Options.defaults();
        if (architecture != null && !architecture.isEmpty()) o.architecture = architecture;
        outDir.mkdirs();

        // ---- 1) 改精度 ----
        if (o.dtype != null) {
            int n = toDtypeInPlace(module, o.dtype);
            result.appliedDtype = o.dtype;
            System.out.println("[转换] 精度 → " + o.dtype + "（" + n + " 个张量）");
        }

        // ---- 2) 量化（把量化后的权重写回源模块）----
        if (o.quantize != null) {
            try (ModelQuantizer.QuantizedModel qm = ModelQuantizer.quantize(module, o.quantize)) {
                int n = qm.applyTo(module);
                result.quantized = qm;
                System.out.println("[转换] 量化 " + o.quantize.weight().dtype
                        + " → 写回 " + n + " 个参数");
            }
        }

        // ---- 3) 导出到目标格式 ----
        try {
            File f = export(module, target, outDir, o);
            result.record(target, f);
            System.out.println("[转换] " + target.key() + " → " + f.getName()
                    + " (" + f.length() / 1024 / 1024 + " MB)");
        } catch (Throwable t) {
            result.recordError(target, String.valueOf(t.getMessage()));
            System.out.println("[转换] " + target.key() + " 失败: " + t.getMessage());
        }
        return result;
    }

    /**
     * 一次性导出到<b>全部六种</b>格式。
     *
     * <p>图格式（ONNX / AOT / JIT_PT）需要示例输入；没给就跳过并在
     * {@link Result#errors()} 里记原因。</p>
     */
    public static Result convertAll(Module module, File outDir, String architecture,
                                    Options options) {
        Result result = new Result();
        Options o = options != null ? options : Options.defaults();

        // 精度 / 量化只做一次
        if (o.dtype != null) {
            int n = toDtypeInPlace(module, o.dtype);
            result.appliedDtype = o.dtype;
            System.out.println("[转换] 精度 → " + o.dtype + "（" + n + " 个张量）");
        }
        if (o.quantize != null) {
            try (ModelQuantizer.QuantizedModel qm = ModelQuantizer.quantize(module, o.quantize)) {
                int n = qm.applyTo(module);
                result.quantized = qm;
                System.out.println("[转换] 量化 → 写回 " + n + " 个参数");
            }
        }

        for (ExportFormat f : new ExportFormat[]{
                ExportFormat.SAFE_TENSORS, ExportFormat.GGUF, ExportFormat.NATIVE_PT,
                ExportFormat.JIT_PT, ExportFormat.ONNX, ExportFormat.AOT}) {
            try {
                File out = export(module, f, outDir, o);
                result.record(f, out);
            } catch (Throwable t) {
                result.recordError(f, String.valueOf(t.getMessage()));
            }
        }
        return result;
    }

    // ==================================================================
    // 单格式导出
    // ==================================================================

    /**
     * 按目标格式导出（不改精度、不量化）。
     *
     * @param module 源模型
     * @param target 目标格式
     * @param outDir 输出目录
     * @param options 选项
     * @return 产出的文件
     */
    public static File export(Module module, ExportFormat target, File outDir,
                              Options options) throws IOException {
        Options o = options != null ? options : Options.defaults();
        outDir.mkdirs();
        switch (target) {
            case SAFE_TENSORS: {
                // safetensors 是「目录」语义：model.safetensors + config.json
                return SafeTensorsExporter.export(module, outDir, o.architecture,
                        o.extraConfig.isEmpty() ? null : o.extraConfig);
            }
            case GGUF: {
                File f = new File(outDir, "model.gguf");
                GGUFExporter.export(module, f, o.architecture);
                return f;
            }
            case NATIVE_PT: {
                // ★ 原生 pickle .pt：只有 state_dict，没有计算图 ★
                File f = new File(outDir, "model.pt");
                ModelLoader.saveNativePt(module, f);
                return f;
            }
            case JIT_PT: {
                // ★ TorchScript 归档 .pt：含计算图 ★
                requireInputs(o, target);
                JitModule jm = o.jitDynamicShape
                        ? ONNXExporter.script(module, o.exampleInputs, "ConvertedModel", o.jitSeqDim)
                        : ONNXExporter.script(module, o.exampleInputs, "ConvertedModel");
                File f = new File(outDir, "model_jit.pt");
                jm.save(f.getAbsolutePath());
                return f;
            }
            case ONNX: {
                requireInputs(o, target);
                ExportOptions eo = new ExportOptions().opsetVersion(o.opsetVersion);
                File f = new File(outDir, "model.onnx");
                if (o.onnxExternalData) {
                    // >2GiB 的模型必须走 external data（protobuf 单条消息上限 2GiB）
                    eo.externalData(f.getAbsolutePath(), true, 0);
                }
                ONNXExporter.exportToFile(module, o.exampleInputs, eo, f);
                return f;
            }
            case AOT: {
                requireInputs(o, target);
                File f = new File(outDir, "model.ptm");
                AOTExporter.export(module, o.exampleInputs,
                        new AOTExporter.Options().device(o.aotDevice), f);
                return f;
            }
            case PICKLE: {
                File f = new File(outDir, "model.pkl");
                ModelLoader.saveNativePt(module, f);
                return f;
            }
            default:
                throw new IOException("不支持的目标格式: " + target);
        }
    }

    private static void requireInputs(Options o, ExportFormat target) throws IOException {
        if (o.exampleInputs == null || o.exampleInputs.length == 0) {
            throw new IOException(target.key() + " 是「图格式」，导出需要示例输入"
                    + "（Options.exampleInputs(...)）");
        }
    }

    // ==================================================================
    // 精度转换
    // ==================================================================

    /**
     * 把模型的所有浮点参数 / buffer 转成目标精度（<b>原地</b>）。
     *
     * <p>等价于 Python 的 {@code model.to(torch.float16)} 或
     * {@code model.half()} / {@code model.bfloat16()}。</p>
     *
     * <p><b>只转浮点</b>：整型 buffer（position_ids 之类）保持原样，
     * 否则位置编码会被转成 float 而改变语义。</p>
     *
     * @param module 模型
     * @param dtype  目标精度
     * @return 实际转换的张量个数
     */
    public static int toDtypeInPlace(Module module, ModelDtype dtype) {
        if (module == null || module.isNull()) throw new IllegalArgumentException("模块不能为空");
        if (dtype == null) throw new IllegalArgumentException("目标 dtype 不能为空");
        int n = 0;
        for (Tensor t : allTensors(module).values()) {
            if (t == null || !t.defined()) continue;
            if (!org.bytedeco.pytorch.global.torch.isFloatingType(t.scalar_type())) continue;
            if (t.scalar_type() == dtype.scalarType()) continue;
            t.to(dtype.scalarType());
            n++;
        }
        return n;
    }

    /**
     * 取得一份<b>新</b>的、目标精度的权重表（原模块不动）。
     *
     * <p>对应 Python 的
     * {@code {k: v.to(dtype) for k, v in model.state_dict().items()}}。</p>
     */
    public static Map<String, Tensor> weightsInDtype(Module module, ModelDtype dtype) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : allTensors(module).entrySet()) {
            Tensor t = e.getValue();
            if (t == null || !t.defined()) continue;
            if (dtype != null
                    && org.bytedeco.pytorch.global.torch.isFloatingType(t.scalar_type())) {
                out.put(e.getKey(), t.to(dtype.scalarType()));
            } else {
                out.put(e.getKey(), t);
            }
        }
        return out;
    }

    /** 收集模块的全部参数 + buffer（名字 → 张量）。 */
    public static Map<String, Tensor> allTensors(Module module) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        if (module == null || module.isNull()) return out;
        out.putAll(GGUFExporter.collectNamedParameters(module));
        out.putAll(GGUFExporter.collectNamedBuffers(module));
        return out;
    }

    // ==================================================================
    // 跨格式读取（回读校验用）
    // ==================================================================

    /**
     * 从任意一种格式里读回<b>权重表</b>（名字 → 张量）。
     *
     * <p>只对「权重容器」类格式有效：
     * {@link ExportFormat#SAFE_TENSORS} / {@link ExportFormat#GGUF} /
     * {@link ExportFormat#NATIVE_PT}。图格式（ONNX / AOT / JIT_PT）
     * 请用 {@link #loadGraph}。</p>
     */
    public static Map<String, Tensor> loadWeights(File file, ExportFormat format)
            throws IOException {
        switch (format) {
            case SAFE_TENSORS:
                return org.bytedeco.pytorch.data.safetensors.SafeTensors
                        .loadAsTensors(file, /*zeroCopy=*/false);
            case GGUF:
                try (org.bytedeco.pytorch.data.gguf.GGUFReader r =
                             new org.bytedeco.pytorch.data.gguf.GGUFReader(file)) {
                    return r.loadAll();
                }
            case NATIVE_PT:
            case PICKLE: {
                Module m = ModelLoader.loadNativePt(file);
                return allTensors(m);
            }
            default:
                throw new IOException(format.key() + " 是图格式，不提供权重表读取；"
                        + "请用 loadGraph(...)");
        }
    }

    /**
     * 从任意一种格式里读回<b>计算图</b>（JitModule）。
     *
     * <p>用于「导出后能不能正常推理加载」的校验。</p>
     */
    public static JitModule loadGraph(File file, ExportFormat format) throws IOException {
        switch (format) {
            case JIT_PT:
            case AOT:
                return ModelLoader.loadJit(file);
            case ONNX:
                return ModelLoader.loadOnnx(file);
            case GGUF:
                return ModelLoader.loadGgufAsJit(file);
            default:
                throw new IllegalArgumentException(
                        format.key() + " 不含计算图（只有权重），不能 loadGraph");
        }
    }

    // ==================================================================
    // 描述 / 报告
    // ==================================================================

    /** 描述一个模型：参数量、精度、格式可导出性。 */
    public static Map<String, Object> describe(Module module) {
        Map<String, Object> m = new LinkedHashMap<>();
        Map<String, Tensor> all = allTensors(module);
        long params = 0;
        long bytes = 0;
        Map<String, Long> byDtype = new LinkedHashMap<>();
        for (Tensor t : all.values()) {
            if (t == null || !t.defined()) continue;
            params += t.numel();
            bytes += t.numel() * t.element_size();
            String d = t.scalar_type().toString().replace("ScalarType.", "").toLowerCase();
            byDtype.merge(d, t.numel(), Long::sum);
        }
        m.put("tensor_count", all.size());
        m.put("parameter_count", params);
        m.put("bytes", bytes);
        m.put("dtype_histogram", byDtype);
        m.put("exportable_formats", exportableFormats(module));
        return m;
    }

    /**
     * 列出这个模型「现在就能导出」的格式。
     *
     * <p>「能导出」的判据：图格式需要示例输入，权重容器格式总是可以。</p>
     */
    public static List<ExportFormat> exportableFormats(Module module) {
        List<ExportFormat> out = new ArrayList<>();
        for (ExportFormat f : ExportFormat.values()) {
            switch (f) {
                case SAFE_TENSORS:
                case GGUF:
                case NATIVE_PT:
                case PICKLE:
                    out.add(f);
                    break;
                default:
                    break;
            }
        }
        return out;
    }
}
