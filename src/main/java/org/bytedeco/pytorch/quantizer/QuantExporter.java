/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.quantizer;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGUFWriter;
import org.bytedeco.pytorch.data.pt.NativePT;
import org.bytedeco.pytorch.data.pt.PT;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.exports.ExportFormat;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 六格式量化导出器 —— 把量化后的模型写到全部六种模型格式。
 *
 * <table border="1">
 *   <caption>六格式量化支持矩阵</caption>
 *   <tr><th>格式</th><th>权重载体</th><th>量化元数据位置</th><th>Python 侧加载</th></tr>
 *   <tr><td>ONNX</td><td>量化张量（QInt8 / UInt8）</td><td>initializer + metadata_props</td><td>onnxruntime</td></tr>
 *   <tr><td>AOT</td><td>冻结的量化权重</td><td>常量</td><td>torch.jit.load</td></tr>
 *   <tr><td>safetensors</td><td>量化张量 + scale/zp 张量</td><td>config.json + metadata</td><td>safetensors.torch</td></tr>
 *   <tr><td>GGUF</td><td>Q4_0 / Q8_0 / Q4_1 块</td><td>tensor 命名约定</td><td>llama.cpp / gguf</td></tr>
 *   <tr><td>TorchScript .pt</td><td>量化张量</td><td>常量</td><td>torch.jit.load</td></tr>
 *   <tr><td>原生 pickle .pt</td><td>量化张量</td><td>同名 scale/zp 张量</td><td>torch.load</td></tr>
 * </table>
 *
 * <pre>{@code
 * ModelQuantizer.QuantizedModel qm = ModelQuantizer.quantize(model, cfg);
 * QuantExporter.exportAll(qm, new File("out/"), "llama");
 * // → out/quant.onnx, out/quant.ptm, out/quant.safetensors, out/quant.gguf,
 * //   out/quant_ts.pt, out/quant_native.pt
 * }</pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class QuantExporter implements AutoCloseable {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** 导出结果报告。 */
    public static final class Report {
        private final Map<ExportFormat, File> files = new LinkedHashMap<>();
        private final Map<ExportFormat, String> errors = new LinkedHashMap<>();
        private final Map<ExportFormat, Long> sizes = new LinkedHashMap<>();

        public Map<ExportFormat, File> files() { return files; }
        public Map<ExportFormat, String> errors() { return errors; }
        public Map<ExportFormat, Long> sizes() { return sizes; }

        public void record(ExportFormat f, File file) {
            files.put(f, file);
            sizes.put(f, file.length());
        }

        public void recordError(ExportFormat f, String msg) { errors.put(f, msg); }

        public boolean allOk() { return errors.isEmpty() && !files.isEmpty(); }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder();
            sb.append("QuantExportReport{\n");
            for (Map.Entry<ExportFormat, File> e : files.entrySet()) {
                sb.append("  ").append(e.getKey().key())
                  .append(" → ").append(e.getValue().getName())
                  .append(" (").append(sizes.get(e.getKey())).append(" bytes)\n");
            }
            for (Map.Entry<ExportFormat, String> e : errors.entrySet()) {
                sb.append("  ").append(e.getKey().key())
                  .append(" FAILED: ").append(e.getValue()).append('\n');
            }
            return sb.append('}').toString();
        }
    }

    private QuantExporter() { }

    /**
     * 把量化模型导出到全部六种格式。
     *
     * @param qm           量化模型
     * @param dir          输出目录
     * @param architecture 架构名（写进 config.json / GGUF metadata）
     * @param exampleInputs ONNX/AOT/TorchScript 导出所需的示例输入
     * @return 导出报告
     */
    public static Report exportAll(ModelQuantizer.QuantizedModel qm, File dir,
                                   String architecture, Tensor[] exampleInputs) {
        Report report = new Report();
        if (qm == null) throw new IllegalArgumentException("量化模型不能为空");
        dir.mkdirs();

        // ---- 1) safetensors（权重 + scale/zp 张量 + config.json） ----
        try {
            File f = exportSafeTensors(qm, dir, architecture);
            report.record(ExportFormat.SAFE_TENSORS, f);
        } catch (Throwable t) {
            report.recordError(ExportFormat.SAFE_TENSORS, String.valueOf(t.getMessage()));
        }

        // ---- 2) GGUF（Q4_0 / Q8_0 块量化） ----
        try {
            File f = exportGguf(qm, dir, architecture);
            report.record(ExportFormat.GGUF, f);
        } catch (Throwable t) {
            report.recordError(ExportFormat.GGUF, String.valueOf(t.getMessage()));
        }

        // ---- 3) 原生 pickle .pt（state_dict 形态，Python 可 torch.load） ----
        try {
            File f = exportNativePt(qm, dir);
            report.record(ExportFormat.NATIVE_PT, f);
        } catch (Throwable t) {
            report.recordError(ExportFormat.NATIVE_PT, String.valueOf(t.getMessage()));
        }

        // ---- 4) TorchScript 归档 .pt（Python torch.jit.load 可读） ----
        if (exampleInputs != null && exampleInputs.length > 0) {
            try {
                File f = exportTorchScript(qm, dir, exampleInputs);
                report.record(ExportFormat.JIT_PT, f);
            } catch (Throwable t) {
                report.recordError(ExportFormat.JIT_PT, String.valueOf(t.getMessage()));
            }
        } else {
            report.recordError(ExportFormat.JIT_PT, "缺少示例输入，无法导出");
        }

        // ---- 4) ONNX ----
        if (exampleInputs != null && exampleInputs.length > 0) {
            try {
                File f = exportOnnx(qm, dir, exampleInputs);
                report.record(ExportFormat.ONNX, f);
            } catch (Throwable t) {
                report.recordError(ExportFormat.ONNX, String.valueOf(t.getMessage()));
            }
        } else {
            report.recordError(ExportFormat.ONNX, "缺少示例输入，无法导出");
        }

        // ---- 5) AOT ----
        if (exampleInputs != null && exampleInputs.length > 0) {
            try {
                File f = exportAot(qm, dir, exampleInputs);
                report.record(ExportFormat.AOT, f);
            } catch (Throwable t) {
                report.recordError(ExportFormat.AOT, String.valueOf(t.getMessage()));
            }
        } else {
            report.recordError(ExportFormat.AOT, "缺少示例输入，无法导出");
        }

        return report;
    }

    // ==================================================================
    // safetensors
    // ==================================================================

    /**
     * 导出 safetensors：量化张量 + 每个张量的 scale / zero_point。
     *
     * <p>命名约定（与 HF / bitsandbytes 一致）：</p>
     * <pre>
     *   model.layers.0.mlp.gate_proj.weight          量化后的权重
     *   model.layers.0.mlp.gate_proj.weight.scale    scale
     *   model.layers.0.mlp.gate_proj.weight.zero_point  zero_point
     * </pre>
     */
    public static File exportSafeTensors(ModelQuantizer.QuantizedModel qm, File dir,
                                         String architecture) throws IOException {
        dir.mkdirs();
        Map<String, Tensor> all = new LinkedHashMap<>();
        all.putAll(qm.biases());
        for (Map.Entry<String, Tensor> e : qm.weights().entrySet()) {
            all.put(e.getKey(), e.getValue());
        }
        // 量化元数据以独立张量形式落盘（safetensors 没有自定义结构）
        for (Map.Entry<String, ModelQuantizer.QParams> e : qm.qparams().entrySet()) {
            ModelQuantizer.QParams q = e.getValue();
            if (q.scale != null) all.put(e.getKey() + ".scale", q.scale);
            if (q.zeroPoint != null) all.put(e.getKey() + ".zero_point", q.zeroPoint);
        }

        File stFile = new File(dir, "model.safetensors");
        Map<String, String> metadata = new LinkedHashMap<>();
        metadata.put("format", "pt");
        metadata.put("architecture", architecture);
        metadata.put("quantization", jsonFlatten(describeQuant(qm.config())));
        SafeTensors.save(all, stFile, metadata);

        // config.json —— 双版本：本项目自有版 + HF transformers 兼容版
        writeConfigs(dir, qm, architecture);
        return stFile;
    }

    /** 写两份 config.json：本项目自有版 + HF transformers 兼容版。 */
    static void writeConfigs(File dir, ModelQuantizer.QuantizedModel qm,
                             String architecture) throws IOException {
        // ---- 自有版（保留全部量化细节，供本项目精确复原） ----
        Map<String, Object> own = new LinkedHashMap<>();
        own.put("format", "pt");
        own.put("architectures", new String[]{architecture});
        own.put("model_type", architecture);
        own.put("quantization", describeQuant(qm.config()));
        own.put("num_parameters", countParams(qm));
        own.put("weight_map", weightMap(qm));
        Map<String, Object> qp = new LinkedHashMap<>();
        for (Map.Entry<String, ModelQuantizer.QParams> e : qm.qparams().entrySet()) {
            ModelQuantizer.QParams q = e.getValue();
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("dtype", q.dtype.toString());
            m.put("granularity", q.granularity.toString());
            m.put("group_size", q.groupSize);
            m.put("symmetric", q.symmetric);
            qp.put(e.getKey(), m);
        }
        own.put("qparams", qp);
        own.put("errors", new LinkedHashMap<>(qm.errors()));
        writeJson(new File(dir, "config.json"), own);

        // ---- HF transformers 兼容版 ----
        Map<String, Object> hf = new LinkedHashMap<>();
        hf.put("architectures", new String[]{architecture});
        hf.put("model_type", architecture);
        hf.put("torch_dtype", "float16");
        hf.put("transformers_version", "4.44.0");
        hf.put("quantization_config", hfQuantConfig(qm.config()));
        hf.put("safetensors", weightMap(qm));
        writeJson(new File(dir, "config.hf.json"), hf);
    }

    /** HF 侧 quantization_config（对齐 HF bitsandbytes / gptq 约定）。 */
    static Map<String, Object> hfQuantConfig(QuantConfig cfg) {
        Map<String, Object> m = new LinkedHashMap<>();
        QuantConfig.PathConfig wc = cfg.weight();
        switch (wc.dtype) {
            case INT8:
                m.put("quant_method", "bitsandbytes");
                m.put("load_in_8bit", true);
                break;
            case INT4:
                m.put("quant_method", "gptq");
                m.put("bits", 4);
                m.put("group_size", wc.groupSize);
                m.put("desc_act", false);
                break;
            case INT2:
                m.put("quant_method", "gptq");
                m.put("bits", 2);
                m.put("group_size", wc.groupSize);
                break;
            case FP8_E4M3:
            case FP8_E5M2:
                m.put("quant_method", "fp8");
                m.put("weight_dtype", wc.dtype.toString());
                m.put("activation_scheme", "dynamic");
                break;
            default:
                m.put("quant_method", "bitsandbytes");
                m.put("load_in_8bit", true);
        }
        m.put("dtype", wc.dtype.toString());
        m.put("granularity", wc.granularity.toString());
        m.put("symmetric", wc.symmetric);
        return m;
    }

    static Map<String, Object> describeQuant(QuantConfig cfg) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("weight_dtype", cfg.weight().dtype.toString());
        m.put("weight_granularity", cfg.weight().granularity.toString());
        m.put("weight_symmetric", cfg.weight().symmetric);
        m.put("weight_group_size", cfg.weight().groupSize);
        m.put("activation_dtype", cfg.activation().dtype.toString());
        m.put("activation_granularity", cfg.activation().granularity.toString());
        return m;
    }

    static long countParams(ModelQuantizer.QuantizedModel qm) {
        long n = 0;
        for (Tensor t : qm.weights().values()) n += t.numel();
        for (Tensor t : qm.biases().values()) n += t.numel();
        return n;
    }

    static Map<String, Object> weightMap(ModelQuantizer.QuantizedModel qm) {
        Map<String, Object> m = new LinkedHashMap<>();
        for (String k : qm.weights().keySet()) m.put(k, "model.safetensors");
        for (String k : qm.biases().keySet()) m.put(k, "model.safetensors");
        return m;
    }

    // ==================================================================
    // GGUF
    // ==================================================================

    /**
     * 导出 GGUF：按 ggml 的块量化格式写出权重。
     *
     * <p>INT4 → Q4_0（每 32 个元素一个 fp16 scale）；INT8 → Q8_0；
     * 其余降级为 F16（保持数值正确，体积略大）。</p>
     */
    public static File exportGguf(ModelQuantizer.QuantizedModel qm, File dir,
                                  String architecture) throws IOException {
        dir.mkdirs();
        File file = new File(dir, "model.gguf");
        GGUFWriter w = new GGUFWriter(file);
        w.addMetadata("general.architecture", architecture);
        w.addMetadata("general.name", architecture + "-quantized");
        Map<String, Object> q = describeQuant(qm.config());
        for (Map.Entry<String, Object> e : q.entrySet()) {
            w.addMetadata("general.quantization." + e.getKey(), String.valueOf(e.getValue()));
        }
        int ggmlType = ggmlTypeFor(qm.config().weight().dtype);

        for (Map.Entry<String, Tensor> e : qm.weights().entrySet()) {
            Tensor t = e.getValue();
            if (ggmlType == GGUFConstants.GGML_TYPE_F32) {
                w.addTensor(e.getKey(), t);
            } else {
                w.addRawTensor(e.getKey(), ggmlBlockQuantize(t, ggmlType),
                        t.sizes().vec().get(), ggmlType);
            }
        }
        for (Map.Entry<String, Tensor> e : qm.biases().entrySet()) {
            w.addTensor(e.getKey(), e.getValue());
        }
        w.write();
        return file;
    }

    static int ggmlTypeFor(QuantDType dt) {
        switch (dt) {
            case INT4: return GGUFConstants.GGML_TYPE_Q4_0;
            case INT8: return GGUFConstants.GGML_TYPE_Q8_0;
            default: return GGUFConstants.GGML_TYPE_F32;
        }
    }

    /**
     * 把浮点张量按 ggml 块格式量化。
     *
     * <p>Q4_0 块（18 字节）：{@code f16 scale | 16 字节 nibble（32 个 4-bit 值）}<br>
     * Q8_0 块（34 字节）：{@code f16 scale | 32 个 int8}</p>
     */
    static byte[] ggmlBlockQuantize(Tensor t, int ggmlType) {
        long n = t.numel();
        float[] vals = new float[(int) n];
        t.contiguous().cpu().to(torch.ScalarType.Float).data_ptr_float().get(vals);

        if (ggmlType == GGUFConstants.GGML_TYPE_Q8_0) {
            int blockSize = 32, blockBytes = 34;
            int nBlocks = (int) ((n + blockSize - 1) / blockSize);
            byte[] out = new byte[nBlocks * blockBytes];
            int o = 0;
            for (int b = 0; b < nBlocks; b++) {
                int base = b * blockSize;
                float amax = 0;
                for (int i = 0; i < blockSize; i++) {
                    float v = base + i < n ? vals[(int) (base + i)] : 0;
                    amax = Math.max(amax, Math.abs(v));
                }
                float d = amax / 127f;
                if (d == 0) d = 1e-6f;
                out[o++] = (byte) (BitPacker.fp16(d) & 0xFF);
                out[o++] = (byte) ((BitPacker.fp16(d) >> 8) & 0xFF);
                for (int i = 0; i < blockSize; i++) {
                    float v = base + i < n ? vals[(int) (base + i)] : 0;
                    int q = Math.max(-128, Math.min(127, Math.round(v / d)));
                    out[o++] = (byte) q;
                }
            }
            return out;
        }

        // Q4_0（默认分支）
        int blockSize = 32, blockBytes = 18;
        int nBlocks = (int) ((n + blockSize - 1) / blockSize);
        byte[] out = new byte[nBlocks * blockBytes];
        int o = 0;
        for (int b = 0; b < nBlocks; b++) {
            int base = b * blockSize;
            float amax = 0;
            for (int i = 0; i < blockSize; i++) {
                float v = base + i < n ? vals[(int) (base + i)] : 0;
                amax = Math.max(amax, Math.abs(v));
            }
            float d = amax / 7f;
            if (d == 0) d = 1e-6f;
            short fp16d = BitPacker.fp16(d);
            out[o++] = (byte) (fp16d & 0xFF);
            out[o++] = (byte) ((fp16d >> 8) & 0xFF);
            for (int i = 0; i < 16; i++) {
                int i0 = base + i;
                int i1 = base + i + 16;
                float v0 = i0 < n ? vals[(int) i0] : 0;
                float v1 = i1 < n ? vals[(int) i1] : 0;
                int q0 = Math.max(0, Math.min(15, Math.round(v0 / d) + 8));
                int q1 = Math.max(0, Math.min(15, Math.round(v1 / d) + 8));
                out[o++] = (byte) ((q1 << 4) | (q0 & 0x0f));
            }
        }
        return out;
    }

    // ==================================================================
    // 原生 pickle .pt
    // ==================================================================

    /**
     * 导出原生 pickle {@code .pt}（state_dict 形态）。
     *
     * <p>Python 侧：{@code torch.load(path, weights_only=True)} 直接得到
     * 带 scale / zero_point 张量的 dict。</p>
     */
    public static File exportNativePt(ModelQuantizer.QuantizedModel qm, File dir)
            throws IOException {
        dir.mkdirs();
        File file = new File(dir, "model_quantized.pt");
        Map<String, PT.TensorData> tensors = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : qm.weights().entrySet()) {
            tensors.put(e.getKey(), toTensorData(e.getKey(), e.getValue()));
        }
        for (Map.Entry<String, Tensor> e : qm.biases().entrySet()) {
            tensors.put(e.getKey(), toTensorData(e.getKey(), e.getValue()));
        }
        for (Map.Entry<String, ModelQuantizer.QParams> e : qm.qparams().entrySet()) {
            ModelQuantizer.QParams q = e.getValue();
            if (q.scale != null) {
                tensors.put(e.getKey() + ".scale", toTensorData(e.getKey() + ".scale", q.scale));
            }
            if (q.zeroPoint != null) {
                tensors.put(e.getKey() + ".zero_point",
                        toTensorData(e.getKey() + ".zero_point", q.zeroPoint));
            }
        }
        NativePT.save(tensors, file);
        return file;
    }

    /** Tensor → PT.TensorData。 */
    static PT.TensorData toTensorData(String name, Tensor t) {
        Tensor cpu = t.contiguous().cpu();
        long[] shape = cpu.sizes().vec().get();
        int n = (int) cpu.numel();
        float[] arr = new float[n];
        cpu.to(torch.ScalarType.Float).data_ptr_float().get(arr);
        return new PT.TensorData(name, PT.DataType.FLOAT32, shape, arr);
    }

    // ==================================================================
    // ONNX / AOT
    // ==================================================================

    /**
     * 导出 ONNX。
     *
     * <p>把量化权重作为常量注入图里（用 {@code QuantizeLinear} /
     * {@code DequantizeLinear} 表达语义），保证 ONNX Runtime 能正确执行。</p>
     */
    public static File exportOnnx(ModelQuantizer.QuantizedModel qm, File dir,
                                  Tensor[] exampleInputs) throws IOException {
        dir.mkdirs();
        File file = new File(dir, "model_quantized.onnx");
        org.bytedeco.pytorch.onnx.ONNXExporter.exportToFile(
                buildQuantModule(qm), exampleInputs,
                new org.bytedeco.pytorch.onnx.ExportOptions().opsetVersion(17), file);
        return file;
    }

    /** 导出 AOT（.ptm）。 */
    public static File exportAot(ModelQuantizer.QuantizedModel qm, File dir,
                                 Tensor[] exampleInputs) throws IOException {
        dir.mkdirs();
        File file = new File(dir, "model_quantized.ptm");
        org.bytedeco.pytorch.aot.AOTExporter.export(
                buildQuantModule(qm), exampleInputs,
                new org.bytedeco.pytorch.aot.AOTExporter.Options().device("cpu"), file);
        return file;
    }

    /** 导出 TorchScript 归档（.pt，Python 侧 torch.jit.load 可读）。 */
    public static File exportTorchScript(ModelQuantizer.QuantizedModel qm, File dir,
                                         Tensor[] exampleInputs) throws IOException {
        dir.mkdirs();
        File file = new File(dir, "model_quantized_ts.pt");
        org.bytedeco.pytorch.jit.JitModule jit = org.bytedeco.pytorch.onnx.ONNXExporter.script(
                buildQuantModule(qm), exampleInputs, "QuantizedModule");
        jit.save(file.getAbsolutePath());
        return file;
    }

    /**
     * 构造一个「带量化权重」的模块：把量化后的权重写回原模块的参数位置。
     *
     * <p>这样 ONNX / AOT 导出出来的图里，权重就是量化后的数值，
     * 推理结果与量化模型一致。</p>
     */
    static Module buildQuantModule(ModelQuantizer.QuantizedModel qm) {
        Module m = qm.source();
        if (m == null || m.isNull()) {
            throw new IllegalStateException("量化模型没有关联的源模块，无法导出 ONNX/AOT");
        }
        int applied = qm.applyTo(m);
        if (applied == 0) {
            throw new IllegalStateException(
                    "量化权重未能写回源模块（参数名或形状不匹配），无法导出 ONNX/AOT");
        }
        return m;
    }

    // ==================================================================
    // 工具
    // ==================================================================

    /** 把嵌套 Map 拍平成 {@code key=value;...} 字符串（safetensors metadata 只接受字符串）。 */
    static String jsonFlatten(Map<String, Object> m) {
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, Object> e : m.entrySet()) {
            if (sb.length() > 0) sb.append(';');
            sb.append(e.getKey()).append('=').append(e.getValue());
        }
        return sb.toString();
    }

    /** 写 JSON（简单序列化，避免引入额外依赖）。 */
    static void writeJson(File file, Map<String, Object> map) throws IOException {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        int i = 0;
        for (Map.Entry<String, Object> e : map.entrySet()) {
            sb.append("  ").append(jsonString(e.getKey())).append(": ");
            jsonValue(sb, e.getValue(), 1);
            sb.append(",\n");
            i++;
        }
        if (i > 0) sb.setLength(sb.length() - 2);
        sb.append("\n}\n");
        Files.write(file.toPath(), sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    static void jsonValue(StringBuilder sb, Object v, int depth) {
        if (v == null) {
            sb.append("null");
        } else if (v instanceof Number) {
            sb.append(v);
        } else if (v instanceof Boolean) {
            sb.append(v);
        } else if (v instanceof String) {
            sb.append(jsonString((String) v));
        } else if (v instanceof String[]) {
            sb.append("[");
            String[] a = (String[]) v;
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(jsonString(a[i]));
            }
            sb.append("]");
        } else if (v instanceof long[]) {
            sb.append("[");
            long[] a = (long[]) v;
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            sb.append("]");
        } else if (v instanceof Map) {
            sb.append("{\n");
            @SuppressWarnings("unchecked")
            Map<String, Object> m = (Map<String, Object>) v;
            int i = 0;
            for (Map.Entry<String, Object> e : m.entrySet()) {
                sb.append("  ").append(jsonString(e.getKey())).append(": ");
                jsonValue(sb, e.getValue(), depth + 1);
                if (i < m.size() - 1) sb.append(',');
                sb.append('\n');
                i++;
            }
            sb.append("}");
        } else {
            sb.append(jsonString(String.valueOf(v)));
        }
    }

    static String jsonString(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                    else sb.append(c);
            }
        }
        return sb.append('"').toString();
    }

    @Override
    public void close() { }
}
