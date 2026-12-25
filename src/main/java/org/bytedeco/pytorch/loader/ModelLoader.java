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
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 */
package org.bytedeco.pytorch.loader;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.StringTensorMap;
import org.bytedeco.pytorch.StringTensorUMap;
import org.bytedeco.pytorch.StringStringMap;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.export.SafeTensorsExporter;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.global.torch;

import java.io.File;
import java.io.IOException;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.*;

/**
 * 统一的模型加载入口（纯 Java + 纯 C++，不依赖 Python / libtorch_python）。
 *
 * <p>支持把模型文件加载成两种模型对象：
 * <ul>
 *   <li>{@link JitModule} —— TorchScript 模型（.pt / .ptm）</li>
 *   <li>{@link Module} —— eager 模块（safetensors / GGUF 权重容器）</li>
 * </ul>
 *
 * <p>对应 Python 侧的等价物：
 * <pre>
 *   torch.jit.load("model.pt")                       -> JitModule
 *   safetensors.torch.load_file("model.safetensors") -> Module（权重）
 *   gguf_reader.get_tensor(...)                      -> Module（权重）
 * </pre>
 *
 * <pre>
 * // TorchScript
 * JitModule jit = ModelLoader.loadJit(new File("model.pt"));
 *
 * // safetensors -> nn.Module
 * Module m = ModelLoader.loadModule(new File("out-dir"));
 *
 * // GGUF -> nn.Module
 * Module g = ModelLoader.loadGguf(new File("model.gguf"));
 * </pre>
 */
public final class ModelLoader {
    private ModelLoader() { }

    // ------------------------------------------------------------------
    // TorchScript -> JitModule
    // ------------------------------------------------------------------

    /**
     * 加载 TorchScript 模型（.pt / .ptm）。
     *
     * <p>等价于 Python 的 {@code torch.jit.load(path)}。
     *
     * @param file 模型文件
     * @return 加载后的 TorchScript 模块
     */
    public static JitModule loadJit(File file) {
        return load_torchscript_module(file.getAbsolutePath());
    }

    /**
     * 加载 TorchScript 模型并放到指定设备。
     *
     * <p>等价于 Python 的 {@code torch.jit.load(path, map_location="cpu")}。
     *
     * @param file         模型文件
     * @param mapLocation  设备名（"cpu" / "mps" / "cuda:0"）
     */
    public static JitModule loadJit(File file, String mapLocation) {
        return load_torchscript_module(file.getAbsolutePath(), mapLocation);
    }

    /** 加载 TorchScript 模型（路径形式）。 */
    public static JitModule loadJit(String path) {
        return loadJit(new File(path));
    }

    /** 加载 TorchScript 模型（路径 + 设备）。 */
    public static JitModule loadJit(String path, String mapLocation) {
        return loadJit(new File(path), mapLocation);
    }

    /**
     * 加载 TorchScript 模型并转成 eager {@link Module}。
     *
     * <p>把 TorchScript 模块的参数 / buffer 注册到新的 eager 模块上，
     * 便于再导出成 safetensors / GGUF。
     */
    public static Module loadJitAsModule(File file) {
        JitModule jit = loadJit(file);
        StringTensorMap weights = new StringTensorMap();
        StringTensorMap buffers = new StringTensorMap();
        try {
            org.bytedeco.pytorch.jit.named_parameter_list plist =
                    jit.named_parameters(/*recurse=*/true);
            org.bytedeco.pytorch.jit.named_parameter_iterator it = plist.begin();
            org.bytedeco.pytorch.jit.named_parameter_iterator end = plist.end();
            while (it.notEquals(end)) {
                org.bytedeco.pytorch.jit.NamedTensor nt = it.access();
                if (nt != null && !nt.isNull() && nt.name() != null) {
                    weights.put(nt.name(), nt.value());
                }
                it.increment();
            }
        } catch (Throwable ignored) {
        }
        try {
            org.bytedeco.pytorch.jit.named_buffer_list blist =
                    jit.named_buffers(/*recurse=*/true);
            org.bytedeco.pytorch.jit.named_buffer_iterator bit = blist.begin();
            org.bytedeco.pytorch.jit.named_buffer_iterator bend = blist.end();
            while (bit.notEquals(bend)) {
                org.bytedeco.pytorch.jit.NamedTensor nt = bit.access();
                if (nt != null && !nt.isNull() && nt.name() != null) {
                    buffers.put(nt.name(), nt.value());
                }
                bit.increment();
            }
        } catch (Throwable ignored) {
        }
        return load_weights_into_module(weights, buffers);
    }

    // ------------------------------------------------------------------
    // safetensors -> Module
    // ------------------------------------------------------------------

    /**
     * 从 safetensors 权重文件加载成 eager {@link Module}。
     *
     * <p>等价于 Python 的
     * {@code safetensors.torch.load_file("model.safetensors")}，
     * 再把权重注册进模块。
     *
     * <p>权重以「扁平名」（如 {@code 0.weight}）注册为模块参数。
     * 若还需要完整的模型结构（能 forward 出正确结果），
     * 请用 {@link #loadModule(File, Module)} 注入到已有结构的模块里。
     *
     * @param file {@code .safetensors} 文件
     */
    public static Module loadModule(File file) throws IOException {
        Map<String, Tensor> weights = SafeTensors.loadAsTensors(file, /*zeroCopy=*/false);
        return load_weights_into_module(toMap(weights), new StringTensorMap());
    }

    /**
     * 从 safetensors + config.json 目录加载，回载到指定结构的模块。
     *
     * <p>等价于 Python 的
     * {@code model = build_model_from_config(config.json); model.load_state_dict(safetensors)}。
     *
     * @param dir    包含 {@code config.json} 与 {@code model.safetensors} 的目录
     * @param module 目标模块（结构已定义好）
     * @return 实际写入的参数个数
     */
    public static int loadModule(File dir, Module module) throws IOException {
        return SafeTensorsExporter.load(module, dir, /*strict=*/false);
    }

    /**
     * 读取目录里的 {@code config.json}。
     *
     * @return 键值对（值为 String / Number / Boolean / List）
     */
    public static Map<String, Object> readConfig(File dir) throws IOException {
        return SafeTensorsExporter.readConfig(dir);
    }

    // ------------------------------------------------------------------
    // GGUF -> Module
    // ------------------------------------------------------------------

    /**
     * 从 GGUF 文件加载成 eager {@link Module}。
     *
     * <p>等价于 Python 的 gguf 读取器逐个取张量。
     *
     * @param file {@code .gguf} 文件
     */
    public static Module loadGguf(File file) throws IOException {
        try (GGUFReader reader = new GGUFReader(file)) {
            StringTensorMap weights = new StringTensorMap();
            StringTensorMap buffers = new StringTensorMap();
            for (Map.Entry<String, GGUFReader.TensorInfo> e : reader.tensorInfos().entrySet()) {
                Tensor t = reader.loadTensor(e.getKey());
                if (t == null || t.isNull()) continue;
                weights.put(new org.bytedeco.javacpp.BytePointer(e.getKey()), t);
            }
            return load_weights_into_module(weights, buffers);
        }
    }

    /** 从 GGUF 文件加载成 eager 模块（路径形式）。 */
    public static Module loadGguf(String path) throws IOException {
        return loadGguf(new File(path));
    }

    /**
     * 从 GGUF 文件加载成带 forward 的 TorchScript 模块（{@link JitModule}）。
     *
     * <p>GGUF 只是权重容器，不含计算图。这里按 llama / qwen / deepseek
     * 架构把权重重组成一个<b>真正的 TorchScript forward 图</b>，
     * 因此加载后可以直接 {@code forward(tokenIds)} 推理，
     * 也可以再导出成 ONNX / AOT / safetensors。
     *
     * <p>输入约定：token ids，形状 {@code [batch, seq]}，dtype int64；
     * 输出：logits，形状 {@code [batch, seq, n_vocab]}。
     *
     * @param file {@code .gguf} 文件
     */
    public static JitModule loadGgufAsJit(File file) throws IOException {
        try (GGUFReader reader = new GGUFReader(file)) {
            StringTensorMap weights = new StringTensorMap();
            StringStringMap kv = new StringStringMap();
            for (Map.Entry<String, GGUFReader.TensorInfo> e : reader.tensorInfos().entrySet()) {
                Tensor t = reader.loadTensor(e.getKey());
                if (t == null || t.isNull()) continue;
                weights.put(new BytePointer(e.getKey()), t);
            }
            // 元数据统一转成字符串，方便 C++ 侧解析数值。
            for (Map.Entry<String, Object> e : reader.metadata().entrySet()) {
                if (e.getValue() == null) continue;
                kv.put(new BytePointer(e.getKey()), new BytePointer(metadataToString(e.getValue())));
            }
            return build_gguf_jit_module(weights, kv, "GGUFModule");
        }
    }

    /** 从 GGUF 文件加载成 TorchScript 模块（路径形式）。 */
    public static JitModule loadGgufAsJit(String path) throws IOException {
        return loadGgufAsJit(new File(path));
    }

    /**
     * 把 GGUF 元数据值转成可读字符串。
     *
     * <p>★ 必须处理类型化数组 ★
     * {@code GGUFReader} 现在返回 {@code String[] / int[] / long[] / float[] …}
     * 而不是 {@code Object[]}。直接调 {@code toString()} 会得到
     * {@code [Ljava.lang.String;@1b6d3586} 这种无意义的地址串，
     * 必须展开成实际内容。</p>
     */
    private static String metadataToString(Object v) {
        if (v instanceof String[] a) {
            return String.join(", ", a);
        }
        if (v instanceof int[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof long[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof float[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof double[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof byte[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof short[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof boolean[] a) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(a[i]);
            }
            return sb.toString();
        }
        if (v instanceof Object[] a) {
            return String.join(", ", java.util.Arrays.stream(a)
                    .map(x -> x == null ? "" : x.toString())
                    .toArray(String[]::new));
        }
        return v.toString();
    }

    // ------------------------------------------------------------------
    // ONNX -> JitModule / Module
    // ------------------------------------------------------------------

    /**
     * 从 ONNX 文件加载成 TorchScript 模块（带 forward 方法）。
     *
     * <p>等价于 Python 的 {@code torch.onnx.load("model.onnx")}。
     *
     * <p>实现是纯 C++（自带的 protobuf wire-format 解析器），
     * 不依赖 Python / libtorch_python。
     *
     * <p><b>注意</b>：这是「自研翻译器」这条通路，属于 ONNX 的<b>第二套</b>实现。
     * 默认的 ONNX 加载 / 推理请用
     * {@link org.bytedeco.pytorch.serving.onnxruntime.ONNXBackend}
     * （官方原生 ONNX Runtime，算子全覆盖）。</p>
     *
     * @param file ONNX 模型文件
     */
    public static JitModule loadOnnx(File file) {
        return load_onnx_module(file.getAbsolutePath());
    }

    /**
     * 从 ONNX 文件加载成官方 ONNX Runtime 会话（<b>默认通路</b>）。
     *
     * <p>官方 ONNX Runtime 提供了 ONNX 规范的全量算子实现，
     * 不存在「不支持的算子」问题，是生产推理与跨语言互验的首选。</p>
     *
     * @param file ONNX 模型文件
     * @return 官方 ONNX Runtime 会话
     * @throws org.bytedeco.pytorch.serving.onnxruntime.ONNXException 加载失败
     */
    public static org.bytedeco.pytorch.serving.onnxruntime.ONNXSession
            loadOnnxWithRuntime(File file)
            throws org.bytedeco.pytorch.serving.onnxruntime.ONNXException {
        return org.bytedeco.pytorch.serving.onnxruntime.ONNXSession.load(
                file.getAbsolutePath());
    }

    /**
     * 从 ONNX 文件加载成官方 ONNX Runtime 会话（路径形式）。
     *
     * @param path ONNX 模型文件路径
     */
    public static org.bytedeco.pytorch.serving.onnxruntime.ONNXSession
            loadOnnxWithRuntime(String path)
            throws org.bytedeco.pytorch.serving.onnxruntime.ONNXException {
        return org.bytedeco.pytorch.serving.onnxruntime.ONNXSession.load(path);
    }

    /** 从 ONNX 文件加载成 TorchScript 模块（路径形式）。 */
    public static JitModule loadOnnx(String path) {
        return loadOnnx(new File(path));
    }

    /**
     * 从 ONNX 文件加载成 eager {@link Module}（权重容器）。
     *
     * <p>ONNX 的 initializer 会被注册成该模块的参数，
     * 参数名为 ONNX 里的原始名字（如 {@code onnx_weight_0}）。
     *
     * @param file ONNX 模型文件
     */
    public static Module loadOnnxAsModule(File file) {
        return load_onnx_weights_as_module(file.getAbsolutePath());
    }

    /** 从 ONNX 文件加载成 eager 模块（路径形式）。 */
    public static Module loadOnnxAsModule(String path) {
        return loadOnnxAsModule(new File(path));
    }

    // ------------------------------------------------------------------
    // Python 原生 pickle .pt  ->  Module / JitModule
    // ------------------------------------------------------------------

    /**
     * 判断一个 {@code .pt} 文件是「TorchScript 归档」还是「Python 原生 pickle」。
     *
     * <p>TorchScript 的 {@code .pt} 里有 {@code constants.pkl}；
     * Python 原生 {@code torch.save(model)} 的 {@code .pt} 里是
     * {@code data.pkl}。</p>
     */
    public static boolean isNativePicklePt(File file) throws IOException {
        if (!file.exists()) return false;
        try (java.util.zip.ZipFile zf = new java.util.zip.ZipFile(file)) {
            java.util.Enumeration<? extends java.util.zip.ZipEntry> en = zf.entries();
            while (en.hasMoreElements()) {
                String n = en.nextElement().getName();
                if (n.endsWith("/data.pkl")) return true;
                if (n.endsWith("constants.pkl") || n.endsWith("code")) return false;
            }
            return false;
        } catch (java.util.zip.ZipException ex) {
            // 裸 pickle 文件
            return true;
        }
    }

    /**
     * 加载 Python 原生 pickle 格式的 {@code .pt}（{@code torch.save(model)}），
     * 得到 eager 模块（权重容器）。
     *
     * <p>模块层级与参数名会被完整保留（{@code lin.weight} 这种点号路径）。</p>
     *
     * <p>等价于 Python 的：</p>
     * <pre>
     *   m = torch.load("model.pt", weights_only=True)
     *   sd = m.state_dict()
     * </pre>
     */
    public static Module loadNativePt(File file) throws IOException {
        Map<String, org.bytedeco.pytorch.data.pt.PT.TensorData> tensors =
                org.bytedeco.pytorch.data.pt.NativePT.loadTensors(file);

        StringTensorMap weights = new StringTensorMap();
        StringTensorMap buffers = new StringTensorMap();
        for (Map.Entry<String, org.bytedeco.pytorch.data.pt.PT.TensorData> e : tensors.entrySet()) {
            Tensor t = toTensor(e.getValue());
            if (t == null || t.isNull()) continue;
            weights.put(new org.bytedeco.javacpp.BytePointer(e.getKey()), t);
        }
        return load_weights_into_module(weights, buffers);
    }

    /** 加载 Python 原生 pickle 格式的 {@code .pt}（路径形式）。 */
    public static Module loadNativePt(String path) throws IOException {
        return loadNativePt(new File(path));
    }

    /**
     * 把 Python 原生 pickle 格式 {@code .pt}（{@code torch.save(state_dict)}）
     * 里的权重<b>原地回填</b>到已有结构的模块里。
     *
     * <p>等价于 Python 的：</p>
     * <pre>
     *   m = build_model()
     *   sd = torch.load("model.pt", weights_only=True)
     *   m.load_state_dict(sd)
     * </pre>
     *
     * <p>与 {@link #loadNativePt(File)} 的区别：后者会<b>新建</b>一个只含
     * 参数的容器模块（没有 forward 语义）；本方法保留原模块的结构，
     * 因此回填后可以直接 {@code forward} 推理。</p>
     *
     * @param file   pickle 文件
     * @param module 目标模块（结构已定义好）
     * @return 实际写入的张量个数
     */
    public static int loadNativePtInto(File file, Module module) throws IOException {
        if (module == null) throw new IOException("目标模块为空");
        Map<String, org.bytedeco.pytorch.data.pt.PT.TensorData> tensors =
                org.bytedeco.pytorch.data.pt.NativePT.loadTensors(file);
        Map<String, Tensor> weights = new java.util.LinkedHashMap<>();
        for (Map.Entry<String, org.bytedeco.pytorch.data.pt.PT.TensorData> e : tensors.entrySet()) {
            Tensor t = toTensor(e.getValue());
            if (t == null || t.isNull()) continue;
            weights.put(e.getKey(), t);
        }
        return org.bytedeco.pytorch.data.safetensors.SafeTensors
                .loadIntoModule(module, weights, /*strict=*/false);
    }

    /**
     * <b>流式</b>回填：逐张量解析 → 回填 → 释放，堆峰值只与单个最大张量相关。
     *
     * <p><b>为什么需要</b>：非流式的 {@link #loadNativePtInto(File, Module)}
     * 会先把所有张量展开成 Java 数组全部留在堆里，
     * 再一次性转成 native Tensor，堆占用轻易上 GB 级。
     * 在统一内存的机器上（Apple Silicon），这会与 MPS 模型、
     * native Tensor 一起把物理内存撑爆。</p>
     *
     * <p>本方法把峰值降到「单个最大张量」级别：
     * 一个 0.5B 模型的 BF16 权重有 1.3 亿元素 ≈ 260MB，
     * 而全部展开则是 1GB+。</p>
     *
     * @param file   pickle 文件
     * @param module 目标模块（结构已定义好）
     * @return 实际写入的张量个数
     */
    public static int loadNativePtIntoStreaming(File file, Module module) throws IOException {
        if (module == null) throw new IOException("目标模块为空");
        final int[] count = {0};
        // 逐张量回填：每一批（默认 8 个）就 apply 一次，
        // 这样「解析出来的 Java 数组」不会堆积。
        // ★ 批大小不能太大：一个 0.5B 模型的 embed_tokens 有 1.36 亿元素
        //   ≈ 260MB 的 short[]，批量太大时多个大张量会同时在堆里。
        final java.util.Map<String, Tensor> batch = new java.util.LinkedHashMap<>();
        final int BATCH = 8;

        org.bytedeco.pytorch.data.pt.NativePT.streamTensors(file,
                new org.bytedeco.pytorch.data.pt.NativePT.TensorVisitor() {
                    @Override public boolean visit(String name,
                            org.bytedeco.pytorch.data.pt.PT.TensorData td) {
                        Tensor t = toTensor(td);
                        if (t != null && !t.isNull()) {
                            batch.put(name, t);
                            count[0]++;
                        }
                        if (batch.size() >= BATCH) {
                            flushBatch(module, batch);
                            batch.clear();
                            // ★ 主动回收：把刚展开的 Java 数组（short[] 等）
                            //   从堆里清掉，避免与大张量叠加 ★
                            System.gc();
                        }
                        return true;
                    }
                });
        if (!batch.isEmpty()) {
            flushBatch(module, batch);
            batch.clear();
        }
        return count[0];
    }

    /** 把一批张量写进模块，并清空批次。 */
    private static void flushBatch(Module module, java.util.Map<String, Tensor> batch) {
        if (batch.isEmpty()) return;
        org.bytedeco.pytorch.data.safetensors.SafeTensors
                .loadIntoModule(module, batch, /*strict=*/false);
    }

    /**
     * 读取原生 pickle {@code .pt}，<b>只统计张量个数，不构造张量</b>。
     *
     * <p><b>为什么需要这个</b>：裸读 {@link #loadNativePt(File)} 会把所有张量
     * 展开成 Java 数组（一个 0.5B 模型的 BF16 权重就是 1.3 亿元素），
     * 再转成 native Tensor，堆占用轻易上 GB 级。
     * 如果只是「验证文件能不能解析、张量数对不对」，
     * 用本方法可以在<b>不构造任何张量</b>的前提下完成验证，
     * 避免与随后的 {@link #loadNativePtInto(File, Module)} 叠加导致 OOM。</p>
     *
     * @param file pickle 文件
     * @return 张量个数
     */
    public static int countNativePtTensors(File file) throws IOException {
        org.bytedeco.pytorch.data.pt.NativePT.NativeModel model =
                org.bytedeco.pytorch.data.pt.NativePT.loadMetadata(file);
        if (model == null || model.root == null) return 0;
        return model.tensors().size();
    }

    /** {@link #loadNativePtInto(File, Module)} 的路径形式。 */
    public static int loadNativePtInto(String path, Module module) throws IOException {
        return loadNativePtInto(new File(path), module);
    }

    /**
     * 把 {@link org.bytedeco.pytorch.data.pt.PT.TensorData} 转成 native 的
     * {@link Tensor}。
     */
    public static Tensor toTensor(org.bytedeco.pytorch.data.pt.PT.TensorData td) {
        if (td == null) return null;
        long n = td.elementCount();
        Object arr = td.array;
        Tensor t;
        switch (td.dtype) {
            case FLOAT64: {
                double[] a = toDoubleArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a);
                break;
            }
            case FLOAT16: {
                // float16 的位模式保存在 2 字节里，但 libtorch 的
                // data_ptr<short>() 会做类型检查（"expected scalar type Short
                // but found BFloat16"），所以先 view() 成 int16 再读原始位。
                short[] bits = toShortArray(arr, n);
                if (bits == null) return null;
                // ★ 工业级：直接用 short[] 造 Short 张量再 view 成 Half，
                //   避免「short[] → float[]（1.3 亿元素 = 544MB 临时数组）→ Half」
                //   的巨大中间开销。旧实现在读 1.3 亿参数的 BF16 权重时直接 OOM。
                t = torch.tensor(bits).view(torch.kHalf());
                break;
            }
            case BFLOAT16: {
                // bfloat16 的位模式保存在 short[] 里：高位截断的 fp32。
                // ★ 工业级：short[] → Short 张量 → view(BFloat16)，
                //   零 float[] 中转（避免 544MB 临时数组）。
                short[] bits = toShortArray(arr, n);
                if (bits == null) return null;
                t = torch.tensor(bits).view(torch.kBFloat16());
                break;
            }
            case INT64: {
                long[] a = toLongArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a);
                break;
            }
            case INT32: {
                int[] a = toIntArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a);
                break;
            }
            case INT16: {
                short[] a = toShortArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a).to(torch.kShort());
                break;
            }
            case INT8: {
                byte[] a = toByteArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a).to(torch.kChar());
                break;
            }
            case UINT8: {
                byte[] a = toByteArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a).to(torch.kByte());
                break;
            }
            case BOOL: {
                byte[] a = toByteArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a).to(torch.kBool());
                break;
            }
            default: {
                float[] a = toFloatArray(arr, n);
                if (a == null) return null;
                t = torch.tensor(a);
                break;
            }
        }
        if (td.shape != null && td.shape.length > 0) {
            t = t.reshape(td.shape);
        }
        return t;
    }

    /**
     * 读取 2 字节 dtype（float16 / bfloat16 / int16）的原始位模式。
     *
     * <p>libtorch 的 {@code data_ptr<short>()} 带严格类型检查，
     * 对 bfloat16 张量会抛
     * {@code "expected scalar type Short but found BFloat16"}。
     * 解决办法是先用 {@code view(kShort)} 把张量「按字节」重新解释成 int16，
     * 再读它的 int16 缓冲区。</p>
     */
    private static short[] readRawShorts(Tensor t, long n) {
        try {
            // 必须先搬回 CPU：MPS / CUDA 的显存不能被 JavaCPP 的
            // ShortPointer 直接解引用（会 SIGBUS）。
            Tensor c = t.cpu().contiguous();
            Tensor v = c.view(torch.kShort());
            short[] out = new short[(int) n];
            org.bytedeco.javacpp.ShortPointer p = v.data_ptr_short();
            for (int i = 0; i < out.length; i++) out[i] = p.get(i);
            return out;
        } catch (Throwable e) {
            // 兜底：某些后端不支持 view(kShort)，退回逐字节拷贝。
            byte[] raw = new byte[(int) (n * 2)];
            org.bytedeco.javacpp.BytePointer bp = t.cpu().contiguous().data_ptr_byte();
            for (int i = 0; i < raw.length; i++) raw[i] = bp.get(i);
            short[] out = new short[(int) n];
            for (int i = 0; i < out.length; i++) {
                out[i] = (short) ((raw[2 * i] & 0xff) | (raw[2 * i + 1] << 8));
            }
            return out;
        }
    }

    /** IEEE 754 binary16 -> binary32。 */
    private static float halfToFloat(short hbits) {
        int h = hbits & 0xffff;
        int mant = h & 0x03ff;
        int exp = (h >> 10) & 0x1f;
        int sign = (h & 0x8000) << 16;
        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(sign);
            // subnormal
            exp = -14;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ff;
            return Float.intBitsToFloat(sign | ((exp + 127) << 23) | (mant << 13));
        }
        if (exp == 0x1f) {
            return Float.intBitsToFloat(sign | 0x7f800000 | (mant << 13));
        }
        return Float.intBitsToFloat(sign | ((exp - 15 + 127) << 23) | (mant << 13));
    }

    private static float[] toFloatArray(Object arr, long n) {
        if (arr instanceof float[]) return (float[]) arr;
        if (arr instanceof double[]) {
            double[] s = (double[]) arr;
            float[] d = new float[s.length];
            for (int i = 0; i < s.length; i++) d[i] = (float) s[i];
            return d;
        }
        if (arr instanceof long[]) {
            long[] s = (long[]) arr;
            float[] d = new float[s.length];
            for (int i = 0; i < s.length; i++) d[i] = s[i];
            return d;
        }
        return null;
    }

    private static double[] toDoubleArray(Object arr, long n) {
        if (arr instanceof double[]) return (double[]) arr;
        if (arr instanceof float[]) {
            float[] s = (float[]) arr;
            double[] d = new double[s.length];
            for (int i = 0; i < s.length; i++) d[i] = s[i];
            return d;
        }
        return null;
    }

    private static long[] toLongArray(Object arr, long n) {
        if (arr instanceof long[]) return (long[]) arr;
        if (arr instanceof int[]) {
            int[] s = (int[]) arr;
            long[] d = new long[s.length];
            for (int i = 0; i < s.length; i++) d[i] = s[i];
            return d;
        }
        if (arr instanceof float[]) {
            float[] s = (float[]) arr;
            long[] d = new long[s.length];
            for (int i = 0; i < s.length; i++) d[i] = (long) s[i];
            return d;
        }
        return null;
    }

    private static int[] toIntArray(Object arr, long n) {
        if (arr instanceof int[]) return (int[]) arr;
        if (arr instanceof long[]) {
            long[] s = (long[]) arr;
            int[] d = new int[s.length];
            for (int i = 0; i < s.length; i++) d[i] = (int) s[i];
            return d;
        }
        return null;
    }

    private static short[] toShortArray(Object arr, long n) {
        if (arr instanceof short[]) return (short[]) arr;
        if (arr instanceof int[]) {
            int[] s = (int[]) arr;
            short[] d = new short[s.length];
            for (int i = 0; i < s.length; i++) d[i] = (short) s[i];
            return d;
        }
        return null;
    }

    private static byte[] toByteArray(Object arr, long n) {
        if (arr instanceof byte[]) return (byte[]) arr;
        if (arr instanceof int[]) {
            int[] s = (int[]) arr;
            byte[] d = new byte[s.length];
            for (int i = 0; i < s.length; i++) d[i] = (byte) s[i];
            return d;
        }
        return null;
    }

    // ------------------------------------------------------------------
    // 导出 -> Python 原生 pickle .pt
    // ------------------------------------------------------------------

    /**
     * 把 eager 模块导出成 Python 原生 pickle 格式的 {@code .pt}（state_dict 形态）。
     *
     * <p>等价于 Python 的 {@code torch.save(model.state_dict(), path)}，
     * 产物可以被 {@code torch.load(path, weights_only=True)} 直接读回。</p>
     *
     * @param module eager 模块
     * @param file   输出文件
     * @throws IOException 写文件失败
     */
    public static void saveNativePt(Module module, File file) throws IOException {
        saveNativePt(module.state_dict(), file);
    }

    /**
     * 把权重表导出成 Python 原生 pickle 格式的 {@code .pt}（state_dict 形态）。
     *
     * @param weights 权重表（名字 -> 张量）
     * @param file    输出文件
     * @throws IOException 写文件失败
     */
    public static void saveNativePt(StringTensorUMap weights, File file) throws IOException {
        java.util.Map<String, org.bytedeco.pytorch.data.pt.PT.TensorData> map =
                new java.util.LinkedHashMap<>();
        for (StringTensorUMap.Iterator it = weights.begin();
             !it.equals(weights.end()); it.increment()) {
            String key = it.first().getString();
            Tensor t = it.second();
            if (t == null || t.isNull()) continue;
            org.bytedeco.pytorch.data.pt.PT.TensorData td = toTensorData(key, t);
            if (td != null) map.put(key, td);
        }
        org.bytedeco.pytorch.data.pt.NativePT.save(map, file);
    }

    /**
     * <b>流式</b>导出 state_dict —— 大模型（3B/7B）专用。
     *
     * <p>{@link #saveNativePt(Module, File)} 会把每个张量先物化成 Java 数组
     * （几十 GB），3B 模型的 state_dict 会直接
     * {@code OutOfMemoryError: Java heap space}。
     * 这里改成「按块从 native 内存直接写进 zip」，堆占用只有一个小缓冲。</p>
     *
     * <p>产物与 {@code torch.save(state_dict, path)} 完全等价，
     * Python 的 {@code torch.load(path, weights_only=True)} 能直接读回。</p>
     *
     * @param module eager 模块
     * @param file   输出文件
     * @throws IOException 写文件失败
     */
    public static void saveNativePtStreaming(Module module, File file) throws IOException {
        java.util.List<String> names = new java.util.ArrayList<>();
        java.util.List<org.bytedeco.pytorch.data.pt.NativePT.TensorSource> sources =
                new java.util.ArrayList<>();
        StringTensorUMap sd = module.state_dict();
        for (StringTensorUMap.Iterator it = sd.begin(); !it.equals(sd.end()); it.increment()) {
            String key = it.first().getString();
            Tensor t = it.second();
            if (t == null || t.isNull()) continue;
            final Tensor ft = t;
            names.add(key);
            sources.add(new org.bytedeco.pytorch.data.pt.NativePT.TensorSource() {
                @Override public String dtypeName() {
                    return ptDtypeName(ft);
                }
                @Override public long numel() { return ft.numel(); }
                @Override public int elementSize() { return (int) ft.element_size(); }
                @Override public long[] shape() {
                    long[] s = new long[(int) ft.dim()];
                    for (int i = 0; i < s.length; i++) s[i] = ft.size(i);
                    return s;
                }
                @Override public void writeTo(java.io.OutputStream out, long total)
                        throws IOException {
                    writeTensorRaw(ft, out, total);
                }
            });
        }
        org.bytedeco.pytorch.data.pt.NativePT.saveStreaming(names, sources, file);
    }

    /** PT.DataType 的名字（{@code "bfloat16"} 等）。 */
    private static String ptDtypeName(Tensor t) {
        org.bytedeco.pytorch.global.torch.ScalarType st =
                t.scalar_type() == null ? null : t.scalar_type().intern();
        if (st == null) return "float32";
        switch (st) {
            case BFloat16: return "bfloat16";
            case Half:     return "float16";
            case Double:   return "float64";
            case Long:     return "int64";
            case Int:      return "int32";
            case Short:    return "int16";
            case Char:     return "int8";
            case Byte:     return "uint8";
            case Bool:     return "bool";
            default:       return "float32";
        }
    }

    /**
     * 把张量的原始字节按块写进输出流（不物化成 Java 数组）。
     *
     * <p>先搬到 CPU（JavaCPP 指针不能直接解引用 MPS/CUDA 显存），
     * 再按 1 MiB 一块读出来写盘。</p>
     */
    private static void writeTensorRaw(Tensor t, java.io.OutputStream out, long total)
            throws IOException {
        final int CHUNK = 1 << 20;
        Tensor cpu = t.cpu().contiguous();
        int es = (int) cpu.element_size();
        long n = cpu.numel();
        org.bytedeco.pytorch.global.torch.ScalarType st =
                cpu.scalar_type() == null ? null : cpu.scalar_type().intern();
        boolean is2 = st == org.bytedeco.pytorch.global.torch.ScalarType.BFloat16
                || st == org.bytedeco.pytorch.global.torch.ScalarType.Half
                || st == org.bytedeco.pytorch.global.torch.ScalarType.Short;
        boolean is4 = st == org.bytedeco.pytorch.global.torch.ScalarType.Float
                || st == org.bytedeco.pytorch.global.torch.ScalarType.Int;
        boolean is8 = st == org.bytedeco.pytorch.global.torch.ScalarType.Double
                || st == org.bytedeco.pytorch.global.torch.ScalarType.Long;
        byte[] buf = new byte[CHUNK];
        long done = 0;
        long i = 0;
        while (i < n) {
            int k = (int) Math.min(CHUNK / es, n - i);
            if (is2) {
                org.bytedeco.javacpp.ShortPointer p =
                        cpu.view(torch.kShort()).data_ptr_short();
                for (int j = 0; j < k; j++) {
                    short v = p.get(i + j);
                    buf[2 * j] = (byte) (v & 0xff);
                    buf[2 * j + 1] = (byte) ((v >> 8) & 0xff);
                }
            } else if (is4) {
                org.bytedeco.javacpp.FloatPointer fp = cpu.data_ptr_float();
                for (int j = 0; j < k; j++) {
                    int bits = Float.floatToIntBits(fp.get(i + j));
                    buf[4 * j] = (byte) (bits & 0xff);
                    buf[4 * j + 1] = (byte) ((bits >> 8) & 0xff);
                    buf[4 * j + 2] = (byte) ((bits >> 16) & 0xff);
                    buf[4 * j + 3] = (byte) ((bits >> 24) & 0xff);
                }
            } else if (is8) {
                org.bytedeco.javacpp.DoublePointer dp = cpu.data_ptr_double();
                for (int j = 0; j < k; j++) {
                    long bits = Double.doubleToLongBits(dp.get(i + j));
                    for (int b = 0; b < 8; b++) {
                        buf[8 * j + b] = (byte) ((bits >>> (8 * b)) & 0xff);
                    }
                }
            } else {
                org.bytedeco.javacpp.BytePointer bp = cpu.data_ptr_byte();
                for (int j = 0; j < k * es; j++) buf[j] = bp.get(i * es + j);
            }
            out.write(buf, 0, k * es);
            done += k * es;
            i += k;
        }
    }

    /**
     * 把 TorchScript 模块导出成 Python 原生 pickle 格式的 {@code .pt}（state_dict 形态）。
     *
     * <p>等价于 Python 的 {@code torch.save(jit_model.state_dict(), path)}。</p>
     *
     * @param module TorchScript 模块
     * @param file   输出文件
     * @throws IOException 写文件失败
     */
    public static void saveNativePt(JitModule module, File file) throws IOException {
        org.bytedeco.pytorch.jit.named_parameter_list sd = module.named_parameters();
        java.util.Map<String, org.bytedeco.pytorch.data.pt.PT.TensorData> map =
                new java.util.LinkedHashMap<>();
        org.bytedeco.pytorch.jit.named_parameter_iterator it = sd.begin();
        org.bytedeco.pytorch.jit.named_parameter_iterator end = sd.end();
        while (!it.equals(end)) {
            org.bytedeco.pytorch.jit.NamedTensor nt = it.multiply();
            String key = nt.name().getString();
            Tensor t = nt.value();
            if (t != null && !t.isNull()) {
                org.bytedeco.pytorch.data.pt.PT.TensorData td = toTensorData(key, t);
                if (td != null) map.put(key, td);
            }
            it = it.increment();
        }
        org.bytedeco.pytorch.data.pt.NativePT.save(map, file);
    }

    /**
     * 把 native 张量转成 {@link org.bytedeco.pytorch.data.pt.PT.TensorData}。
     */
    public static org.bytedeco.pytorch.data.pt.PT.TensorData toTensorData(
            String name, Tensor t) {
        if (t == null || t.isNull()) return null;
        long[] shape = new long[(int) t.dim()];
        for (int i = 0; i < shape.length; i++) shape[i] = t.size(i);

        // 按「真实的 dtype」而不是「元素个数」来决定存储类型。
        // 之前只用 element_size() 判断，bfloat16（2 字节）会被误判成
        // float16 -> data_ptr_short() 在 bfloat16 张量上直接抛
        //   "expected scalar type Short but found BFloat16"。
        //
        // 注意：scalar_type() 返回的是 torch.ScalarType 的「非规范代理」，
        // 必须先 .intern() 再比较，否则 switch 会落到默认分支。
        org.bytedeco.pytorch.global.torch.ScalarType st =
                t.scalar_type() == null ? null : t.scalar_type().intern();
        org.bytedeco.pytorch.data.pt.PT.DataType dt;
        if (st == null) {
            dt = org.bytedeco.pytorch.data.pt.PT.DataType.FLOAT32;
        } else {
            switch (st) {
                case BFloat16: dt = org.bytedeco.pytorch.data.pt.PT.DataType.BFLOAT16; break;
                case Half:     dt = org.bytedeco.pytorch.data.pt.PT.DataType.FLOAT16; break;
                case Double:   dt = org.bytedeco.pytorch.data.pt.PT.DataType.FLOAT64; break;
                case Long:     dt = org.bytedeco.pytorch.data.pt.PT.DataType.INT64; break;
                case Int:      dt = org.bytedeco.pytorch.data.pt.PT.DataType.INT32; break;
                case Short:    dt = org.bytedeco.pytorch.data.pt.PT.DataType.INT16; break;
                case Char:     dt = org.bytedeco.pytorch.data.pt.PT.DataType.INT8; break;
                case Byte:     dt = org.bytedeco.pytorch.data.pt.PT.DataType.UINT8; break;
                case Bool:     dt = org.bytedeco.pytorch.data.pt.PT.DataType.BOOL; break;
                default:       dt = org.bytedeco.pytorch.data.pt.PT.DataType.FLOAT32; break;
            }
        }

        long n = t.numel();
        Object arr;
        // 统一搬到 CPU 再读：MPS / CUDA 的显存不能被 JavaCPP 指针直接
        // 解引用（ShortPointer.get() 会在 MPS 显存上 SIGBUS）。
        Tensor cpu = t.cpu().contiguous();
        switch (dt) {
            case FLOAT64: {
                double[] a = new double[(int) n];
                org.bytedeco.javacpp.DoublePointer p = cpu.data_ptr_double();
                for (int i = 0; i < a.length; i++) a[i] = p.get(i);
                arr = a;
                break;
            }
            case FLOAT16: {
                // float16：读原始位模式（libtorch 的 data_ptr<short> 有类型检查）。
                short[] a = readRawShorts(cpu, n);
                arr = a;
                break;
            }
            case BFLOAT16: {
                // bfloat16 在 libtorch 里是 2 字节的位模式，和 int16 布局一致。
                // JavaCPP 没有 bfloat16 的专用指针，用 view(kShort) 读原始位。
                short[] a = readRawShorts(cpu, n);
                arr = a;
                break;
            }
            case INT64: {
                long[] a = new long[(int) n];
                org.bytedeco.javacpp.LongPointer p = cpu.data_ptr_long();
                for (int i = 0; i < a.length; i++) a[i] = p.get(i);
                arr = a;
                break;
            }
            case INT32: {
                int[] a = new int[(int) n];
                org.bytedeco.javacpp.IntPointer p = cpu.data_ptr_int();
                for (int i = 0; i < a.length; i++) a[i] = p.get(i);
                arr = a;
                break;
            }
            case INT16: {
                short[] a = new short[(int) n];
                org.bytedeco.javacpp.ShortPointer p = cpu.data_ptr_short();
                for (int i = 0; i < a.length; i++) a[i] = p.get(i);
                arr = a;
                break;
            }
            case INT8: case UINT8: case BOOL: {
                byte[] a = new byte[(int) n];
                org.bytedeco.javacpp.BytePointer p = cpu.data_ptr_byte();
                for (int i = 0; i < a.length; i++) a[i] = p.get(i);
                arr = a;
                break;
            }
            case FLOAT32:
            default: {
                float[] a = new float[(int) n];
                org.bytedeco.javacpp.FloatPointer p = cpu.data_ptr_float();
                for (int i = 0; i < a.length; i++) a[i] = p.get(i);
                arr = a;
                break;
            }
        }
        return new org.bytedeco.pytorch.data.pt.PT.TensorData(name, dt, shape, arr);
    }

    // ------------------------------------------------------------------
    // 自动识别
    // ------------------------------------------------------------------

    /**
     * 按文件后缀自动判断格式并加载。
     *
     * <p>支持 {@code .pt} / {@code .ptm}（TorchScript 或 Python 原生 pickle）、
     * {@code .onnx}（ONNX）、{@code .safetensors}（权重）、
     * 以及包含 {@code config.json} 的目录（safetensors + config）。
     *
     * @return TorchScript 模块（{@link JitModule}）或 eager 模块（{@link Module}）
     */
    public static Object load(File file) throws IOException {
        String name = file.getName().toLowerCase();
        if (file.isDirectory()) {
            return loadModule(file);
        }
        if (name.endsWith(".pt") || name.endsWith(".ptm") || name.endsWith(".torchscript")) {
            // .pt 有两种：TorchScript 归档 和 Python 原生 pickle。
            if (isNativePicklePt(file)) {
                return loadNativePt(file);
            }
            return loadJit(file);
        }
        if (name.endsWith(".onnx")) {
            return loadOnnx(file);
        }
        if (name.endsWith(".safetensors")) {
            return loadModule(file);
        }
        if (name.endsWith(".gguf")) {
            return loadGguf(file);
        }
        throw new IOException("无法识别的模型文件格式: " + file
                + "（支持 .pt / .ptm / .onnx / .safetensors / .gguf 或含 config.json 的目录）");
    }

    /** 按路径自动判断格式并加载。 */
    public static Object load(String path) throws IOException {
        return load(new File(path));
    }

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

    /**
     * 把 {@code Map<String, Tensor>} 转成 native 可用的
     * {@code std::map<std::string, at::Tensor>}。
     */
    private static StringTensorMap toMap(Map<String, Tensor> src) {
        StringTensorMap dst = new StringTensorMap();
        for (Map.Entry<String, Tensor> e : src.entrySet()) {
            if (e.getKey() == null || e.getValue() == null || e.getValue().isNull()) continue;
            dst.put(new org.bytedeco.javacpp.BytePointer(e.getKey()), e.getValue());
        }
        return dst;
    }
}
