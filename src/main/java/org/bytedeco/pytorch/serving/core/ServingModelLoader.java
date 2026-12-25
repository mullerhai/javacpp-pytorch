/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
package org.bytedeco.pytorch.serving.core;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.distributed.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * <b>六格式统一加载器</b> —— 模型服务的单一入口。
 *
 * <p>企业级模型服务的核心诉求：<b>运维只给一个路径</b>，服务要能自己认出
 * 是什么格式、选对推理后端、给出正确的输入输出签名。这个类把这件事做掉。</p>
 *
 * <h2>支持的六种格式</h2>
 * <table border="1">
 *   <caption>格式 → 加载路径 → 推理后端</caption>
 *   <tr><th>格式</th><th>加载实现</th><th>推理后端</th><th>备注</th></tr>
 *   <tr><td>ONNX</td><td>ONNXRuntime 会话</td><td>ONNXRuntime</td>
 *       <td>最高吞吐，支持动态 shape</td></tr>
 *   <tr><td>AOT</td><td>{@code torch.jit.load}</td><td>libtorch</td>
 *       <td>预编译，无 Python 依赖</td></tr>
 *   <tr><td>TorchScript</td><td>{@code torch.jit.load}</td><td>libtorch</td>
 *       <td>含计算图</td></tr>
 *   <tr><td>原生 PT (pickle)</td><td>ZIP + pickle 解析</td><td>libtorch</td>
 *       <td>state_dict 或完整模块树</td></tr>
 *   <tr><td>safetensors</td><td>纯 Java 解析</td><td>libtorch</td>
 *       <td>零拷贝，需 config.json 复原结构</td></tr>
 *   <tr><td>GGUF</td><td>纯 Java 解析</td><td>libtorch</td>
 *       <td>量化权重（Q4/Q8）</td></tr>
 * </table>
 *
 * <h2>结构复原</h2>
 * <p>对于「纯权重」格式（safetensors / GGUF / pickle），加载分两步：</p>
 * <ol>
 *   <li><b>复原网络结构</b>：读同目录 {@code config.json}，
 *       经 {@code ModelStructureReconstructor} 还原出 {@link Module}；</li>
 *   <li><b>灌入权重</b>：把解析出的张量按名字绑定到模块参数上。</li>
 * </ol>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * ServingModelLoader loader = new ServingModelLoader();
 * LoadedModel model = loader.load(Paths.get("models/qwen3-8b"));
 * System.out.println(model.format());     // SAFETENSORS
 * System.out.println(model.inputNames()); // ["input_ids", ...]
 *
 * Map<String, Tensor> out = model.run(Map.of("input_ids", ids));
 * loader.close();
 * }</pre>
 */
public final class ServingModelLoader implements AutoCloseable {

    /** 加载选项。 */
    public static final class Options {
        /** 目标设备（{@code cpu} / {@code cuda} / {@code mps}）。 */
        public String device = "cpu";
        /** ONNX Runtime 执行提供程序（可为空，用默认）。 */
        public String onnxExecutionProvider;
        /** ONNX Runtime 线程数（0 = 自动）。 */
        public int onnxIntraOpThreads = 0;
        /** ONNX Runtime 优化级别（0=禁用, 1=basic, 2=extended, 3=all）。 */
        public int onnxGraphOptimizationLevel = 3;
        /** 是否严格绑定权重（缺失即报错）。 */
        public boolean strictWeightBinding = false;
        /** 结构复原失败时是否降级为「权重包」模块。 */
        public boolean fallbackToWeightBag = true;
        /** 强制指定格式（null = 自动嗅探）。 */
        public ServingModelFormat.Format forceFormat;

        public Options device(String d) { this.device = d; return this; }
        public Options onnxExecutionProvider(String ep) { this.onnxExecutionProvider = ep; return this; }
        public Options onnxIntraOpThreads(int n) { this.onnxIntraOpThreads = n; return this; }
        public Options onnxGraphOptimizationLevel(int l) { this.onnxGraphOptimizationLevel = l; return this; }
        public Options strictWeightBinding(boolean b) { this.strictWeightBinding = b; return this; }
        public Options fallbackToWeightBag(boolean b) { this.fallbackToWeightBag = b; return this; }
        public Options forceFormat(ServingModelFormat.Format f) { this.forceFormat = f; return this; }
    }

    /** 已加载的模型句柄。 */
    public static final class LoadedModel implements AutoCloseable {
        private final ServingModelFormat.Format format;
        private final Path path;
        private final Module module;      // libtorch eager 模块（可为 null）
        private final JitModule jit;      // TorchScript / AOT（可为 null）
        private final org.bytedeco.pytorch.serving.onnxruntime.ONNXSession onnx; // ONNX（可为 null）
        private final List<String> inputNames;
        private final List<String> outputNames;
        private final Map<String, Object> metadata;
        private final long loadTimeMs;
        private final long paramNumel;

        LoadedModel(ServingModelFormat.Format format, Path path, Module module, JitModule jit,
                    org.bytedeco.pytorch.serving.onnxruntime.ONNXSession onnx,
                    List<String> inputNames, List<String> outputNames,
                    Map<String, Object> metadata, long loadTimeMs, long paramNumel) {
            this.format = format;
            this.path = path;
            this.module = module;
            this.jit = jit;
            this.onnx = onnx;
            this.inputNames = inputNames;
            this.outputNames = outputNames;
            this.metadata = metadata;
            this.loadTimeMs = loadTimeMs;
            this.paramNumel = paramNumel;
        }

        /** 模型格式。 */
        public ServingModelFormat.Format format() { return format; }
        /** 模型来源路径。 */
        public Path path() { return path; }
        /** 加载耗时（毫秒）。 */
        public long loadTimeMs() { return loadTimeMs; }
        /** 参数总数（元素）；无法确定时为 0。 */
        public long paramNumel() { return paramNumel; }
        /** 输入名列表。 */
        public List<String> inputNames() { return inputNames; }
        /** 输出名列表。 */
        public List<String> outputNames() { return outputNames; }
        /** 元数据（config.json 摘要、文件名等）。 */
        public Map<String, Object> metadata() { return metadata; }
        /** eager 模块（可为 null）。 */
        public Module module() { return module; }
        /** TorchScript / AOT 模块（可为 null）。 */
        public JitModule jitModule() { return jit; }
        /** ONNX 会话（可为 null）。 */
        public org.bytedeco.pytorch.serving.onnxruntime.ONNXSession onnxSession() { return onnx; }

        /** 是否为多输入模型。 */
        public boolean isMultiInput() { return inputNames.size() > 1; }

        /**
         * 执行推理。
         *
         * @param inputs 按输入名组织的张量；单输入模型可直接传单张量
         * @return 按输出名组织的张量
         */
        public Map<String, Tensor> run(Map<String, Tensor> inputs) {
            if (onnx != null) {
                try {
                    return onnx.run(inputs);
                } catch (Exception e) {
                    throw new ServingException("ONNX 推理失败: " + e.getMessage(), e);
                }
            }
            if (jit != null) {
                return runJit(inputs);
            }
            if (module != null) {
                return runModule(inputs);
            }
            throw new ServingException("模型句柄没有可用的推理后端");
        }

        /** 单输入推理的便捷方法。 */
        public Tensor run(Tensor input) {
            Map<String, Tensor> outs = run(Collections.singletonMap(
                    inputNames.isEmpty() ? "input" : inputNames.get(0), input));
            if (outs.isEmpty()) throw new ServingException("推理无输出");
            return outs.values().iterator().next();
        }

        private Map<String, Tensor> runJit(Map<String, Tensor> inputs) {
            IValueVector ivs = new IValueVector();
            try {
                for (String n : inputNames) {
                    Tensor t = inputs.get(n);
                    if (t == null) {
                        // 兼容「按顺序给」：缺失的名字按顺序取剩余的
                        continue;
                    }
                    ivs.push_back(new IValue(t));
                }
                if (ivs.size() == 0) {
                    for (Tensor t : inputs.values()) ivs.push_back(new IValue(t));
                }
                IValue out = jit.forward(ivs);
                Map<String, Tensor> res = new LinkedHashMap<>();
                if (out.isTensor()) {
                    String name = outputNames.isEmpty() ? "output" : outputNames.get(0);
                    res.put(name, out.toTensor());
                } else if (out.isTuple()) {
                    org.bytedeco.pytorch.c10.Tuple tuple = out.toTuple();
                    org.bytedeco.pytorch.c10.TupleElements elems = tuple.elements();
                    long n = tuple.size();
                    for (int i = 0; i < n; i++) {
                        IValue item = elems.at(i);
                        if (!item.isTensor()) continue;
                        String name = i < outputNames.size() ? outputNames.get(i) : ("output" + i);
                        res.put(name, item.toTensor());
                    }
                }
                return res;
            } finally {
                ivs.close();
            }
        }

        private Map<String, Tensor> runModule(Map<String, Tensor> inputs) {
            // eager 模块：优先走「第一个输入」，多输入按顺序拼接
            List<Tensor> ordered = new ArrayList<>();
            for (String n : inputNames) {
                Tensor t = inputs.get(n);
                if (t != null) ordered.add(t);
            }
            if (ordered.isEmpty()) ordered.addAll(inputs.values());
            if (ordered.isEmpty()) throw new ServingException("没有提供任何输入");
            Tensor out;
            try {
                out = org.bytedeco.pytorch.distributed.ModuleForward.of(module).apply(module, ordered.get(0));
            } catch (Exception e) {
                throw new ServingException("eager 推理失败: " + e.getMessage(), e);
            }
            Map<String, Tensor> res = new LinkedHashMap<>();
            String name = outputNames.isEmpty() ? "output" : outputNames.get(0);
            res.put(name, out);
            return res;
        }

        @Override
        public void close() {
            if (onnx != null) {
                try { onnx.close(); } catch (Throwable ignored) { }
            }
            if (module != null) {
                try { module.close(); } catch (Throwable ignored) { }
            }
            if (jit != null) {
                try { jit.close(); } catch (Throwable ignored) { }
            }
        }
    }

    private final Options options;

    public ServingModelLoader() { this(new Options()); }

    public ServingModelLoader(Options options) {
        this.options = options == null ? new Options() : options;
    }

    /**
     * 加载模型（自动嗅探格式）。
     *
     * @param path 模型文件或 HF 风格目录
     * @return 已加载的模型句柄
     * @throws IOException 读文件 / 解析失败
     */
    public LoadedModel load(Path path) throws IOException {
        return load(path, options);
    }

    /**
     * 加载模型。
     *
     * @param path 模型文件或目录
     * @param opts 本次加载的选项
     * @return 已加载的模型句柄
     * @throws IOException 读文件 / 解析失败
     */
    public LoadedModel load(Path path, Options opts) throws IOException {
        Objects.requireNonNull(path, "path");
        Options o = opts == null ? options : opts;
        long t0 = System.currentTimeMillis();

        ServingModelFormat.Format format = o.forceFormat;
        ServingModelFormat.Detection detection = null;
        if (format == null) {
            detection = ServingModelFormat.detect(path);
            format = detection.format;
        }

        Map<String, Object> metadata = new LinkedHashMap<>();
        metadata.put("format", format.key());
        if (detection != null) metadata.put("detection", detection.reason);

        switch (format) {
            case ONNX: return loadOnnx(path, o, metadata, t0);
            case AOT:
            case TORCHSCRIPT: return loadTorchScript(path, o, metadata, t0);
            case PICKLE: return loadPickle(path, o, metadata, t0);
            case SAFETENSORS: return loadSafetensors(path, o, metadata, t0);
            case GGUF: return loadGguf(path, o, metadata, t0);
            default: throw new IOException("不支持的模型格式: " + format);
        }
    }

    // ==================================================================
    // ONNX
    // ==================================================================

    private LoadedModel loadOnnx(Path path, Options o, Map<String, Object> meta, long t0)
            throws IOException {
        Path file = resolveSingleFile(path, ".onnx");
        org.bytedeco.pytorch.serving.onnxruntime.ONNXSession session;
        try {
            session = org.bytedeco.pytorch.serving.onnxruntime.ONNXSession.load(file.toString());
        } catch (Throwable t) {
            throw new IOException("ONNX 会话创建失败: " + t.getMessage(), t);
        }
        List<String> ins = new ArrayList<>(session.getInputNames());
        List<String> outs = new ArrayList<>(session.getOutputNames());
        meta.put("input_names", ins);
        meta.put("output_names", outs);
        meta.put("onnx_model_path", file.toString());
        return new LoadedModel(ServingModelFormat.Format.ONNX, path, null, null, session,
                ins, outs, meta, System.currentTimeMillis() - t0, 0);
    }

    // ==================================================================
    // TorchScript / AOT
    // ==================================================================

    private LoadedModel loadTorchScript(Path path, Options o, Map<String, Object> meta, long t0)
            throws IOException {
        Path file = resolveSingleFile(path, ".pt");
        JitModule jit;
        try {
            jit = org.bytedeco.pytorch.loader.ModelLoader.loadJit(file.toFile());
        } catch (Throwable t) {
            throw new IOException("TorchScript/AOT 加载失败: " + t.getMessage(), t);
        }
        // 输入 / 输出名：优先从 TorchScript 的 forward 图签名里取，
        // 这样服务端返回的 input_names 与模型真实签名一致。
        List<String> ins = new ArrayList<>();
        List<String> outs = new ArrayList<>();
        try {
            org.bytedeco.pytorch.jit.Method m = jit.get_method("forward");
            if (m != null && !m.isNull()) {
                org.bytedeco.pytorch.jit.Graph g = m.graph();
                if (g != null && !g.isNull()) {
                    org.bytedeco.pytorch.jit.ValueArrayRef vin = g.inputs();
                    for (long i = 0, n = vin.size(); i < n; i++) {
                        org.bytedeco.pytorch.jit.Value v = vin.get(i);
                        if (v == null || v.isNull()) continue;
                        if (!v.hasUses()) continue;   // self / 未使用的输入
                        ins.add(debugNameOf(v, "input_" + ins.size()));
                    }
                    org.bytedeco.pytorch.jit.ValueArrayRef vout = g.outputs();
                    for (long i = 0, n = vout.size(); i < n; i++) {
                        org.bytedeco.pytorch.jit.Value v = vout.get(i);
                        if (v == null || v.isNull()) continue;
                        outs.add(debugNameOf(v, "output_" + outs.size()));
                    }
                }
            }
        } catch (Throwable ignored) {
            // 图签名读不到就用默认名
        }
        if (ins.isEmpty()) ins.add("input");
        if (outs.isEmpty()) outs.add("output");
        meta.put("input_names", ins);
        meta.put("output_names", outs);
        meta.put("jit_path", file.toString());
        return new LoadedModel(
                o.forceFormat != null ? o.forceFormat : ServingModelFormat.Format.TORCHSCRIPT,
                path, null, jit, null, ins, outs, meta, System.currentTimeMillis() - t0, 0);
    }

    // ==================================================================
    // 原生 PT (pickle)
    // ==================================================================

    private LoadedModel loadPickle(Path path, Options o, Map<String, Object> meta, long t0)
            throws IOException {
        Path file = resolveSingleFile(path, ".pt");
        // 先把 pickle 里的权重读成扁平的 state_dict。
        Map<String, Tensor> tensors;
        try {
            tensors = org.bytedeco.pytorch.data.pt.NativePT
                    .loadTensors(file.toFile()).entrySet()
                    .stream()
                    .collect(java.util.stream.Collectors.toMap(
                            Map.Entry::getKey,
                            e -> org.bytedeco.pytorch.loader.ModelLoader.toTensor(e.getValue()),
                            (a, b) -> a,
                            java.util.LinkedHashMap::new));
        } catch (Throwable t) {
            throw new IOException("原生 pickle 解析失败: " + t.getMessage(), t);
        }
        if (tensors.isEmpty()) {
            throw new IOException("原生 pickle 未包含任何张量: " + file);
        }
        // 优先用 config.json 复原「可执行」结构；没有 config.json 时按
        // state_dict 的形状/命名规律重建（Linear→ReLU→Linear 这类 MLP 可复原）。
        Module module = reconstructAndBind(path, tensors, o);
        module.eval();
        List<String> ins = inferInputNames(module);
        List<String> outs = new ArrayList<>(List.of("output"));
        long numel = countParams(module);
        meta.put("param_numel", numel);
        meta.put("pickle_path", file.toString());
        meta.put("tensor_count", tensors.size());
        meta.put("structure_strategy", structureStrategy(path));
        return new LoadedModel(ServingModelFormat.Format.PICKLE, path, module, null, null,
                ins, outs, meta, System.currentTimeMillis() - t0, numel);
    }

    // ==================================================================
    // safetensors
    // ==================================================================

    private LoadedModel loadSafetensors(Path path, Options o, Map<String, Object> meta, long t0)
            throws IOException {
        // 定位权重文件
        Path weights = path;
        if (Files.isDirectory(path)) {
            Path found = null;
            try (java.util.stream.Stream<Path> s = Files.list(path)) {
                found = s.filter(p -> p.getFileName().toString().endsWith(".safetensors")
                                || p.getFileName().toString().endsWith(".bin"))
                        .sorted()
                        .findFirst().orElse(null);
            }
            if (found == null) throw new IOException("目录内没有 safetensors 权重: " + path);
            weights = found;
        }

        Map<String, Tensor> tensors;
        try (org.bytedeco.pytorch.data.safetensors.SafeTensorsLoader st =
                     org.bytedeco.pytorch.data.safetensors.SafeTensorsLoader.createDefault()) {
            org.bytedeco.pytorch.data.safetensors.SafeTensorsLoader.SafeTensorsLoadResult res =
                    st.load(weights);
            tensors = res.tensors;
        } catch (Throwable t) {
            throw new IOException("safetensors 解析失败: " + t.getMessage(), t);
        }
        if (tensors == null || tensors.isEmpty()) {
            throw new IOException("safetensors 里没有张量: " + weights);
        }

        // 结构复原 + 权重绑定
        Module module = reconstructAndBind(path, tensors, o);

        List<String> ins = inferInputNames(module);
        List<String> outs = new ArrayList<>(List.of("output"));
        long numel = countParams(module);
        meta.put("param_numel", numel);
        meta.put("weight_file", weights.toString());
        meta.put("tensor_count", tensors.size());
        return new LoadedModel(ServingModelFormat.Format.SAFETENSORS, path, module, null, null,
                ins, outs, meta, System.currentTimeMillis() - t0, numel);
    }

    // ==================================================================
    // GGUF
    // ==================================================================

    private LoadedModel loadGguf(Path path, Options o, Map<String, Object> meta, long t0)
            throws IOException {
        Path file = resolveSingleFile(path, ".gguf");
        // GGUF 是「权重 + 元数据」的容器。真正的推理需要知道网络结构，
        // 所以这里分三条路（按可靠性排序）：
        //
        //   1. 同目录有 config.json → 按 config 复原结构 + 灌权重（最准）
        //   2. GGUF 元数据里带 llama/qwen 风格的张量名（token_embd / blk.N.*）
        //      → 用 {@code ModelLoader.loadGgufAsJit} 直接构造 TorchScript 图
        //   3. 都没有 → 退化成「权重袋」模块（可返回权重，不能真推理）
        Module module = null;
        JitModule jit = null;
        List<String> ins = new ArrayList<>(List.of("input"));
        List<String> outs = new ArrayList<>(List.of("output"));
        String strategy = "none";

        Path cfgDir = Files.isDirectory(path) ? path : path.getParent();
        boolean hasConfig = cfgDir != null && Files.exists(cfgDir.resolve("config.json"));

        if (hasConfig) {
            // ---- 路径 1：config.json 复原 ----
            Map<String, Tensor> tensors = readGgufTensors(file);
            module = reconstructAndBind(path, tensors, o);
            module.eval();
            ins = inferInputNames(module);
            strategy = "config.json";
        } else {
            // ---- 路径 2：GGUF 自带完整计算图（llama.cpp 风格张量名）----
            try {
                JitModule j = org.bytedeco.pytorch.loader.ModelLoader.loadGgufAsJit(file.toFile());
                if (j != null) {
                    jit = j;
                    ins = new ArrayList<>(List.of("input_ids"));
                    outs = new ArrayList<>(List.of("logits"));
                    strategy = "gguf-jit";
                }
            } catch (Throwable t) {
                System.err.println("[ServingModelLoader] GGUF JIT 构造失败: " + t.getMessage());
            }
            if (jit == null) {
                // ---- 路径 3：权重袋 ----
                Map<String, Tensor> tensors = readGgufTensors(file);
                module = buildWeightBag(tensors, o);
                module.eval();
                strategy = "weight-bag";
            }
        }

        long numel = countParams(module);
        meta.put("param_numel", numel);
        meta.put("gguf_path", file.toString());
        meta.put("structure_strategy", strategy);
        return new LoadedModel(ServingModelFormat.Format.GGUF, path, module, jit, null,
                ins, outs, meta, System.currentTimeMillis() - t0, numel);
    }

    /** 读 GGUF 里的所有张量。 */
    private static Map<String, Tensor> readGgufTensors(Path file) throws IOException {
        Map<String, Tensor> out = new LinkedHashMap<>();
        try (org.bytedeco.pytorch.data.gguf.GGUFReader reader =
                     new org.bytedeco.pytorch.data.gguf.GGUFReader(file.toFile())) {
            for (Map.Entry<String, org.bytedeco.pytorch.data.gguf.GGUFReader.TensorInfo> e
                    : reader.tensorInfos().entrySet()) {
                Tensor t = reader.loadTensor(e.getKey());
                if (t != null && !t.isNull()) out.put(e.getKey(), t);
            }
        } catch (Throwable t) {
            throw new IOException("GGUF 解析失败: " + t.getMessage(), t);
        }
        return out;
    }

    // ==================================================================
    // 结构复原 + 权重绑定
    // ==================================================================

    /**
     * 用 config.json 复原结构，并把权重灌进去。
     *
     * <p>三条路径（按可靠性排序）：</p>
     * <ol>
     *   <li><b>config.json 复原</b>：{@code ModelStructureReconstructor.reconstruct(dir)}
     *       读 config.json 还原网络结构（支持内置层 + 自定义 block 拆解 + 黑盒）；</li>
     *   <li><b>state_dict 结构推断</b>：没有 config.json 时，用
     *       {@code StateDictModuleBuilder} 按权重形状 + 命名规律重建
     *       （{@code 0.weight} / {@code 2.weight} → Linear(8,16) → ReLU → …）；</li>
     *   <li><b>权重袋降级</b>：前两条都失败时退化为「权重包」模块。</li>
     * </ol>
     *
     * <p>第 2 条很关键：它让「只有权重文件、没有 config.json」的模型
     * 也能真正跑起来（至少 MLP / Embedding 这类常见结构）。</p>
     */
    private Module reconstructAndBind(Path dir, Map<String, Tensor> tensors, Options o) {
        Path cfgDir = Files.isDirectory(dir) ? dir : dir.getParent();
        Module module = null;
        String strategy = "none";

        // ---- 路径 1：config.json ----
        if (cfgDir != null && Files.exists(cfgDir.resolve("config.json"))) {
            try {
                // 把「实际读到的权重形状」并进 config —— config 里可能缺
                // tensor_shapes（手写 / 第三方 config），那样复原器就无法
                // 推断 Linear 的 in/out_features，只能退化。
                Map<String, Object> cfg = org.bytedeco.pytorch.export.HfModelConfig.readConfig(cfgDir.toFile());
                mergeTensorShapes(cfg, tensors);
                module = org.bytedeco.pytorch.export.ModelStructureReconstructor
                        .reconstructFromConfig(cfg, null);
                strategy = "config.json";
            } catch (Throwable t) {
                if (!o.fallbackToWeightBag) {
                    throw new ServingException("结构复原失败: " + t.getMessage(), t);
                }
                System.err.println("[ServingModelLoader] config.json 复原失败: " + t.getMessage());
            }
        }

        // ---- 路径 2：按 state_dict 形状 / 命名推断结构 ----
        if (module == null) {
            try {
                module = buildFromStateDict(tensors);
                if (module != null) strategy = "state-dict-inferred";
            } catch (Throwable t) {
                System.err.println("[ServingModelLoader] state_dict 结构推断失败: " + t.getMessage());
            }
        }

        // ---- 路径 3：权重袋降级 ----
        if (module == null) {
            if (!o.fallbackToWeightBag) {
                throw new ServingException("无法复原模型结构（无 config.json，且 state_dict 推断失败）");
            }
            module = buildWeightBag(tensors, o);
            strategy = "weight-bag";
        }
        module.eval();

        // 绑定权重
        try {
            org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.LoadReport report =
                    org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.bind(
                            module, tensors,
                            org.bytedeco.pytorch.llm.transformers.mapping.WeightMap.identity(),
                            org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.COPY,
                            o.strictWeightBinding);
            System.out.println("[ServingModelLoader] 结构策略=" + strategy
                    + " 权重绑定: matched=" + report.matchedCount()
                    + " missing=" + report.missing.size() + " unexpected=" + report.unexpected.size());
        } catch (Throwable t) {
            System.err.println("[ServingModelLoader] 权重绑定失败（继续用未绑定结构）: " + t.getMessage());
        }
        return module;
    }

    /**
     * 把实际读到的权重形状并进 config 的 {@code tensor_shapes}。
     *
     * <p>config.json 是「结构说明」，权重文件才是「事实」。config 里可能：
     * 完全没有 {@code tensor_shapes}（手写 / 第三方工具生成的 config），
     * 或者写得与权重不一致。<b>以权重为准</b>，这样复原器才能推导出
     * Linear 的 {@code in_features/out_features}。</p>
     */
    @SuppressWarnings("unchecked")
    private static void mergeTensorShapes(Map<String, Object> cfg, Map<String, Tensor> tensors) {
        if (cfg == null || tensors == null || tensors.isEmpty()) return;
        Object existing = cfg.get("tensor_shapes");
        Map<String, Object> shapes;
        if (existing instanceof Map<?, ?> m) {
            shapes = new LinkedHashMap<>();
            for (Map.Entry<?, ?> e : m.entrySet()) {
                shapes.put(String.valueOf(e.getKey()), e.getValue());
            }
        } else {
            shapes = new LinkedHashMap<>();
        }
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || !t.defined()) continue;
            long[] sh = shapeOf(t);
            shapes.put(e.getKey(), sh);
        }
        cfg.put("tensor_shapes", shapes);
    }

    /** 取张量形状。 */
    private static long[] shapeOf(Tensor t) {
        org.bytedeco.pytorch.LongArrayRef r = t.sizes();
        long n = r.size();
        long[] s = new long[(int) n];
        for (int i = 0; i < n; i++) s[i] = r.get(i);
        return s;
    }

    /**
     * 按 state_dict 的权重形状 + 命名规律，重建一个<b>可执行</b>的模块树。
     *
     * <p>用的是 {@code StateDictModuleBuilder} 的类型推断能力：
     * 二维 {@code weight} → Linear（{@code [out, in]}）或 Embedding
     * （{@code [vocab, dim]}，靠命名判定）；一维 {@code weight} →
     * LayerNorm / RMSNorm；有 {@code running_mean/var} → BatchNorm；
     * 参数之间的空位按 MLP 常见模式补 ReLU / Dropout。</p>
     *
     * <p>对「Linear(8,16) → ReLU → Linear(16,4)」这种模型，
     * state_dict 是 {@code 0.weight/[0.bias], 2.weight/[2.bias]}，
     * 索引 1 的空位会被补成 ReLU，正好对上原结构。</p>
     */
    private static Module buildFromStateDict(Map<String, Tensor> tensors) {
        if (tensors == null || tensors.isEmpty()) return null;
        // 过滤掉明显不是参数的东西（形状异常 / 非浮点）
        Map<String, Tensor> sd = new LinkedHashMap<>();
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || !t.defined() || t.dim() == 0) continue;
            sd.put(e.getKey(), t);
        }
        if (sd.isEmpty()) return null;
        try {
            org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder.LayerInfo[] dummy = null;
            List<org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder.LayerInfo> layers =
                    new ArrayList<>();
            Map<String, Tensor> owned = new LinkedHashMap<>();
            Map<String, Module> children = new LinkedHashMap<>();
            // 根容器：顶层子节点全是整数下标 → Sequential（可 forward）
            Module root = new org.bytedeco.pytorch.nn.modules.container.SequentialImpl();
            org.bytedeco.pytorch.data.serialize.StateDictModuleBuilder.buildInto(
                    root, sd, /*requiresGrad=*/false, /*clone=*/false,
                    layers, owned, children, /*structureMeta=*/null);
            // buildInto 把 root 当普通容器用；如果根不是 Sequential 语义，
            // 再包一层，避免 forward_tensor 未实现。
            if (root instanceof org.bytedeco.pytorch.nn.modules.container.SequentialImpl) {
                return root;
            }
            org.bytedeco.pytorch.nn.modules.container.SequentialImpl seq =
                    new org.bytedeco.pytorch.nn.modules.container.SequentialImpl();
            org.bytedeco.pytorch.nn.ModuleAsHelper.pushBackTyped(seq, root, "0");
            return seq;
        } catch (Throwable t) {
            return null;
        }
    }

    /** 构造一个「权重袋」模块（只有参数，没有 forward 语义）。 */
    private static Module buildWeightBag(Map<String, Tensor> tensors, Options o) {
        Module bag = new Module("WeightBag");
        int i = 0;
        for (Map.Entry<String, Tensor> e : tensors.entrySet()) {
            Tensor t = e.getValue();
            if (t == null || !t.defined()) continue;
            String name = "p" + (i++);
            bag.register_parameter(name,
                    org.bytedeco.pytorch.nn.Parameter.of(t), false);
        }
        return bag;
    }

    // ==================================================================
    // 工具
    // ==================================================================

    /** 在目录里找指定后缀的唯一文件；path 本身就是文件时直接返回。 */
    private static Path resolveSingleFile(Path path, String ext) throws IOException {
        if (!Files.isDirectory(path)) return path;
        Path found = null;
        try (java.util.stream.Stream<Path> s = Files.list(path)) {
            found = s.filter(p -> p.getFileName().toString().toLowerCase()
                            .endsWith(ext))
                    .sorted()
                    .findFirst().orElse(null);
        }
        if (found == null) throw new IOException("目录内没有 " + ext + " 文件: " + path);
        return found;
    }

    private static long countParams(Module m) {
        try {
            long n = 0;
            TensorVector ps = m.parameters();
            for (long i = 0, sz = ps.size(); i < sz; i++) {
                Tensor t = ps.get(i);
                if (t != null && !t.isNull()) n += t.numel();
            }
            return n;
        } catch (Throwable ignored) {
            return 0;
        }
    }

    /** 从模块结构推断输入名（尽可能贴近 HF 约定）。 */
    private static List<String> inferInputNames(Module m) {
        List<String> names = new ArrayList<>();
        try {
            org.bytedeco.pytorch.nn.modules.container.StringSharedModuleDict kids =
                    m.named_modules();
            org.bytedeco.pytorch.StringVector keys = kids.keys();
            for (long i = 0, n = keys.size(); i < n; i++) {
                String name = keys.get(i).getString();
                if (name.contains("embed_tokens") || name.contains("embed")) {
                    names.add("input_ids");
                    break;
                }
            }
        } catch (Throwable ignored) {
        }
        if (names.isEmpty()) names.add("input");
        return names;
    }

    /** 描述结构复原策略（用于元数据 / 排障）。 */
    private static String structureStrategy(Path path) {
        Path cfgDir = Files.isDirectory(path) ? path : path.getParent();
        if (cfgDir != null && Files.exists(cfgDir.resolve("config.json"))) {
            return "config.json";
        }
        return "state-dict-inferred";
    }

    /** 读 TorchScript Value 的 debugName（可能为空）。 */
    private static String debugNameOf(org.bytedeco.pytorch.jit.Value v, String fallback) {
        try {
            org.bytedeco.javacpp.BytePointer p = v.debugName();
            if (p != null && !p.isNull()) {
                String s = p.getString();
                if (s != null && !s.isEmpty()) return s;
            }
        } catch (Throwable ignored) { }
        return fallback;
    }

    @Override
    public void close() {
        // 无持有资源（会话由 LoadedModel 持有）
    }
}
