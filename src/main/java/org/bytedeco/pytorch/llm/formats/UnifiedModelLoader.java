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
package org.bytedeco.pytorch.llm.formats;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * <b>六种模型格式的统一运行时加载器</b>（vLLM / SGLang 部署用）。
 *
 * <h2>为什么需要一个统一加载器</h2>
 * <p>vLLM / SGLang 的服务层需要在<b>不改一行调度/推理代码</b>的前提下，
 * 用任意一种格式的模型文件启动服务。六种格式的语义完全不同：</p>
 *
 * <table border="1">
 *   <caption>六种格式的运行时语义（务必分清）</caption>
 *   <tr><th>格式</th><th>装载内容</th><th>能否直接 forward</th><th>是否含计算图</th></tr>
 *   <tr><td>ONNX</td><td>ONNX 计算图</td><td>需 ONNX Runtime 会话</td><td>是</td></tr>
 *   <tr><td>AOT</td><td>AOT 归档（序列化 C++ 对象）</td><td>可</td><td>是</td></tr>
 *   <tr><td>SafeTensors</td><td>纯权重（state_dict）</td><td><b>否</b>，需重建模型骨架</td><td>否</td></tr>
 *   <tr><td>GGUF</td><td>量化权重 + 元数据</td><td><b>否</b>，需量化感知重建</td><td>否</td></tr>
 *   <tr><td>PT JIT</td><td>TorchScript 归档</td><td>可</td><td>是</td></tr>
 *   <tr><td>PT Pickle</td><td>纯权重（state_dict）</td><td><b>否</b>，需重建模型骨架</td><td>否</td></tr>
 * </table>
 *
 * <p><b>关键区分</b>：{@code PT JIT} 与 {@code PT Pickle} 是两个不同的东西，
 * 前者是 TorchScript 归档（含计算图，可直接 forward），
 * 后者是 Python pickle 的 state_dict（只有权重，必须重建骨架）。
 * 把两者混为一谈就会出现「加载成功但推理结果不对」的问题。</p>
 *
 * <h2>使用方式</h2>
 * <pre>{@code
 *   UnifiedModelLoader loader = UnifiedModelLoader.forPath(Path.of("/models/qwen"));
 *   UnifiedModel model = loader.load();          // 自动识别格式
 *   model.forward(inputIds, attentionMask);      // 统一调用
 * }</pre>
 *
 * <p>也可以显式指定格式（避免后缀歧义，例如 {@code model.pt} 到底是 jit 还是 pickle）：</p>
 * <pre>{@code
 *   UnifiedModel model = loader.load(ModelFileFormat.JIT_PT);
 * }</pre>
 */
public final class UnifiedModelLoader {

    private UnifiedModelLoader() {
        this(null, "mps", null);
    }

    /** 六种模型文件格式。 */
    public enum ModelFileFormat {
        /** ONNX 计算图（{@code .onnx}）。 */
        ONNX("onnx", ".onnx"),
        /** AOT 归档（{@code .aot} / {@code .pt2}）。 */
        AOT("aot", ".aot"),
        /** SafeTensors 权重（{@code .safetensors}）。 */
        SAFETENSORS("safetensors", ".safetensors"),
        /** GGUF 量化权重（{@code .gguf}）。 */
        GGUF("gguf", ".gguf"),
        /** TorchScript 归档（{@code .ts.pt} / {@code _ts.pt}）。 */
        JIT_PT("pt", ".pt"),
        /** Python pickle 的 state_dict（{@code .pt}）。 */
        PICKLE("pickle", ".pkl");

        private final String id;
        private final String extension;

        ModelFileFormat(String id, String extension) {
            this.id = id;
            this.extension = extension;
        }

        public String id() { return id; }
        public String extension() { return extension; }

        /** 该格式是否自带计算图（可直接 forward，无需重建骨架）。 */
        public boolean hasGraph() {
            return this == ONNX || this == AOT || this == JIT_PT;
        }

        /** 该格式是否是「纯权重」（需要重建模型骨架）。 */
        public boolean isWeightsOnly() {
            return this == SAFETENSORS || this == GGUF || this == PICKLE;
        }
    }

    /** 加载失败时抛出的异常，携带足够定位的信息。 */
    public static final class ModelLoadException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        public ModelLoadException(String message) { super(message); }
        public ModelLoadException(String message, Throwable cause) { super(message, cause); }
    }

    /** 加载结果。 */
    public static final class UnifiedModel {
        private final ModelFileFormat format;
        private final Path path;
        private final Object backend;
        private final Map<String, Object> metadata;
        private final boolean graphBearing;

        UnifiedModel(ModelFileFormat format, Path path, Object backend,
                     Map<String, Object> metadata, boolean graphBearing) {
            this.format = format;
            this.path = path;
            this.backend = backend;
            this.metadata = metadata == null ? Collections.emptyMap() : metadata;
            this.graphBearing = graphBearing;
        }

        public ModelFileFormat format() { return format; }
        public Path path() { return path; }
        /** 后端句柄：ONNX 会话 / TorchScript 模块 / 权重表 / GGUF 读取器。 */
        public Object backend() { return backend; }
        public Map<String, Object> metadata() { return metadata; }
        /** 是否自带计算图。 */
        public boolean hasGraph() { return graphBearing; }

        @Override
        public String toString() {
            return "UnifiedModel{format=" + format.id()
                    + ", path=" + path
                    + ", hasGraph=" + graphBearing
                    + ", metadata=" + metadata.size() + " 项}";
        }
    }

    private final Path root;
    private final String device;
    private final Map<String, Object> options;

    private UnifiedModelLoader(Path root, String device, Map<String, Object> options) {
        this.root = root;
        this.device = device == null ? "mps" : device;
        this.options = options == null ? new LinkedHashMap<>() : new LinkedHashMap<>(options);
    }

    /** 自动识别目录里的模型文件。 */
    public static UnifiedModelLoader forPath(Path root) {
        return new UnifiedModelLoader(root, "mps", null);
    }

    /** 指定推理设备。 */
    public UnifiedModelLoader withDevice(String device) {
        return new UnifiedModelLoader(root, device, options);
    }

    /** 透传给各后端的额外选项。 */
    public UnifiedModelLoader withOption(String key, Object value) {
        Map<String, Object> o = new LinkedHashMap<>(options);
        o.put(key, value);
        return new UnifiedModelLoader(root, device, o);
    }

    /**
     * 自动识别并加载。
     *
     * <p>识别优先级（同一个目录里可能同时存在多种格式）：</p>
     * <ol>
     *   <li>{@code model.onnx} / {@code *.onnx}</li>
     *   <li>{@code *.safetensors}</li>
     *   <li>{@code *.gguf}</li>
     *   <li>{@code *.aot} / {@code *.pt2}</li>
     *   <li>{@code *_ts.pt}（TorchScript）</li>
     *   <li>{@code *.pt}（pickle state_dict）</li>
     * </ol>
     */
    public UnifiedModel load() {
        ModelFileFormat fmt = detectFormat();
        return load(fmt);
    }

    /** 按指定格式加载。 */
    public UnifiedModel load(ModelFileFormat fmt) {
        Path p = resolve(fmt);
        if (p == null) {
            throw new ModelLoadException("目录 " + root + " 下找不到 " + fmt.id() + " 格式的模型文件");
        }
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("device", device);
        meta.put("options", options);
        switch (fmt) {
            case ONNX: return loadOnnx(p, meta);
            case AOT: return loadAot(p, meta);
            case JIT_PT: return loadJit(p, meta);
            case SAFETENSORS: return loadSafeTensors(p, meta);
            case GGUF: return loadGguf(p, meta);
            case PICKLE: return loadPickle(p, meta);
            default: throw new ModelLoadException("未支持的格式: " + fmt);
        }
    }

    // ---- 格式识别 ---------------------------------------------------------

    /** 探测目录（或单个文件）里的模型格式。 */
    public ModelFileFormat detectFormat() {
        if (Files.isRegularFile(root)) {
            ModelFileFormat f = detectByName(root.getFileName().toString());
            if (f != null) return f;
            throw new ModelLoadException("无法从文件名识别格式: " + root);
        }
        // 目录：按优先级逐个探测
        String[] preferred = {"model.onnx", "model.safetensors", "model.gguf",
                              "model.aot", "model.pt2", "model.pt", "model.pkl"};
        for (String name : preferred) {
            Path p = root.resolve(name);
            if (Files.isRegularFile(p)) {
                ModelFileFormat f = detectByName(name);
                if (f != null) return f;
            }
        }
        List<Path> all = listFiles();
        // safetensors（可能分片，取 index 优先）
        for (Path p : all) {
            if (p.getFileName().toString().endsWith(".safetensors")
                    || p.getFileName().toString().endsWith(".safetensors.index.json")) {
                return ModelFileFormat.SAFETENSORS;
            }
        }
        for (Path p : all) {
            if (p.getFileName().toString().endsWith(".gguf")) return ModelFileFormat.GGUF;
        }
        for (Path p : all) {
            String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
            if (n.endsWith(".onnx")) return ModelFileFormat.ONNX;
        }
        for (Path p : all) {
            String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
            if (n.endsWith(".aot") || n.endsWith(".pt2")) return ModelFileFormat.AOT;
        }
        for (Path p : all) {
            String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
            if (n.endsWith("_ts.pt") || n.endsWith("_ts.jit")) return ModelFileFormat.JIT_PT;
        }
        for (Path p : all) {
            String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
            if (n.endsWith(".pt")) return ModelFileFormat.PICKLE;
        }
        throw new ModelLoadException("目录 " + root + " 下找不到任何受支持的模型文件");
    }

    private static ModelFileFormat detectByName(String name) {
        String n = name.toLowerCase(Locale.ROOT);
        if (n.endsWith(".safetensors") || n.endsWith(".safetensors.index.json")) {
            return ModelFileFormat.SAFETENSORS;
        }
        if (n.endsWith(".gguf")) return ModelFileFormat.GGUF;
        if (n.endsWith(".onnx")) return ModelFileFormat.ONNX;
        if (n.endsWith(".aot") || n.endsWith(".pt2")) return ModelFileFormat.AOT;
        if (n.endsWith("_ts.pt") || n.endsWith("_ts.jit")) return ModelFileFormat.JIT_PT;
        if (n.endsWith(".pkl")) return ModelFileFormat.PICKLE;
        if (n.endsWith(".pt")) return ModelFileFormat.PICKLE;
        return null;
    }

    /** 解析该格式对应的实际文件路径。 */
    public Path resolve(ModelFileFormat fmt) {
        if (Files.isRegularFile(root)) {
            ModelFileFormat f = detectByName(root.getFileName().toString());
            return (f == fmt) ? root : null;
        }
        List<Path> all = listFiles();
        switch (fmt) {
            case ONNX:
                for (Path p : all) {
                    if (p.getFileName().toString().endsWith(".onnx")) return p;
                }
                return null;
            case AOT:
                for (Path p : all) {
                    String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    if (n.endsWith(".aot") || n.endsWith(".pt2")) return p;
                }
                return null;
            case JIT_PT:
                for (Path p : all) {
                    String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    if (n.endsWith("_ts.pt") || n.endsWith("_ts.jit")) return p;
                }
                return null;
            case SAFETENSORS:
                for (Path p : all) {
                    if (p.getFileName().toString().endsWith(".safetensors.index.json")) return p;
                }
                for (Path p : all) {
                    if (p.getFileName().toString().endsWith(".safetensors")) return p;
                }
                return null;
            case GGUF:
                for (Path p : all) {
                    if (p.getFileName().toString().endsWith(".gguf")) return p;
                }
                return null;
            case PICKLE:
            default:
                for (Path p : all) {
                    String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    if (n.endsWith(".pkl")) return p;
                }
                for (Path p : all) {
                    String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
                    if (n.endsWith(".pt") && !n.endsWith("_ts.pt")) return p;
                }
                return null;
        }
    }

    private List<Path> listFiles() {
        List<Path> out = new ArrayList<>();
        try (java.util.stream.Stream<Path> s = Files.list(root)) {
            s.filter(Files::isRegularFile).forEach(out::add);
        } catch (Exception e) {
            throw new ModelLoadException("无法列出目录 " + root, e);
        }
        out.sort(java.util.Comparator.comparing(p -> p.getFileName().toString()));
        return out;
    }

    // ---- 各格式的实际加载 -------------------------------------------------

    private UnifiedModel loadOnnx(Path p, Map<String, Object> meta) {
        try {
            Class<?> cls = Class.forName("org.bytedeco.pytorch.serving.onnxruntime.ONNXSession");
            Object session = cls.getMethod("load", String.class).invoke(null, p.toString());
            meta.put("graphBearing", Boolean.TRUE);
            return new UnifiedModel(ModelFileFormat.ONNX, p, session, meta, true);
        } catch (Exception e) {
            throw new ModelLoadException("ONNX 加载失败: " + p, e);
        }
    }

    private UnifiedModel loadAot(Path p, Map<String, Object> meta) {
        try {
            Class<?> cls = Class.forName("org.bytedeco.pytorch.aot.AOTExporter");
            Object m = cls.getMethod("load", java.io.File.class).invoke(null, p.toFile());
            meta.put("graphBearing", Boolean.TRUE);
            return new UnifiedModel(ModelFileFormat.AOT, p, m, meta, true);
        } catch (Exception e) {
            throw new ModelLoadException("AOT 加载失败: " + p, e);
        }
    }

    private UnifiedModel loadJit(Path p, Map<String, Object> meta) {
        try {
            Class<?> cls = Class.forName("org.bytedeco.pytorch.loader.ModelLoader");
            Object m = cls.getMethod("loadJit", java.io.File.class).invoke(null, p.toFile());
            meta.put("graphBearing", Boolean.TRUE);
            return new UnifiedModel(ModelFileFormat.JIT_PT, p, m, meta, true);
        } catch (Exception e) {
            throw new ModelLoadException("TorchScript 加载失败: " + p, e);
        }
    }

    private UnifiedModel loadSafeTensors(Path p, Map<String, Object> meta) {
        try {
            Class<?> cls = Class.forName("org.bytedeco.pytorch.data.safetensors.SafeTensorsLoader");
            Object loader = cls.getMethod("createDefault").invoke(null);
            Object result = cls.getMethod("load", Path.class).invoke(loader, p);
            meta.put("graphBearing", Boolean.FALSE);
            meta.put("note", "SafeTensors 只含权重，需要用模型骨架重建后才能推理");
            return new UnifiedModel(ModelFileFormat.SAFETENSORS, p, result, meta, false);
        } catch (Exception e) {
            throw new ModelLoadException("SafeTensors 加载失败: " + p, e);
        }
    }

    private UnifiedModel loadGguf(Path p, Map<String, Object> meta) {
        try {
            Class<?> cls = Class.forName("org.bytedeco.pytorch.data.gguf.GGUFReader");
            Object r = cls.getConstructor(java.io.File.class).newInstance(p.toFile());
            meta.put("graphBearing", Boolean.FALSE);
            meta.put("note", "GGUF 是量化权重 + 元数据，需要量化感知重建后才能推理");
            return new UnifiedModel(ModelFileFormat.GGUF, p, r, meta, false);
        } catch (Exception e) {
            throw new ModelLoadException("GGUF 加载失败: " + p, e);
        }
    }

    private UnifiedModel loadPickle(Path p, Map<String, Object> meta) {
        try {
            Class<?> cls = Class.forName("org.bytedeco.pytorch.loader.ModelLoader");
            Object t = cls.getMethod("loadNativePt", java.io.File.class).invoke(null, p.toFile());
            meta.put("graphBearing", Boolean.FALSE);
            meta.put("note", "PT Pickle 只含 state_dict（与 TorchScript 归档不同），需要重建骨架后推理");
            return new UnifiedModel(ModelFileFormat.PICKLE, p, t, meta, false);
        } catch (Exception e) {
            throw new ModelLoadException("PT Pickle 加载失败: " + p, e);
        }
    }
}
