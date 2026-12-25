/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
 * or as provided by the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.enterprise;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.llm.bitsandbytes.BitsAndBytes;
import org.bytedeco.pytorch.llm.enterprise.EnterpriseModelFormat.Format;
import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.quantization.BitsAndBytesConfig;
import org.bytedeco.pytorch.llm.tokenizers.DirectoryTokenizerLoader;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.loading.SnapshotFiles;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.llm.transformers.mapping.ModelRegistry;
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.options.ONNXOptions;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * <b>企业级统一管线</b> —— 把下面所有模块真正联动成「一条龙」：
 *
 * <pre>
 *   HF Hub (模型 / 分词器 / 数据集)
 *        │
 *        ├── llm/hub          → 下载快照（config / tokenizer / weights）
 *        ├── llm/tokenizers   → 解析 tokenizer.json / vocab / merges
 *        ├── data/safetensors → 零拷贝 mmap 读权重
 *        ├── llm/bitsandbytes → NF4/INT8 量化（QLoRA）
 *        └── 设备策略          → CUDA &gt; MPS &gt; CPU（不再默认 CPU）
 * </pre>
 *
 * <p><b>用法</b>：</p>
 * <pre>{@code
 * // 1) 自动设备（CUDA > MPS > CPU）
 * EnterprisePipeline p = EnterprisePipeline.create();
 *
 * // 2) 从 HF 仓库直接跑
 * EnterpriseModel m = p.fromPretrained("Qwen/Qwen2-0.5B-Instruct");
 * System.out.println(m.deviceName());     // cuda:0 / mps / cpu
 * System.out.println(m.chat(List.of(Map.of("role","user","content","hi"))));
 *
 * // 3) 本地六格式之一
 * EnterpriseModel g = p.load(Path.of("model.gguf"));
 * }</pre>
 */
public final class EnterprisePipeline {

    /** 管线选项。 */
    public static final class Options {
        /** 目标设备（null → 自动探测：CUDA &gt; MPS &gt; CPU）。 */
        public String device;
        /** 强制格式（null → 内容嗅探）。 */
        public Format forceFormat;
        /** 是否严格权重绑定。 */
        public boolean strict = false;
        /** 是否零拷贝 mmap 载入权重。 */
        public boolean zeroCopyMmap = true;
        /** 是否加载 tokenizer。 */
        public boolean loadTokenizer = true;
        /** HF 量化配置（4bit / 8bit）。 */
        public BitsAndBytesConfig quantizationConfig;
        /** HF revision。 */
        public String revision = "main";
        /** HF token。 */
        public String token;
        /** HF 缓存目录。 */
        public String cacheDir;
        /** 离线模式（只用本地缓存）。 */
        public boolean offline = false;
        /** 强制 CPU 权重绑定后再迁移（避免 GPU 直接 mmap 导致的页错误风暴）。 */
        public boolean loadOnCpuThenMove = true;
        /** ONNX 执行提供程序（null → 按设备自动选择）。 */
        public String onnxExecutionProvider;
        /** 日志回调。 */
        public java.util.function.Consumer<String> logger;

        public Options device(String v) { this.device = v; return this; }
        public Options forceFormat(Format v) { this.forceFormat = v; return this; }
        public Options strict(boolean v) { this.strict = v; return this; }
        public Options zeroCopyMmap(boolean v) { this.zeroCopyMmap = v; return this; }
        public Options loadTokenizer(boolean v) { this.loadTokenizer = v; return this; }
        public Options quantizationConfig(BitsAndBytesConfig v) { this.quantizationConfig = v; return this; }
        public Options quantization_config(BitsAndBytesConfig v) { return quantizationConfig(v); }
        public Options revision(String v) { this.revision = v; return this; }
        public Options token(String v) { this.token = v; return this; }
        public Options cacheDir(String v) { this.cacheDir = v; return this; }
        public Options offline(boolean v) { this.offline = v; return this; }
        public Options loadOnCpuThenMove(boolean v) { this.loadOnCpuThenMove = v; return this; }
        public Options onnxExecutionProvider(String v) { this.onnxExecutionProvider = v; return this; }
        public Options logger(java.util.function.Consumer<String> v) { this.logger = v; return this; }
    }

    private final Options options;
    private final EnterpriseDevice device;
    private final HfHub hub;

    private EnterprisePipeline(Options options) {
        this.options = options == null ? new Options() : options;
        this.device = this.options.device == null
                ? EnterpriseDevice.globalDefault()
                : EnterpriseDevice.of(this.options.device, EnterpriseDevice.globalDefault());
        this.hub = buildHub(this.options);
    }

    // ------------------------------------------------------------------
    // 工厂
    // ------------------------------------------------------------------

    /** 创建管线（自动设备 + 环境变量 Hub）。 */
    public static EnterprisePipeline create() {
        return new EnterprisePipeline(new Options());
    }

    /** 创建管线（指定选项）。 */
    public static EnterprisePipeline create(Options options) {
        return new EnterprisePipeline(options);
    }

    /** 创建管线（指定设备）。 */
    public static EnterprisePipeline on(String deviceSpec) {
        return new EnterprisePipeline(new Options().device(deviceSpec));
    }

    private static HfHub buildHub(Options o) {
        HfHub.Builder b = HfHub.create().offline(o.offline);
        if (o.token != null && !o.token.isBlank()) b.token(o.token);
        if (o.cacheDir != null && !o.cacheDir.isBlank()) b.cacheDir(Path.of(o.cacheDir));
        if (o.logger != null) b.logger(o.logger);
        return b.build();
    }

    // ------------------------------------------------------------------
    // 访问器
    // ------------------------------------------------------------------

    /** 设备策略。 */
    public EnterpriseDevice device() { return device; }

    /** Hub 客户端。 */
    public HfHub hub() { return hub; }

    /** 选项。 */
    public Options options() { return options; }

    // ------------------------------------------------------------------
    // 加载入口
    // ------------------------------------------------------------------

    /**
     * 从 HF 仓库加载（自动下载 config / tokenizer / weights）。
     */
    public EnterpriseModel fromPretrained(String modelId) throws IOException {
        return fromPretrained(modelId, new Options());
    }

    /**
     * 从 HF 仓库加载（本次调用覆盖选项）。
     */
    public EnterpriseModel fromPretrained(String modelId, Options override) throws IOException {
        Objects.requireNonNull(modelId, "modelId");
        Options o = merge(options, override);
        HfHub h = o == options ? hub : buildHub(o);
        log(o, "[Enterprise] downloading snapshot " + modelId + " @" + o.revision);
        Path snap = h.snapshotDownload(modelId, o.revision, "models", null);
        return loadDir(snap, o);
    }

    /**
     * 从本地路径加载（目录或单文件，六格式自动嗅探）。
     */
    public EnterpriseModel load(Path path) throws IOException {
        return load(path, options);
    }

    /**
     * 从本地路径加载（本次调用覆盖选项）。
     */
    public EnterpriseModel load(Path path, Options override) throws IOException {
        Objects.requireNonNull(path, "path");
        Options o = merge(options, override);
        if (Files.isDirectory(path)) {
            return loadDir(path, o);
        }
        Format fmt = o.forceFormat != null ? o.forceFormat : EnterpriseModelFormat.detectFile(path).format;
        return loadFile(path, fmt, o);
    }

    /** 从本地路径加载（字符串形式）。 */
    public EnterpriseModel load(String path) throws IOException {
        return load(Path.of(path));
    }

    // ------------------------------------------------------------------
    // 单文件
    // ------------------------------------------------------------------

    /**
     * 加载单个模型文件。
     *
     * <p>支持：safetensors（单文件）、pickle（.pt/.pth）、GGUF、TorchScript、ONNX。</p>
     */
    private EnterpriseModel loadFile(Path file, Format fmt, Options o) throws IOException {
        Path dir = file.getParent() != null ? file.getParent() : file.toAbsolutePath().getParent();
        Path configJson = dir != null ? dir.resolve("config.json") : null;
        PretrainedConfig config = null;
        if (configJson != null && Files.isRegularFile(configJson)) {
            try {
                config = PretrainedConfig.fromJson(Files.readString(configJson));
            } catch (Exception e) {
                log(o, "[Enterprise] config.json parse failed: " + e.getMessage());
            }
        }
        FastTokenizer tokenizer = o.loadTokenizer && dir != null ? tryLoadTokenizer(dir, o) : null;

        switch (fmt) {
            case ONNX:
                return loadOnnx(file, file, config, tokenizer, o);
            case TORCHSCRIPT:
            case AOT:
                return loadTorchScript(file, file, config, tokenizer, o);
            case GGUF:
                return loadGguf(file, file, config, tokenizer, o);
            case PICKLE:
                return loadPickle(file, file, config, tokenizer, o);
            case SAFETENSORS:
            default: {
                // 单文件 safetensors：把文件所在目录当成权重来源（支持 index 分片）
                if (dir == null) {
                    throw new IOException("无法定位 safetensors 文件所在目录: " + file);
                }
                return loadSafetensors(dir, file, config, tokenizer, o);
            }
        }
    }

    // ------------------------------------------------------------------
    // 目录（HF 风格）
    // ------------------------------------------------------------------

    private EnterpriseModel loadDir(Path dir, Options o) throws IOException {
        // 目录默认按 safetensors 权重容器处理（HF 标准布局）；
        // 但若目录里明显是 ONNX / TorchScript / GGUF 单一模型，也照样能加载。
        Format fmt = o.forceFormat;
        if (fmt == null) {
            fmt = detectDirFormat(dir);
        }
        Path configJson = dir.resolve("config.json");
        PretrainedConfig config = null;
        if (Files.isRegularFile(configJson)) {
            try {
                config = PretrainedConfig.fromJson(Files.readString(configJson));
            } catch (Exception e) {
                log(o, "[Enterprise] config.json parse failed: " + e.getMessage());
            }
        }

        FastTokenizer tokenizer = null;
        if (o.loadTokenizer) {
            tokenizer = tryLoadTokenizer(dir, o);
        }

        switch (fmt) {
            case ONNX: {
                Path onnx = findFile(dir, ".onnx");
                if (onnx == null) throw new IOException("目录内没有 .onnx 文件: " + dir);
                return loadOnnx(onnx, dir, config, tokenizer, o);
            }
            case TORCHSCRIPT:
            case AOT: {
                Path pt = findFile(dir, ".pt");
                if (pt == null) pt = findFile(dir, ".ptm");
                if (pt == null) throw new IOException("目录内没有 TorchScript/AOT 文件: " + dir);
                return loadTorchScript(pt, dir, config, tokenizer, o);
            }
            case GGUF: {
                Path gguf = findFile(dir, ".gguf");
                if (gguf == null) throw new IOException("目录内没有 .gguf 文件: " + dir);
                return loadGguf(gguf, dir, config, tokenizer, o);
            }
            case PICKLE: {
                Path pth = findFile(dir, ".pth");
                if (pth == null) pth = findFile(dir, ".pt");
                if (pth == null) throw new IOException("目录内没有 .pth/.pt 权重文件: " + dir);
                return loadPickle(pth, dir, config, tokenizer, o);
            }
            case SAFETENSORS:
            default:
                return loadSafetensors(dir, dir, config, tokenizer, o);
        }
    }

    /** 目录格式推断：优先看有没有 ONNX / TorchScript / GGUF，其次 safetensors。 */
    private static Format detectDirFormat(Path dir) throws IOException {
        if (findFile(dir, ".onnx") != null) return Format.ONNX;
        if (findFile(dir, ".gguf") != null) return Format.GGUF;
        if (findFile(dir, ".ptm") != null) return Format.AOT;
        if (!SnapshotFiles.weightFiles(dir).isEmpty()) return Format.SAFETENSORS;
        if (findFile(dir, ".safetensors") != null) return Format.SAFETENSORS;
        if (findFile(dir, ".pth") != null) return Format.PICKLE;
        if (findFile(dir, ".pt") != null) return Format.PICKLE;
        return Format.SAFETENSORS;
    }

    // ------------------------------------------------------------------
    // 各格式加载
    // ------------------------------------------------------------------

    /** safetensors（含分片）+ config.json 复原结构。 */
    private EnterpriseModel loadSafetensors(Path dir, Path reportPath,
                                            PretrainedConfig config,
                                            FastTokenizer tokenizer,
                                            Options o) throws IOException {
        if (config == null) {
            throw new IOException("safetensors 目录缺少 config.json，无法复原模型结构: " + dir);
        }
        Module model = ModelRegistry.create(config);
        model.eval();

        // dtype 转换（config 里的 torch_dtype）—— 必须在权重绑定之前
        org.bytedeco.pytorch.global.torch.ScalarType want = dtypeOf(config.torchDtype());
        if (want != null) {
            SnapshotFiles.toDtype(model, want);
        }

        WeightMap map = ModelRegistry.weightMap(config);
        // dtype 不一致时必须 COPY（ZERO_COPY 不能跨 dtype 重绑）
        boolean dtypeMismatch = want != null;
        WeightLoader.BindMode mode = dtypeMismatch ? WeightLoader.BindMode.COPY : WeightLoader.BindMode.ZERO_COPY;

        WeightLoader.LoadReport report;
        try {
            report = WeightLoader.loadAndBind(model, dir, map, mode,
                    o.strict && !config.tieWordEmbeddings(), o.zeroCopyMmap);
        } catch (IOException e) {
            if (o.strict) throw e;
            report = new WeightLoader.LoadReport(
                    List.of(), List.of("(no weights)"), List.of(), List.of(), 0, 0, mode);
        }
        log(o, "[Enterprise] safetensors bind " + report);

        // tie_word_embeddings 重新绑定
        if (config.tieWordEmbeddings()) {
            retie(model);
        }

        // 量化（bnb）
        boolean quantized = applyQuantization(model, o);

        // 设备迁移（关键：不再默认留在 CPU）
        moveToDevice(model, o);

        GenerationConfig gen = readGenerationConfig(dir, config);
        ChatTemplate template = detectTemplate(dir, config);
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("format", Format.SAFETENSORS.key());
        meta.put("weights", dir.toString());
        meta.put("quantized", quantized);
        meta.put("device", device.name());
        return new EnterpriseModel(Format.SAFETENSORS, reportPath, device, model, null, null,
                tokenizer, config, gen, template, report, meta);
    }

    /** 原生 pickle（torch.save）权重。 */
    private EnterpriseModel loadPickle(Path file, Path reportPath,
                                        PretrainedConfig config,
                                        FastTokenizer tokenizer,
                                        Options o) throws IOException {
        Map<String, Tensor> weights = org.bytedeco.pytorch.data.serialize.ModelWeights.load(file);
        if (weights == null || weights.isEmpty()) {
            throw new IOException("pickle 里没有张量: " + file);
        }
        Module model = buildOrBag(weights, config, o);
        model.eval();
        moveToDevice(model, o);
        GenerationConfig gen = config != null ? readGenerationConfig(reportPath, config) : GenerationConfig.greedy();
        ChatTemplate template = config != null ? detectTemplate(reportPath, config) : ChatTemplate.qwen();
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("format", Format.PICKLE.key());
        meta.put("weights", file.toString());
        meta.put("tensor_count", weights.size());
        meta.put("device", device.name());
        return new EnterpriseModel(Format.PICKLE, reportPath, device, model, null, null,
                tokenizer, config, gen, template, null, meta);
    }

    /** GGUF：同目录有 config.json → 复原结构；否则用 TorchScript 图。 */
    private EnterpriseModel loadGguf(Path file, Path reportPath,
                                      PretrainedConfig config,
                                      FastTokenizer tokenizer,
                                      Options o) throws IOException {
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("format", Format.GGUF.key());
        meta.put("weights", file.toString());
        meta.put("device", device.name());

        if (config != null) {
            Map<String, Tensor> weights = new LinkedHashMap<>();
            try (org.bytedeco.pytorch.data.gguf.GGUFReader reader =
                         new org.bytedeco.pytorch.data.gguf.GGUFReader(file.toFile())) {
                for (String name : reader.tensorInfos().keySet()) {
                    try {
                        weights.put(name, reader.loadTensor(name));
                    } catch (IOException ignored) {
                    }
                }
            }
            Module model = ModelRegistry.create(config);
            model.eval();
            WeightMap map = ModelRegistry.weightMap(config);
            try {
                WeightLoader.bind(model, weights, map, WeightLoader.BindMode.COPY, false);
            } catch (Throwable t) {
                log(o, "[Enterprise] GGUF bind partial: " + t.getMessage());
            }
            moveToDevice(model, o);
            return new EnterpriseModel(Format.GGUF, reportPath, device, model, null, null,
                    tokenizer, config, readGenerationConfig(reportPath, config),
                    detectTemplate(reportPath, config), null, meta);
        }
        // 无 config → TorchScript 构图路径
        JitModule jit = org.bytedeco.pytorch.loader.ModelLoader.loadGgufAsJit(file.toFile());
        jit.eval();
        jit.to(device.device(), /*non_blocking=*/false);
        return new EnterpriseModel(Format.GGUF, reportPath, device, null, jit, null,
                tokenizer, null, GenerationConfig.greedy(), ChatTemplate.qwen(), null, meta);
    }

    /** TorchScript / AOT。 */
    private EnterpriseModel loadTorchScript(Path file, Path reportPath,
                                            PretrainedConfig config,
                                            FastTokenizer tokenizer,
                                            Options o) throws IOException {
        JitModule jit = org.bytedeco.pytorch.loader.ModelLoader.loadJit(file.toFile(), device.name());
        jit.eval();
        try {
            jit.to(device.device(), /*non_blocking=*/false);
        } catch (Throwable ignored) {
        }
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("format", Format.TORCHSCRIPT.key());
        meta.put("weights", file.toString());
        meta.put("device", device.name());
        GenerationConfig gen = config != null ? readGenerationConfig(reportPath, config) : GenerationConfig.greedy();
        ChatTemplate template = config != null ? detectTemplate(reportPath, config) : ChatTemplate.qwen();
        return new EnterpriseModel(Format.TORCHSCRIPT, reportPath, device, null, jit, null,
                tokenizer, config, gen, template, null, meta);
    }

    /** ONNX：按设备选执行提供程序（CUDA / CoreML / CPU）。 */
    private EnterpriseModel loadOnnx(Path file, Path reportPath,
                                     PretrainedConfig config,
                                     FastTokenizer tokenizer,
                                     Options o) throws IOException {
        ONNXOptions onnxOptions = new ONNXOptions()
                .graphOptimizationLevel(ONNXOptions.GraphOptimizationLevel.ALL_OPT)
                .parallelExecution(true);
        String ep = o.onnxExecutionProvider;
        if (ep == null || ep.isBlank()) {
            switch (device.resolvedKind()) {
                case CUDA:
                    ep = "CUDAExecutionProvider";
                    onnxOptions.useCUDA();
                    break;
                case MPS:
                    ep = "CoreMLExecutionProvider";
                    onnxOptions.addProvider(ep);
                    break;
                default:
                    ep = "CPUExecutionProvider";
                    onnxOptions.useCPU();
                    break;
            }
        } else {
            onnxOptions.providers(java.util.List.of(ep));
        }
        log(o, "[Enterprise] ONNX provider=" + ep);
        ONNXSession session = ONNXSession.load(file, onnxOptions);
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("format", Format.ONNX.key());
        meta.put("weights", file.toString());
        meta.put("onnx_provider", ep);
        meta.put("device", device.name());
        GenerationConfig gen = config != null ? readGenerationConfig(reportPath, config) : GenerationConfig.greedy();
        ChatTemplate template = config != null ? detectTemplate(reportPath, config) : ChatTemplate.qwen();
        return new EnterpriseModel(Format.ONNX, reportPath, device, null, null, session,
                tokenizer, config, gen, template, null, meta);
    }

    // ------------------------------------------------------------------
    // 工具
    // ------------------------------------------------------------------

    /** 权重容器 → 结构（有 config 用 registry，没有则用「权重袋」）。 */
    private static Module buildOrBag(Map<String, Tensor> weights, PretrainedConfig config, Options o)
            throws IOException {
        if (config != null) {
            Module model = ModelRegistry.create(config);
            try {
                WeightLoader.bind(model, weights, ModelRegistry.weightMap(config),
                        WeightLoader.BindMode.COPY, false);
            } catch (Throwable t) {
                log(o, "[Enterprise] bind partial: " + t.getMessage());
            }
            return model;
        }
        return new org.bytedeco.pytorch.data.serialize.WeightBagModule(weights, false, false);
    }

    /** 设备迁移：把 module 搬到目标设备（CUDA/MPS 优先）。 */
    private void moveToDevice(Module model, Options o) {
        if (model == null) return;
        if (device.isCpu()) {
            // CPU：仍显式调用 to()，确保从 GPU 搬回来
            try {
                model.to(device.device(), /*non_blocking=*/false);
            } catch (Throwable ignored) {
            }
            return;
        }
        long t0 = System.currentTimeMillis();
        model.to(device.device(), /*non_blocking=*/false);
        log(o, "[Enterprise] model moved to " + device.name()
                + " in " + (System.currentTimeMillis() - t0) + " ms");
    }

    /** 应用 bnb 量化，返回是否成功。 */
    private boolean applyQuantization(Module model, Options o) {
        BitsAndBytesConfig bnb = o.quantizationConfig;
        if (bnb == null || !bnb.isQuantized() || model == null) return false;
        try {
            BitsAndBytes.prepareModelForKbitTraining(model);
            Map<String, org.bytedeco.pytorch.nn.modules.LinearImpl> linears =
                    AutoModelForCausalLM.collectQuantizableLinears(model);
            if (!linears.isEmpty()) {
                BitsAndBytes.prepareForQLoRA(linears, bnb);
            }
            log(o, "[Enterprise] quantization applied: " + bnb);
            return true;
        } catch (Throwable t) {
            log(o, "[Enterprise] quantization skipped: " + t.getMessage());
            return false;
        }
    }

    /** tie_word_embeddings 重新绑定。 */
    private static void retie(Module model) {
        try {
            if (model instanceof org.bytedeco.pytorch.llm.transformers.CausalLM c) {
                c.retieWordEmbeddings();
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM m) {
                m.retieWordEmbeddings();
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m) {
                m.retieWordEmbeddings();
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM m) {
                m.retieWordEmbeddings();
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM m) {
                m.retieWordEmbeddings();
            }
        } catch (Throwable ignored) {
        }
    }

    /** 读 generation_config.json（缺省用 config 兜底）。 */
    private static GenerationConfig readGenerationConfig(Path dir, PretrainedConfig config) {
        Path p = dir.resolve("generation_config.json");
        if (Files.isRegularFile(p)) {
            try {
                return GenerationConfig.fromFile(p);
            } catch (Exception ignored) {
            }
        }
        GenerationConfig.Builder b = GenerationConfig.builder().maxNewTokens(64);
        if (config != null && config.eosTokenId() > 0) b.eosTokenId(config.eosTokenId());
        return b.build();
    }

    /** 检测 chat template。 */
    private static ChatTemplate detectTemplate(Path dir, PretrainedConfig config) {
        try {
            return ChatTemplate.detect(dir, config);
        } catch (Throwable ignored) {
            return config != null ? ChatTemplate.forModelType(config.modelType()) : ChatTemplate.qwen();
        }
    }

    /** 读 tokenizer（失败返回 null，不阻断模型加载）。 */
    private static FastTokenizer tryLoadTokenizer(Path dir, Options o) {
        try {
            return DirectoryTokenizerLoader.load(dir);
        } catch (Throwable t) {
            log(o, "[Enterprise] tokenizer unavailable: " + t.getMessage());
            return null;
        }
    }

    private static org.bytedeco.pytorch.global.torch.ScalarType dtypeOf(String s) {
        if (s == null || s.isEmpty()) return null;
        switch (s.toLowerCase(java.util.Locale.ROOT)) {
            case "bfloat16": case "bf16": return org.bytedeco.pytorch.global.torch.ScalarType.BFloat16;
            case "float16": case "fp16": case "half": return org.bytedeco.pytorch.global.torch.ScalarType.Half;
            case "float32": case "float": return org.bytedeco.pytorch.global.torch.ScalarType.Float;
            case "float64": case "double": return org.bytedeco.pytorch.global.torch.ScalarType.Double;
            default: return null;
        }
    }

    private static Path findFile(Path dir, String suffix) throws IOException {
        if (!Files.isDirectory(dir)) return null;
        try (java.util.stream.Stream<Path> s = Files.list(dir)) {
            return s.filter(p -> p.getFileName().toString().toLowerCase(java.util.Locale.ROOT)
                            .endsWith(suffix))
                    .sorted()
                    .findFirst()
                    .orElse(null);
        }
    }

    private static Options merge(Options base, Options override) {
        if (override == null) return base;
        Options o = new Options();
        o.device = override.device != null ? override.device : base.device;
        o.forceFormat = override.forceFormat != null ? override.forceFormat : base.forceFormat;
        o.strict = override.strict || base.strict;
        o.zeroCopyMmap = override.zeroCopyMmap && base.zeroCopyMmap;
        o.loadTokenizer = override.loadTokenizer && base.loadTokenizer;
        o.quantizationConfig = override.quantizationConfig != null
                ? override.quantizationConfig : base.quantizationConfig;
        o.revision = override.revision != null ? override.revision : base.revision;
        o.token = override.token != null ? override.token : base.token;
        o.cacheDir = override.cacheDir != null ? override.cacheDir : base.cacheDir;
        o.offline = override.offline || base.offline;
        o.loadOnCpuThenMove = override.loadOnCpuThenMove && base.loadOnCpuThenMove;
        o.onnxExecutionProvider = override.onnxExecutionProvider != null
                ? override.onnxExecutionProvider : base.onnxExecutionProvider;
        o.logger = override.logger != null ? override.logger : base.logger;
        return o;
    }

    private static void log(Options o, String msg) {
        if (o != null && o.logger != null) o.logger.accept(msg);
        else System.out.println(msg);
    }

    /** 探测摘要（诊断用）。 */
    public String probe() {
        return "[EnterprisePipeline] device=" + device.name()
                + " source=" + device.source()
                + " " + EnterpriseDevice.probe();
    }

    /** 列出全部支持的格式（供运维自检）。 */
    public static List<String> supportedFormats() {
        List<String> out = new ArrayList<>();
        for (Format f : Format.values()) out.add(f.key());
        return out;
    }
}
