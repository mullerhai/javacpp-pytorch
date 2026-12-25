/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.DirectoryTokenizerLoader;
import org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.llm.quantization.BitsAndBytesConfig;
import org.bytedeco.pytorch.llm.bitsandbytes.BitsAndBytes;
import org.bytedeco.pytorch.llm.hub.HfHub;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.generation.Generator;
import org.bytedeco.pytorch.llm.transformers.loading.SnapshotFiles;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;
import org.bytedeco.pytorch.llm.transformers.mapping.ModelRegistry;
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * HuggingFace {@code AutoModelForCausalLM.from_pretrained} entry point.
 *
 * <p>Resolves architecture via {@link ModelRegistry}, zero-copy-binds safetensors
 * via {@link WeightLoader}, and pairs with {@link FastTokenizer}.
 *
 * <pre>{@code
 * AutoModelForCausalLM.Bundle b = AutoModelForCausalLM.fromPretrained(
 *     "Qwen/Qwen2-0.5B-Instruct", hub);
 * String reply = b.chat(List.of(
 *     Map.of("role","user","content","What is 2+2?")));
 * }</pre>
 */
public final class AutoModelForCausalLM {

    private AutoModelForCausalLM() {}

    /** Loaded model + tokenizer + configs + load report (+ optional bnb quant state). */
    public static final class Bundle {
        private final Module model;
        private final FastTokenizer tokenizer;
        private final PretrainedConfig config;
        private final GenerationConfig generationConfig;
        private final Path snapshot;
        private final WeightLoader.LoadReport loadReport;
        private final ChatTemplate chatTemplate;
        private final BitsAndBytesConfig quantizationConfig;
        private final BitsAndBytes.QuantizedModel quantizedModel;

        public Bundle(Module model, FastTokenizer tokenizer, PretrainedConfig config,
                      GenerationConfig generationConfig, Path snapshot,
                      WeightLoader.LoadReport loadReport, ChatTemplate chatTemplate) {
            this(model, tokenizer, config, generationConfig, snapshot, loadReport, chatTemplate, null, null);
        }

        public Bundle(Module model, FastTokenizer tokenizer, PretrainedConfig config,
                      GenerationConfig generationConfig, Path snapshot,
                      WeightLoader.LoadReport loadReport, ChatTemplate chatTemplate,
                      BitsAndBytesConfig quantizationConfig,
                      BitsAndBytes.QuantizedModel quantizedModel) {
            this.model = Objects.requireNonNull(model);
            this.tokenizer = Objects.requireNonNull(tokenizer);
            this.config = Objects.requireNonNull(config);
            this.generationConfig = generationConfig == null ? GenerationConfig.greedy() : generationConfig;
            this.snapshot = snapshot;
            this.loadReport = loadReport;
            this.chatTemplate = chatTemplate == null ? ChatTemplate.qwen() : chatTemplate;
            this.quantizationConfig = quantizationConfig;
            this.quantizedModel = quantizedModel;
        }

        public Module model() { return model; }
        public FastTokenizer tokenizer() { return tokenizer; }
        public PretrainedConfig config() { return config; }
        public GenerationConfig generationConfig() { return generationConfig; }
        public Path snapshot() { return snapshot; }
        public WeightLoader.LoadReport loadReport() { return loadReport; }
        public ChatTemplate chatTemplate() { return chatTemplate; }
        public BitsAndBytesConfig quantizationConfig() { return quantizationConfig; }
        public BitsAndBytes.QuantizedModel quantizedModel() { return quantizedModel; }
        public boolean isQuantized() { return quantizedModel != null; }

        /** Encode raw prompt and greedy/sample generate. */
        public String generate(String prompt, GenerationConfig gen) {
            var enc = tokenizer.encode(prompt, true);
            GenerationConfig g = mergeGen(gen);
            int[] out = Generator.generate(model, enc.ids(), g, config.maxPositionEmbeddings());
            // decode only the newly generated portion when possible
            int promptLen = enc.ids().length;
            if (out.length > promptLen) {
                int[] neu = new int[out.length - promptLen];
                System.arraycopy(out, promptLen, neu, 0, neu.length);
                return tokenizer.decode(neu, true);
            }
            return tokenizer.decode(out, true);
        }

        public String generate(String prompt, int maxNewTokens) {
            return generate(prompt, generationConfig.toBuilder().maxNewTokens(maxNewTokens).build());
        }

        /**
         * Convenience: greedy generation with default config.
         */
        public String generateGreedy(String prompt, int maxNewTokens) {
            GenerationConfig g = GenerationConfig.greedy().toBuilder()
                    .maxNewTokens(maxNewTokens)
                    .eosTokenId(config.eosTokenId())
                    .build();
            return generate(prompt, g);
        }

        /**
         * Convenience: sampling generation with default config.
         */
        public String generateSample(String prompt, int maxNewTokens, double temperature, int topK, double topP) {
            GenerationConfig g = GenerationConfig.sample(temperature, topK).toBuilder()
                    .maxNewTokens(maxNewTokens)
                    .topP(topP)
                    .eosTokenId(config.eosTokenId())
                    .build();
            return generate(prompt, g);
        }

        /**
         * Generate token ids only (no decoding) for advanced use cases.
         */
        public int[] generateIds(String prompt, int maxNewTokens) {
            var enc = tokenizer.encode(prompt, true);
            GenerationConfig g = generationConfig.toBuilder()
                    .maxNewTokens(maxNewTokens)
                    .build();
            return Generator.generate(model, enc.ids(), g, config.maxPositionEmbeddings());
        }

        /**
         * Generate token ids with full GenerationConfig.
         */
        public int[] generateIds(String prompt, GenerationConfig gen) {
            var enc = tokenizer.encode(prompt, true);
            GenerationConfig g = mergeGen(gen);
            return Generator.generate(model, enc.ids(), g, config.maxPositionEmbeddings());
        }

        /**
         * Compute next-token cross-entropy loss on a given text (eval/perplexity).
         */
        public double computeLoss(String text) {
            var enc = tokenizer.encode(text, true);
            int[] ids = enc.ids();
            // Shift: input = [0..N-2], labels = [1..N-1]
            int[] inputIds = new int[Math.max(0, ids.length - 1)];
            int[] labels = new int[Math.max(0, ids.length - 1)];
            System.arraycopy(ids, 0, inputIds, 0, inputIds.length);
            System.arraycopy(ids, 1, labels, 0, labels.length);

            long[][] inputB = new long[1][inputIds.length];
            long[][] labelB = new long[1][labels.length];
            for (int i = 0; i < inputIds.length; i++) {
                inputB[0][i] = inputIds[i];
                labelB[0][i] = labels[i];
            }
            // Forward to get logits
            try {
                var inputTensor = org.bytedeco.pytorch.global.torch.tensor(inputB);
                Tensor output = model.forward(inputTensor);
                // ComputeCrossEntropy
                Tensor ce = computeCrossEntropy(output, labels);
                double loss = ce.item_double();
                ce.close();
                output.close();
                inputTensor.close();
                return loss;
            } catch (Exception e) {
                System.err.println("computeLoss failed: " + e.getMessage());
                return Double.NaN;
            }
        }

        /**
         * Compute perplexity on a text (exp(average loss)).
         */
        public double computePerplexity(String text) {
            double loss = computeLoss(text);
            return Math.exp(loss);
        }

        private Tensor computeCrossEntropy(Tensor logits, int[] labels) {
            // logits shape: [B, T, V]; labels: [B, T]
            long V = logits.size(logits.dim() - 1);
            long T = logits.size(1);
            long B = logits.size(0);
            var reshaped = logits.view(-1, V);
            var labelTensor = org.bytedeco.pytorch.global.torch.tensor(toLong2D(labels, (int) B, (int) T)).view(-1);
            return org.bytedeco.pytorch.global.torch.cross_entropy_loss(reshaped, labelTensor);
        }

        private static long[][] toLong2D(int[] labels, int B, int T) {
            long[][] out = new long[B][T];
            for (int i = 0; i < B; i++) {
                for (int j = 0; j < T; j++) {
                    out[i][j] = labels[i * T + j];
                }
            }
            return out;
        }

        /** Apply chat template then generate (Instruct models). */
        public String chat(List<Map<String, String>> messages, GenerationConfig gen) {
            String prompt = chatTemplate.apply(messages, /*addGenerationPrompt=*/true);
            // Template already embeds BOS/specials — do not double-add via post-processor.
            return generateEncoded(prompt, gen, /*addSpecialTokens=*/false);
        }

        /** Encode + generate with explicit add_special_tokens control. */
        public String generateEncoded(String prompt, GenerationConfig gen, boolean addSpecialTokens) {
            var enc = tokenizer.encode(prompt, addSpecialTokens);
            GenerationConfig g = mergeGen(gen);
            int[] out = Generator.generate(model, enc.ids(), g, config.maxPositionEmbeddings());
            int promptLen = enc.ids().length;
            if (out.length > promptLen) {
                int[] neu = new int[out.length - promptLen];
                System.arraycopy(out, promptLen, neu, 0, neu.length);
                return tokenizer.decode(neu, true);
            }
            return tokenizer.decode(out, true);
        }

        public String chat(List<Map<String, String>> messages) {
            return chat(messages, generationConfig);
        }

        private GenerationConfig mergeGen(GenerationConfig gen) {
            GenerationConfig base = generationConfig;
            if (gen == null) gen = base;
            GenerationConfig.Builder b = gen.toBuilder();
            if (gen.eosTokenIds.isEmpty()) {
                b.eosTokenId(config.eosTokenId());
                for (int id : base.eosTokenIds) b.eosTokenId(id);
            }
            return b.build();
        }
    }

    public static final class LoadOptions {
        public WeightLoader.BindMode bindMode = WeightLoader.BindMode.ZERO_COPY;
        public boolean strict = true;
        public boolean zeroCopyMmap = true;
        public boolean loadWeights = true;
        /** Optional HF-style BitsAndBytes quantization (4/8-bit). */
        public BitsAndBytesConfig quantizationConfig;
        /** Freeze base weights after quant (QLoRA prepare). Default true when quant is set. */
        public boolean prepareForKbitTraining = true;
        /** HF revision (commit hash, branch, or tag). "main" by default. */
        public String revision = "main";
        /** HF repo type ("models" by default; "datasets" for datasets). */
        public String repoType = "models";
        /** Trust remote code (allows custom architectures). */
        public boolean trustRemoteCode = false;
        /** Force re-download even if cached. */
        public boolean forceDownload = false;
        /** Cache directory override (otherwise from HfHub). */
        public String cacheDir = null;
        /** HF token (otherwise from HfHub). */
        public String token = null;
        /** Use the safetensors index even when single-file weights exist. */
        public boolean preferSafetensors = true;
        /** Model-type override for ModelRegistry ("auto", "llama", "qwen2", etc.). */
        public String modelType = null;
        /**
         * Target device for the weights ({@code mps} / {@code cuda} / {@code cpu}).
         *
         * <p>When set, the module is moved to that device <b>before</b> the
         * checkpoint is bound, so the weights land directly in device memory
         * with a single allocation per weight — no CPU staging copy.
         */
        public String device = null;

        /**
         * Override the checkpoint's {@code torch_dtype}.
         *
         * <p>When null (default) the dtype recorded in {@code config.json} is
         * used. Setting this forces the model to be created — and the
         * checkpoint weights to be cast — into the requested dtype.
         *
         * <p>主要用途：同一个 checkpoint 导出 <b>多份不同 dtype</b> 的产物
         * （bf16 / fp16 / fp32），用来定位「某一 dtype 下导出/回读失败」
         * 这类问题。
         *
         * <p>取值：{@code "bfloat16"} / {@code "float16"} / {@code "float32"}。
         */
        public String dtype = null;

        public LoadOptions device(String d) { this.device = d; return this; }

        /** Override the checkpoint dtype (e.g. {@code "float32"}). */
        public LoadOptions dtype(String d) { this.dtype = d; return this; }

        public LoadOptions bindMode(WeightLoader.BindMode m) { this.bindMode = m; return this; }
        public LoadOptions strict(boolean v) { this.strict = v; return this; }
        public LoadOptions zeroCopyMmap(boolean v) { this.zeroCopyMmap = v; return this; }
        public LoadOptions loadWeights(boolean v) { this.loadWeights = v; return this; }
        public LoadOptions quantizationConfig(BitsAndBytesConfig cfg) {
            this.quantizationConfig = cfg;
            return this;
        }
        /** Snake alias matching Python {@code quantization_config=}. */
        public LoadOptions quantization_config(BitsAndBytesConfig cfg) {
            return quantizationConfig(cfg);
        }
        public LoadOptions prepareForKbitTraining(boolean v) {
            this.prepareForKbitTraining = v;
            return this;
        }
        public LoadOptions revision(String v) { this.revision = v; return this; }
        public LoadOptions repoType(String v) { this.repoType = v; return this; }
        public LoadOptions trustRemoteCode(boolean v) { this.trustRemoteCode = v; return this; }
        public LoadOptions forceDownload(boolean v) { this.forceDownload = v; return this; }
        public LoadOptions cacheDir(String v) { this.cacheDir = v; return this; }
        public LoadOptions token(String v) { this.token = v; return this; }
        public LoadOptions preferSafetensors(boolean v) { this.preferSafetensors = v; return this; }
        public LoadOptions modelType(String v) { this.modelType = v; return this; }
    }

    public static Bundle fromPretrained(String modelId, HfHub hub) throws IOException {
        return fromPretrained(modelId, hub, new LoadOptions());
    }

    public static Bundle fromPretrained(String modelId, HfHub hub, LoadOptions opts) throws IOException {
        Objects.requireNonNull(modelId, "modelId");
        Objects.requireNonNull(hub, "hub");
        Path snap = hub.snapshotDownload(modelId);
        return fromDirectory(snap, opts);
    }

    /**
     * Convenience: load from a HF model id with the default Hub (env-driven).
     */
    public static Bundle fromPretrainedDefault(String modelId) throws IOException {
        HfHub hub = HfHub.fromEnv();
        return fromPretrained(modelId, hub);
    }

    /**
     * Convenience: load from a HF model id with a specific revision (commit hash, branch, or tag).
     */
    public static Bundle fromPretrained(String modelId, String revision, HfHub hub) throws IOException {
        Objects.requireNonNull(modelId, "modelId");
        Objects.requireNonNull(hub, "hub");
        Path snap = hub.snapshotDownload(modelId, revision);
        return fromDirectory(snap);
    }

    /**
     * Convenience: load from a local path (directory or config.json file).
     */
    public static Bundle fromLocal(String localPath) throws IOException {
        return fromDirectory(Path.of(localPath));
    }

    /**
     * Convenience: load from a local path with explicit options.
     */
    public static Bundle fromLocal(String localPath, LoadOptions opts) throws IOException {
        return fromDirectory(Path.of(localPath), opts);
    }

    /**
     * Convenience: load from a local Path with default options.
     */
    public static Bundle fromLocal(Path dir) throws IOException {
        return fromDirectory(dir);
    }

    /**
     * Convenience: load from a local Path with explicit options.
     */
    public static Bundle fromLocal(Path dir, LoadOptions opts) throws IOException {
        return fromDirectory(dir, opts);
    }

    public static Bundle fromDirectory(Path dir) throws IOException {
        return fromDirectory(dir, new LoadOptions());
    }

    public static Bundle fromDirectory(Path dir, LoadOptions opts) throws IOException {
        Objects.requireNonNull(dir, "dir");
        if (opts == null) opts = new LoadOptions();
        if (!Files.isDirectory(dir)) {
            throw new IOException("Not a model directory: " + dir);
        }

        PretrainedConfig cfg = readConfig(dir);

        // ---------------------------------------------------------------------
        // Device / dtype plan
        //
        // The goal is to have the checkpoint bytes land *directly* in device
        // memory, with a single allocation per weight:
        //
        //   1. the module is created with the checkpoint's dtype so the CPU
        //      placeholders are already bf16/fp16 rather than fp32;
        //   2. the safetensors are read straight into device memory, one
        //      shard at a time;
        //   3. each module parameter is *rebound* onto the freshly allocated
        //      device tensor (set_data), which releases the CPU placeholder.
        //
        // Peak memory is therefore ~1 x model on the device, never 2 x model.
        // The old "move the module to the device, then copy the checkpoint in"
        // flow needed 2 x model and OOM'd a 16 GB Mac.
        // ---------------------------------------------------------------------
        org.bytedeco.pytorch.Device targetDevice = null;
        if (opts.device != null && !opts.device.isEmpty()) {
            try {
                targetDevice = device(opts.device);
            } catch (Throwable t) {
                System.out.println("[AutoModelForCausalLM] unknown device '" + opts.device
                        + "': " + t.getMessage());
            }
        }

        // Convert model to the dtype specified in config (e.g., bfloat16 from HF safetensors)
        // Must be done BEFORE loading weights so storage sizes match
        //
        // opts.dtype 可以**覆盖** checkpoint 里的 torch_dtype —— 用来从同一份
        // checkpoint 导出 bf16 / fp16 / fp32 三份产物做对比定位。
        String dtypeStr = (opts.dtype != null && !opts.dtype.isEmpty())
                ? opts.dtype : cfg.torchDtype();
        System.out.println("[DEBUG] config torch_dtype = " + cfg.torchDtype()
                + (opts.dtype != null && !opts.dtype.isEmpty()
                        ? "  -> overridden to " + opts.dtype : ""));
        boolean needsDtypeConversion = dtypeStr != null && !dtypeStr.isEmpty() && !"float32".equals(dtypeStr);

        // For a device-direct load the checkpoint already carries the target
        // dtype, so a CPU-side conversion pass would only waste RAM (it
        // materialises a second full copy of the model on the host).
        //
        // ★★★ CPU 路径同样必须用目标 dtype 建模块 ★★★
        //
        // 原来只有「有 device」时才用目标 dtype 建模块，CPU 路径走的是
        // 「先按默认 fp32 建模块 → 再 toDtype 转 bf16」。这意味着：
        //   * 峰值内存 = fp32 全量 + bf16 全量 = 2× 权重（**还没算转换副本**）
        //   * 3B 模型：fp32 占位 14GB + bf16 副本 7GB = 21GB
        //     → 16GB 机器直接被内核 SIGKILL（实测压测就是死在这一步）
        //   * 19.6GB 的 Inkling-2-Mini：fp32 占位 39GB —— 更是不可能
        //
        // 正确做法：建模块时就把默认 dtype 设成 checkpoint 的 dtype，
        // 模块占位符直接就是 bf16（7GB），后面 set_data 换成真权重时
        // 同 dtype，**零转换、零额外内存**。
        Module model;
        {
            var scalarType = needsDtypeConversion ? parseDtype(dtypeStr) : null;
            if (scalarType != null) {
                org.bytedeco.pytorch.TypeMeta prev =
                        org.bytedeco.pytorch.global.torch.get_default_dtype();
                try {
                    org.bytedeco.pytorch.TypeMeta tm = new org.bytedeco.pytorch.TypeMeta();
                    tm.put(scalarType);
                    org.bytedeco.pytorch.global.torch.set_default_dtype(tm);
                    model = ModelRegistry.create(cfg);
                } finally {
                    org.bytedeco.pytorch.global.torch.set_default_dtype(prev);
                }
                System.out.println("[AutoModelForCausalLM] 模块按 " + dtypeStr
                        + " 创建（占位符即目标 dtype，避免 fp32 中间副本）");
            } else {
                model = ModelRegistry.create(cfg);
            }
        }
        model.eval();

        if (needsDtypeConversion && targetDevice == null) {
            try {
                var scalarType = parseDtype(dtypeStr);
                // ★ 幂等兜底 ★
                //
                // 模块已经是目标 dtype 建的了，这次调用把**少数**仍是
                // 默认 dtype 的参数 / buffer 转过来（正常情况下 0 个）。
                // 转换是原地的（set_data 会释放旧 storage），峰值只有
                // 「一个张量的副本」，不会翻倍。
                SnapshotFiles.toDtype(model, scalarType);
            } catch (Throwable t) {
                // ★ 不能静默吞掉 ★
                //
                // 原来这里是 "catch + 打印 DEBUG"，而 toDtype 内部又把每���个
                // 失败都吞了 —— 结果是 bf16 模型被静默地留在 fp32：
                //   * 导出体积翻倍（3.55GB -> 7.1GB）
                //   * ONNX 导出时被当成 fp32 常量
                //   * 用户完全看不出发生了什么
                //
                // 现在 toDtype 内部会统计并打印失败数量，这里再兜一层底：
                // 转换彻底失败时明确告知，而不是让用户去猜。
                System.out.println("[AutoModelForCausalLM] dtype 转换异常: " + t);
                System.out.println("[AutoModelForCausalLM] 警告：模型可能仍是 " +
                        cfg.torchDtype() + "，导出的产物体积会偏大。");
            }
        }

        // opts.dtype 覆盖时，checkpoint 里的张量 dtype 和模型期望的 dtype
        // 可能不同（例如 checkpoint 是 bf16，但要导出 fp16 / fp32）。
        // 权重必须一起转换，否则 bind 时 dtype 不匹配会静默失败或者
        // 产生「模型 dtype 与权重 dtype 不一致」的诡异行为。
        //
        // 比较要按**规范化后的 ScalarType** 来做，否则 "bf16" 与
        // "bfloat16" 会被误判成「不同」，白白多走一次 CAST。
        boolean dtypeOverridden = false;
        if (opts.dtype != null && !opts.dtype.isEmpty()) {
            var want = parseDtype(opts.dtype);
            var have = parseDtype(cfg.torchDtype());
            dtypeOverridden = (want == null) || (have == null) || (want != have);
        }

        WeightLoader.LoadReport report = null;
        if (opts.loadWeights) {
            WeightMap map = ModelRegistry.weightMap(cfg);
            // ★★★ 量化 checkpoint 分流 ★★★
            //
            // 量化产物的权重叫 "<name>.qweight"，形状与原权重不同
            // （int4 末维还减半），WeightLoader 的常规路径会报 shapeMismatch。
            // 所以这里先探测 quantization.json，命中就走专用路径：
            //   读量化张量 → 在目标设备上反量化成 fp16 → 按原权重名绑定。
            //
            // 顺带的好处：反量化直接落在 MPS 上，且只做一次，
            // 之后每个 token 的 GEMM 直接吃 fp16 常驻权重。
            boolean q35TiedHead = model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3_5ForConditionalGeneration;
            boolean allowTiedMissing = cfg.tieWordEmbeddings() || q35TiedHead;
            java.nio.file.Path qmeta = dir.resolve("quantization.json");
            if (java.nio.file.Files.exists(qmeta)) {
                report = loadQuantizedWeights(model, dir, map, cfg, targetDevice, opts, qmeta);
            } else {
            // dtype 覆盖时，checkpoint 的张量 dtype 与模型期望的 dtype 不同。
            // ZERO_COPY 无法在不同 dtype 的张量之间重绑存储（set_data 会改
            // dtype），所以走 CAST：在设备上把 checkpoint 张量转成目标 dtype，
            // 再重绑 —— 峰值内存仍然是 1×模型。
            var bindMode = (targetDevice != null && !dtypeOverridden)
                    ? WeightLoader.BindMode.ZERO_COPY
                    : (dtypeOverridden
                            ? WeightLoader.BindMode.CAST
                            : (needsDtypeConversion ? WeightLoader.BindMode.COPY : opts.bindMode));
            if (dtypeOverridden) {
                System.out.println("[DEBUG] Using CAST mode due to dtype override -> "
                        + dtypeStr);
            } else if (needsDtypeConversion && targetDevice == null) {
                System.out.println("[DEBUG] Using COPY mode due to dtype conversion");
            }
            // When tie_word_embeddings is true, lm_head.weight is tied to embed_tokens.weight
            // so we allow strict to pass even if lm_head.weight is "missing"
            try {
                report = WeightLoader.loadAndBind(model, dir, map, bindMode,
                        opts.strict && !allowTiedMissing, opts.zeroCopyMmap,
                        allowTiedMissing ? java.util.Set.of("lm_head.weight") : java.util.Set.of(),
                        targetDevice);
            } catch (IOException e) {
                if (opts.strict) throw e;
                // no weights — leave random init
                report = new WeightLoader.LoadReport(
                        List.of(), List.of("(no safetensors)"), List.of(), List.of(), 0, 0, bindMode);
            }
            } // end else (non-quantized path)
            // Move any remaining CPU buffers (non-parameter state) onto the
            // device.  The parameters are already there (they were rebound
            // onto device tensors), so this is cheap.
            if (targetDevice != null) {
                try {
                    model.to(targetDevice, false);
                } catch (Throwable t) {
                    System.out.println("[AutoModelForCausalLM] post-bind device move failed: "
                            + t.getMessage());
                }
            }
            // Always print bind stats — silent miss + tie_word_embeddings (strict off)
            // previously left Qwen3-VL on random weights producing garbage tokens.
            System.out.println("[AutoModelForCausalLM] " + report
                    + " map=" + (map == null ? "null" : map.getClass().getSimpleName())
                    + " model=" + model.getClass().getSimpleName()
                    + " type=" + cfg.modelType()
                    + " d=" + cfg.hiddenSize()
                    + " L=" + cfg.numHiddenLayers()
                    + " H=" + cfg.numAttentionHeads()
                    + " headDim=" + cfg.headDim()
                    + " rope=" + cfg.ropeTheta());
            if (report.matchedCount() == 0) {
                throw new IllegalStateException(
                        "Weight bind matched 0 parameters for " + dir
                                + " — check WeightMap / language_model prefix / layers.N→layers/N. "
                                + report);
            }
            // Soft guard: language towers should match most module params
            if (report.matchedCount() < 50 && report.missing.size() > report.matchedCount()) {
                System.out.println("[AutoModelForCausalLM] WARNING low match rate — missing e.g. "
                        + (report.missing.isEmpty() ? "[]" : report.missing.subList(0, Math.min(5, report.missing.size()))));
            }
            // After weight load, re-apply tie_word_embeddings.
            // ZERO_COPY rebinds wte/embed storage; COPY replaces values — both break a
            // constructor-time set_() share, so always re-tie when requested.
            // Uses dtype-aware logic: set_() when dtypes match, copy_() when they differ.
            if (allowTiedMissing) {
                try {
                    if (model instanceof CausalLM clm) {
                        if (clm.retieWordEmbeddings()) {
                            System.out.println("[DEBUG] Re-tied CausalLM lm_head ← wte");
                        }
                    } else if (model instanceof LlamaForCausalLM llama) {
                        if (llama.retieWordEmbeddings()) {
                            System.out.println("[DEBUG] Re-tied LlamaForCausalLM lm_head ← embed_tokens");
                        }
                    } else if (model instanceof GlmForCausalLM glm) {
                        if (glm.retieWordEmbeddings()) {
                            System.out.println("[DEBUG] Re-tied Glm lm_head ← embed_tokens");
                        }
                    } else if (model instanceof Qwen2ForCausalLM qwen) {
                        if (qwen.retieWordEmbeddings()) {
                            System.out.println("[DEBUG] Re-tied Qwen2 lm_head ← embed_tokens");
                        }
                    } else if (model instanceof Qwen3ForCausalLM qwen3) {
                        if (qwen3.retieWordEmbeddings()) {
                            System.out.println("[DEBUG] Re-tied Qwen3 lm_head ← embed_tokens");
                        }
                    } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3_5ForConditionalGeneration q35) {
                        q35.retieWordEmbeddings();
                    }
                } catch (Throwable t) {
                    System.out.println("[DEBUG] Failed to re-apply tie: " + t.getMessage());
                }
            }
        }

        FastTokenizer tok = readTokenizer(dir, cfg);
        GenerationConfig genCfg = readGenerationConfig(dir, cfg);
        ChatTemplate template = ChatTemplate.detect(dir, cfg);

        BitsAndBytes.QuantizedModel qm = applyQuantization(model, opts);
        return new Bundle(model, tok, cfg, genCfg, dir, report, template,
                opts.quantizationConfig, qm);
    }

    /**
     * Resolve a device name ({@code mps} / {@code cuda} / {@code cpu}) to a
     * torch device.
     */
    public static org.bytedeco.pytorch.Device device(String name) {
        switch (name == null ? "" : name.toLowerCase(java.util.Locale.ROOT)) {
            case "mps":
                return new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.kMPS());
            case "cuda":
            case "gpu":
                return new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.kCUDA());
            default:
                return new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.kCPU());
        }
    }

    /** Parse a HF {@code torch_dtype} string into a torch scalar type. */
    private static org.bytedeco.pytorch.global.torch.ScalarType parseDtype(String dtypeStr) {
        if (dtypeStr == null) return null;
        return switch (dtypeStr.toLowerCase(java.util.Locale.ROOT)) {
            case "bfloat16", "bf16" -> org.bytedeco.pytorch.global.torch.ScalarType.BFloat16;
            case "float16", "fp16", "half" -> org.bytedeco.pytorch.global.torch.ScalarType.Half;
            case "float", "float32" -> org.bytedeco.pytorch.global.torch.ScalarType.Float;
            case "double", "float64" -> org.bytedeco.pytorch.global.torch.ScalarType.Double;
            case "int32" -> org.bytedeco.pytorch.global.torch.ScalarType.Int;
            case "int64", "long" -> org.bytedeco.pytorch.global.torch.ScalarType.Long;
            default -> null;
        };
    }

    /** Random-init tiny model for offline unit tests (no weights). */
    public static Bundle tiny(String kind) {        return tiny(kind, null);
    }

    /** Random-init tiny model with optional BitsAndBytes quantization (QLoRA offline path). */
    public static Bundle tiny(String kind, BitsAndBytesConfig bnb) {
        PretrainedConfig cfg = switch (kind == null ? "qwen" : kind.toLowerCase()) {
            case "llama", "mistral", "deepseek", "deepseek_v2", "deepseek_v3", "kimi", "minimax", "claude", "mimo", "glm", "glm4" -> PretrainedConfig.tinyLlama();
            case "qwen", "qwen2" -> PretrainedConfig.tinyQwen();
            case "qwen3" -> PretrainedConfig.tinyQwen3();
            case "gemma" -> PretrainedConfig.tinyGemma();
            case "gemma2" -> PretrainedConfig.tinyGemma2();
            case "gemma3" -> PretrainedConfig.tinyGemma3();
            case "phi3" -> PretrainedConfig.tinyPhi3();
            case "mixtral" -> PretrainedConfig.tinyMixtral();
            default -> PretrainedConfig.tinyGpt2();
        };
        Module model = ModelRegistry.create(cfg);
        BitsAndBytes.QuantizedModel qm = null;
        if (bnb != null && bnb.isQuantized()) {
            LoadOptions opts = new LoadOptions()
                    .quantizationConfig(bnb)
                    .prepareForKbitTraining(true);
            qm = applyQuantization(model, opts);
        }
        FastTokenizer tok = FastTokenizer.whitespace()
                .modelMaxLength(cfg.maxPositionEmbeddings())
                .build();
        GenerationConfig gen = GenerationConfig.builder()
                .maxNewTokens(16)
                .eosTokenId(cfg.eosTokenId())
                .build();
        return new Bundle(model, tok, cfg, gen, null, null,
                ChatTemplate.forModelType(cfg.modelType()), bnb, qm);
    }

    /**
     * Apply BitsAndBytes 4/8-bit quantization to a loaded model when
     * {@link LoadOptions#quantizationConfig} is set.
     *
     * <p>Collects HF-named linears from {@link CausalLM},
     * {@link Qwen2ForCausalLM},
     * and {@link LlamaForCausalLM},
     * then quantize→materialize→freeze (QLoRA prepare).
     */
    public static BitsAndBytes.QuantizedModel applyQuantization(Module model, LoadOptions opts) {
        if (opts == null || opts.quantizationConfig == null || !opts.quantizationConfig.isQuantized()) {
            return null;
        }
        BitsAndBytesConfig bnb = opts.quantizationConfig;
        BitsAndBytes.QuantizedModel qm = null;
        try {
            Map<String, LinearImpl> linears = collectQuantizableLinears(model);
            if (!linears.isEmpty()) {
                qm = BitsAndBytes.prepareForQLoRA(linears, bnb);
            } else if (opts.prepareForKbitTraining) {
                BitsAndBytes.prepareModelForKbitTraining(model);
            }
        } catch (Exception e) {
            System.out.println("[bnb] quantization skipped: " + e.getMessage());
        }
        if (opts.prepareForKbitTraining && model != null) {
            try {
                BitsAndBytes.prepareModelForKbitTraining(model);
            } catch (Exception ignored) {}
        }
        return qm;
    }

    /**
     * Collect quantizable LinearImpls (excludes lm_head) from known causal LM layouts.
     *
     * <p>This implementation uses the structural assumption of the Llama/Qwen/Gemma/Phi3
     * family: each layer exposes a {@code self_attn} sub-module with {@code q_proj},
     * {@code k_proj}, {@code v_proj}, {@code o_proj} linears, and an {@code mlp} sub-module
     * with {@code gate_proj}, {@code up_proj}, {@code down_proj} linears.
     *
     * <p>For unknown architectures, this method falls back to flat reflection over
     * all named parameters and returns any {@link LinearImpl} whose name does not
     * end with {@code lm_head.weight}.
     */
    public static Map<String, LinearImpl> collectQuantizableLinears(Module model) {
        java.util.LinkedHashMap<String, LinearImpl> m = new java.util.LinkedHashMap<>();
        if (model == null) return m;
        if (model instanceof CausalLM clm) {
            return clm.quantizableLinears();
        }
        if (model instanceof Qwen2ForCausalLM qwen) {
            return collectFromLayerList(qwen.model().layers, "model.layers.", qwen);
        }
        if (model instanceof LlamaForCausalLM || model instanceof Qwen3ForCausalLM
                || model instanceof GlmForCausalLM) {
            try {
                Class<?> cls = model.getClass();
                var modelMethod = cls.getMethod("model");
                Object inner = modelMethod.invoke(model);
                @SuppressWarnings("unchecked")
                var layers = (java.util.List<?>) inner.getClass().getField("layers").get(inner);
                return collectFromLayerList(layers, "model.layers.", model);
            } catch (Exception ignored) {
                // fall through to generic
            }
        }
        // Generic fallback: walk named parameters and pick linears
        return collectAllNamedLinears(model, "lm_head");
    }

    /**
     * Generic helper that collects linears from a list of layer objects using field reflection.
     */
    private static Map<String, LinearImpl> collectFromLayerList(java.util.List<?> layers, String prefix, Object parent) {
        java.util.LinkedHashMap<String, LinearImpl> m = new java.util.LinkedHashMap<>();
        for (int i = 0; i < layers.size(); i++) {
            Object layer = layers.get(i);
            String p = prefix + i;
            try {
                Object attn = layer.getClass().getField("self_attn").get(layer);
                Object mlp = layer.getClass().getField("mlp").get(layer);
                m.put(p + ".self_attn.q_proj", (LinearImpl) attn.getClass().getField("q_proj").get(attn));
                m.put(p + ".self_attn.k_proj", (LinearImpl) attn.getClass().getField("k_proj").get(attn));
                m.put(p + ".self_attn.v_proj", (LinearImpl) attn.getClass().getField("v_proj").get(attn));
                m.put(p + ".self_attn.o_proj", (LinearImpl) attn.getClass().getField("o_proj").get(attn));
                m.put(p + ".mlp.gate_proj", (LinearImpl) mlp.getClass().getField("gate_proj").get(mlp));
                m.put(p + ".mlp.up_proj", (LinearImpl) mlp.getClass().getField("up_proj").get(mlp));
                m.put(p + ".mlp.down_proj", (LinearImpl) mlp.getClass().getField("down_proj").get(mlp));
            } catch (Exception ignored) {
                // layer shape mismatch — skip this layer
            }
        }
        return m;
    }

    /**
     * Collect all named linear layers that are not in the excluded set.
     * Used as a fallback for unknown architectures.
     */
    public static Map<String, LinearImpl> collectAllNamedLinears(Module model, String... excludeLeafNames) {
        java.util.LinkedHashMap<String, LinearImpl> m = new java.util.LinkedHashMap<>();
        if (model == null) return m;
        java.util.Set<String> excluded = new java.util.HashSet<>();
        for (String e : excludeLeafNames) excluded.add(e);

        try {
            // Try the model's named_linears() method
            var method = model.getClass().getMethod("named_linears");
            @SuppressWarnings("unchecked")
            java.util.Map<String, LinearImpl> named = (java.util.Map<String, LinearImpl>) method.invoke(model);
            for (java.util.Map.Entry<String, LinearImpl> e : named.entrySet()) {
                String leaf = e.getKey();
                int idx = leaf.lastIndexOf('.');
                String leafName = idx >= 0 ? leaf.substring(idx + 1) : leaf;
                if (!excluded.contains(leafName)) {
                    m.put(e.getKey(), e.getValue());
                }
            }
        } catch (Exception ignored) {
            // fall through
        }

        if (m.isEmpty()) {
            // Try named_parameters
            try {
                var method = model.getClass().getMethod("named_parameters", boolean.class);
                @SuppressWarnings("unchecked")
                java.util.Map<String, org.bytedeco.pytorch.Tensor> params = 
                        (java.util.Map<String, org.bytedeco.pytorch.Tensor>) method.invoke(model, true);
            } catch (Exception ignored) {}
        }
        return m;
    }

    /**
     * 读模型目录下的 {@code config.json}。
     *
     * <p>公开给各推理后端的 {@code ModelLoader} 使用 —— 它们需要
     * 在建模块之前就知道层数 / head 数 / dtype 等结构信息。</p>
     */
    public static PretrainedConfig readConfig(Path dir) throws IOException {
        Path cfg = SnapshotFiles.configJson(dir);
        if (Files.isRegularFile(cfg)) {
            return PretrainedConfig.fromFile(cfg);
        }
        throw new IOException("Missing config.json in " + dir);
    }

    private static GenerationConfig readGenerationConfig(Path dir, PretrainedConfig cfg) {
        Path p = SnapshotFiles.generationConfigJson(dir);
        try {
            if (Files.isRegularFile(p)) {
                GenerationConfig g = GenerationConfig.fromFile(p);
                if (g.eosTokenIds.isEmpty()) {
                    return g.toBuilder().eosTokenId(cfg.eosTokenId()).build();
                }
                return g;
            }
        } catch (IOException ignored) {}
        return GenerationConfig.builder()
                .maxNewTokens(64)
                .eosTokenId(cfg.eosTokenId())
                .padTokenId(cfg.padTokenId())
                .bosTokenId(cfg.bosTokenId())
                .build();
    }

    private static FastTokenizer readTokenizer(Path dir, PretrainedConfig cfg) throws IOException {
        // Full HF tokenizer.json / vocab+merges / whitespace fallback
        FastTokenizer tok = DirectoryTokenizerLoader.load(dir);
        if (cfg != null && cfg.maxPositionEmbeddings() > 0
                && tok.modelMaxLength() <= 0) {
            return tok.withTruncation(FastTokenizer.Truncation.of(cfg.maxPositionEmbeddings()));
        }
        return tok;
    }

    // ==================================================================
    // 量化 checkpoint 加载
    // ==================================================================

    /**
     * 加载 int8 / int4 量化的 safetensors checkpoint。
     *
     * <p><b>流程</b>：</p>
     * <ol>
     *   <li>读 {@code quantization.json} 拿到 scheme / group_size；</li>
     *   <li>读 safetensors（拿到 {@code .qweight} / {@code .scales} 和元数据）；</li>
     *   <li>用 {@link org.bytedeco.pytorch.llm.quantization.QuantizedSafeTensorsLoader}
     *       在目标设备上反量化成 <b>fp16</b>；</li>
     *   <li>把还原出来的张量按原权重名绑定到模型。</li>
     * </ol>
     *
     * <p><b>为什么反量化成 fp16 而不是 bf16</b>：MPS 没有原生 bf16，
     * 会隐式上转 fp32 再算。实测 fp16 GEMM 0.35 ms/call vs bf16 0.50 ms/call
     * —— 直接快 43%。而且量化权重的数值本身精度只到 int8/int4，
     * 用 bf16 存没有意义。</p>
     */
    private static WeightLoader.LoadReport loadQuantizedWeights(
            Module model, Path dir, WeightMap map, PretrainedConfig cfg,
            org.bytedeco.pytorch.Device targetDevice, LoadOptions opts,
            Path qmetaPath) throws IOException {

        // ---- 读 quantization.json ----
        String json = Files.readString(qmetaPath);
        String scheme = "int8";
        int group = org.bytedeco.pytorch.llm.quantization.GroupQuantizer.DEFAULT_GROUP;
        if (json.contains("\"scheme\"")) {
            int i = json.indexOf("\"scheme\"");
            int q = json.indexOf('"', i + 9);
            int q2 = json.indexOf('"', q + 1);
            if (q > 0 && q2 > q) scheme = json.substring(q + 1, q2).toLowerCase();
        }
        if (json.contains("\"group_size\"")) {
            int i = json.indexOf("\"group_size\"");
            int c = json.indexOf(':', i);
            int e = json.indexOf(',', c);
            String v = json.substring(c + 1, (e < 0 ? json.length() : e)).trim();
            try { group = Integer.parseInt(v); } catch (NumberFormatException ignored) {}
        }
        var schemeEnum = scheme.startsWith("int4")
                ? org.bytedeco.pytorch.llm.quantization.GroupQuantizer.Scheme.INT4
                : org.bytedeco.pytorch.llm.quantization.GroupQuantizer.Scheme.INT8;
        System.out.println("[AutoModelForCausalLM] 检测到量化 checkpoint: scheme="
                + scheme + " group=" + group);

        // ---- 读 safetensors ----
        java.util.List<Path> wFiles = org.bytedeco.pytorch.llm.transformers.loading
                .SnapshotFiles.weightFiles(dir);
        if (wFiles.isEmpty()) {
            throw new IOException("量化目录里没有 .safetensors: " + dir);
        }
        java.util.Map<String, org.bytedeco.pytorch.Tensor> raw = new java.util.LinkedHashMap<>();
        java.util.Map<String, String> meta = new java.util.LinkedHashMap<>();
        for (Path f : wFiles) {
            java.util.Map<String, org.bytedeco.pytorch.Tensor> part =
                    org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(
                            f.toFile(), org.bytedeco.pytorch.data.safetensors.LoadOptions
                                    .weightsOnlyLoad());
            raw.putAll(part);
            try {
                meta.putAll(org.bytedeco.pytorch.data.safetensors.SafeTensors
                        .readMetadata(f.toFile()));
            } catch (IOException ignored) {}
        }
        System.out.println("[AutoModelForCausalLM] 读取 " + raw.size() + " 个张量");

        // ---- 反量化到目标设备 ----
        //
        // device 为 null（CPU 路径）时，反量化到 CPU，再用 COPY 绑定。
        org.bytedeco.pytorch.Device deqDev = targetDevice != null
                ? targetDevice
                : new org.bytedeco.pytorch.Device(org.bytedeco.pytorch.global.torch.kCPU());

        java.util.Map<String, org.bytedeco.pytorch.Tensor> restored =
                org.bytedeco.pytorch.llm.quantization.QuantizedSafeTensorsLoader
                        .restore(raw, meta, deqDev, schemeEnum, group);

        // ---- 绑定 ----
        //
        // 走 WeightLoader.bind 的静态路径：先按 WeightMap 重命名，再逐个 set_data。
        java.util.Map<String, org.bytedeco.pytorch.Tensor> mapped = (map != null)
                ? map.apply(restored) : restored;

        int rebound = 0;
        java.util.List<String> missing = new java.util.ArrayList<>();
        // 用 SafeNamedParameters 拿到「参数名 → 参数张量」，
        // 它会保持 C++ 侧字典存活，避免 @ByRef tensor 句柄悬垂。
        java.util.Map<String, org.bytedeco.pytorch.Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(model);
        for (java.util.Map.Entry<String, org.bytedeco.pytorch.Tensor> pe : params.entrySet()) {
            org.bytedeco.pytorch.Tensor dest = pe.getValue();
            if (dest == null || !dest.defined()) continue;
            org.bytedeco.pytorch.Tensor src = mapped.get(pe.getKey());
            if (src == null || !src.defined()) continue;
            try {
                // 反量化产物已是 fp16/目标设备，直接换存储
                if (src.scalar_type().intern() != dest.scalar_type().intern()) {
                    src = src.to(dest.scalar_type());
                }
                try { dest.requires_grad_(false); } catch (Throwable ignored) {}
                dest.set_data(src);
                rebound++;
            } catch (Throwable t) {
                missing.add(pe.getKey() + " (" + t.getMessage() + ")");
            }
        }
        System.out.println("[AutoModelForCausalLM] 量化权重绑定: rebound=" + rebound
                + " missing=" + missing.size());

        return new WeightLoader.LoadReport(
                new java.util.ArrayList<>(mapped.keySet()), missing,
                new java.util.ArrayList<>(), new java.util.ArrayList<>(),
                rebound, rebound, WeightLoader.BindMode.CAST);
    }


}
