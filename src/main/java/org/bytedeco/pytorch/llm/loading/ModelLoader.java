/*
 * ★ 推理引擎模型加载器的抽象基类 ★
 *
 * <p><b>为什么要有这一层</b></p>
 *
 * <p>五个推理后端（native / vllm / sglang / strata / tensorfold）都需要：
 * 加载权重 → 绑定到模块 → 放到加速器上。但每个后端的「特色」不同：</p>
 *
 * <pre>
 *   native     —— 最简：直接用 eager 模块 + 稠密 KV cache
 *   vllm       —— 分页 KV cache + 连续批处理：需要 block 化的 KV 布局
 *   sglang     —— RadixAttention 前缀树：需要按 token 粒度切分 KV
 *   strata     —— 分层 KV（GPU/CPU 分层驻留）：需要能按层选择设备
 *   tensorfold —— 4bit affine 量化 + MPS 融合 kernel：需要量化权重常驻
 * </pre>
 *
 * <p>如果全部塞进一个 {@code AutoModelForCausalLM.fromLocal}，
 * 各后端就只能「将就」用同一套布局 —— 这正是当前 tok/s 上不去的原因之一：
 * vllm 的分页 cache 走不了稠密路径，sglang 的 radix 走不了原地写，
 * 于是所有后端都在做 O(n) 的 cat。</p>
 *
 * <p><b>本类的职责</b>：</p>
 * <ol>
 *   <li>定义「加载 + 绑定 + 加速器放置」的统一契约；</li>
 *   <li>提供各后端共用的能力：权重映射、dtype 解析、量化检测、设备选择；</li>
 *   <li>把<b>后端特色</b>留给子类通过钩子方法实现。</li>
 * </ol>
 *
 * <p><b>量化模型的加载</b>由本类统一处理（{@link #loadQuantizedWeights}）：
 * int8/int4 的 safetensors 走「分块反量化 → 目标 dtype → 设备」，
 * 峰值内存只有几 MB（而不是整模型的 fp32 副本）。</p>
 */
package org.bytedeco.pytorch.llm.loading;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.quantization.GroupQuantizer;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.mapping.WeightMap;
import org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader;
import org.bytedeco.pytorch.nn.Module;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 推理引擎模型加载器基类。
 *
 * <p>典型用法：</p>
 * <pre>{@code
 *   ModelLoader loader = ModelLoader.forBackend("vllm", modelDir, "mps");
 *   LoadedModel m = loader.load();
 *   Module model = m.model();
 *   // 后端特色由子类决定：vllm 用分页 cache，sglang 用 radix ...
 *   m.kvCache();   // 各后端自己的 KV cache 实现
 * }</pre>
 */
public abstract class ModelLoader {

    // ==================================================================
    // 加载结果
    // ==================================================================

    /** 加载结果：模型 + 配置 + 分词器 + 后端专属资源。 */
    public static final class LoadedModel implements AutoCloseable {
        private final Module model;
        private final PretrainedConfig config;
        private final Path modelDir;
        private final Device device;
        private final LoadStats stats;
        private final AutoCloseable backendResource;
        private final org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer;
        private final org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate chatTemplate;

        protected LoadedModel(Module model, PretrainedConfig config, Path modelDir,
                              Device device, LoadStats stats,
                              AutoCloseable backendResource,
                              org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer,
                              org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate chatTemplate) {
            this.model = model;
            this.config = config;
            this.modelDir = modelDir;
            this.device = device;
            this.stats = stats;
            this.backendResource = backendResource;
            this.tokenizer = tokenizer;
            this.chatTemplate = chatTemplate;
        }

        public Module model() { return model; }
        public PretrainedConfig config() { return config; }
        public Path modelDir() { return modelDir; }
        public Device device() { return device; }
        public LoadStats stats() { return stats; }

        /**
         * 分词器（随模型一起加载，<b>不需要</b>再 fromLocal 一次）。
         *
         * <p>★ 重要 ★：以前评测工具为了拿 tokenizer 会再调一次
         * {@code fromLocal}，那会把整个模型在 MPS 上<b>再分配一遍</b> ——
         * 显存翻倍、内存飙高、速度掉到 1/18。</p>
         */
        public org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer() {
            return tokenizer;
        }

        /** Chat template（可空）。 */
        public org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate chatTemplate() {
            return chatTemplate;
        }

        /** 后端专属资源（分页 cache / radix / 分层驻留 …），可空。 */
        public AutoCloseable backendResource() { return backendResource; }

        /**
         * 释放模型占用的显存。
         *
         * <p><b>为什么必须显式释放</b>：LibTorch 的 MPS 张量靠 C++ 侧的
         * shared_ptr 引用计数回收，而 Java 侧每个 {@code Tensor} 都持有
         * 一个 JavaCPP 指针。如果不显式释放：</p>
         * <ul>
         *   <li>前一个后端的 1.5GB 权重还留在显存里 → 下一个后端再加载一份
         *       → 显存 3GB、6GB、9GB… 逐个累积；</li>
         *   <li>到第 3~4 个后端时显存超出物理内存 → macOS 开始 swap
         *       → 实测速度从 30ms/token 崩到 245ms/token；</li>
         *   <li>这正是「内存占用 98%」的直接原因。</li>
         * </ul>
         */
        public void releaseWeights() {
            try {
                java.util.Map<String, org.bytedeco.pytorch.Tensor> ps =
                        org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                                .collectNamedParameters(model);
                for (org.bytedeco.pytorch.Tensor t : ps.values()) {
                    if (t == null || !t.defined()) continue;
                    try { t.close(); } catch (Throwable ignored) {}
                }
            } catch (Throwable ignored) {
            }
            try {
                if (model != null) model.close();
            } catch (Throwable ignored) {
            }
        }

        @Override
        public void close() {
            if (backendResource != null) {
                try { backendResource.close(); } catch (Throwable ignored) {}
            }
            releaseWeights();
        }
    }

    /** 加载统计。 */
    public static final class LoadStats {
        public final long loadMillis;
        public final int numWeights;
        public final int numQuantized;
        public final GroupQuantizer.Scheme scheme;
        public final long weightBytes;
        public final String deviceType;

        LoadStats(long loadMillis, int numWeights, int numQuantized,
                  GroupQuantizer.Scheme scheme, long weightBytes, String deviceType) {
            this.loadMillis = loadMillis;
            this.numWeights = numWeights;
            this.numQuantized = numQuantized;
            this.scheme = scheme;
            this.weightBytes = weightBytes;
            this.deviceType = deviceType;
        }

        @Override
        public String toString() {
            return String.format(
                    "LoadStats{device=%s, weights=%d, quantized=%d, scheme=%s, "
                            + "bytes=%.2fMB, load=%.2fs}",
                    deviceType, numWeights, numQuantized, scheme,
                    weightBytes / 1e6, loadMillis / 1e9);
        }
    }

    // ==================================================================
    // 构造
    // ==================================================================

    protected final Path modelDir;
    protected final String deviceSpec;
    protected final org.bytedeco.pytorch.global.torch.ScalarType forceDtype;

    protected ModelLoader(Path modelDir, String deviceSpec,
                          org.bytedeco.pytorch.global.torch.ScalarType forceDtype) {
        this.modelDir = modelDir;
        this.deviceSpec = deviceSpec == null ? "mps" : deviceSpec;
        this.forceDtype = forceDtype;
    }

    /**
     * 按后端 id 创建对应的加载器。
     *
     * <p>每个后端有自己的实现类 —— 特色体现在 KV cache 布局、
     * 权重放置策略、量化权重的处理方式上。</p>
     */
    public static ModelLoader forBackend(String backend, Path modelDir, String deviceSpec) {
        switch (backend) {
            case "native":
                return new org.bytedeco.pytorch.llm.loading.NativeModelLoader(
                        modelDir, deviceSpec, null);
            case "vllm":
                return new org.bytedeco.pytorch.llm.vllm.loading.VllmModelLoader(
                        modelDir, deviceSpec, null);
            case "sglang":
                return new org.bytedeco.pytorch.llm.sglang.loading.SglangModelLoader(
                        modelDir, deviceSpec, null);
            case "strata":
                return new org.bytedeco.pytorch.llm.loading.StrataModelLoader(
                        modelDir, deviceSpec, null);
            case "tensorfold":
                return new org.bytedeco.pytorch.llm.loading.TensorFoldModelLoader(
                        modelDir, deviceSpec, null);
            default:
                throw new IllegalArgumentException("未知后端: " + backend);
        }
    }

    // ==================================================================
    // 主流程
    // ==================================================================

    /**
     * 加载模型。
     *
     * <p>流程：</p>
     * <ol>
     *   <li>{@link #createModule()} —— 建空模块（占位符 = 目标 dtype）；</li>
     *   <li>{@link #loadWeightsInto()} —— 读 checkpoint 并绑定（普通或量化）；</li>
     *   <li>{@link #createBackendResource()} —— 后端专属资源（KV cache 等）。</li>
     * </ol>
     */
    public LoadedModel load() throws IOException {
        long t0 = System.nanoTime();

        PretrainedConfig cfg = readConfig();

        // ★ 先判断 checkpoint 是否量化 —— 决定建模块时要不要 loadWeights ★
        //
        // 否则普通模型会被加载**两次**：
        //   1) createModule 里 fromLocal(loadWeights=false) 建模块
        //   2) loadWeightsInto 里 fromLocal(完整加载) 又建一个模块并分配一整份权重
        //   3) 再把权重拷回来
        // 第 2 步在 MPS 上多分配一整份权重（1.2GB）—— 这就是内存占用飙高的一大原因。
        File qFile = modelDir.resolve("model.safetensors").toFile();
        boolean quantized = isQuantizedCheckpoint(qFile);

        Module model = createModule(cfg, quantized);
        LoadStats stats = loadWeightsInto(model, cfg, quantized);

        AutoCloseable resource = createBackendResource(model, cfg);

        // ★ 分词器与 chat template —— 随模型一起拿到，不再单独 fromLocal ★
        //
        // 单独再调一次 fromLocal 会把模型在 MPS 上重新分配一遍（显存翻倍），
        // 这正是「int8 比 bf16 慢 18 倍」的元凶：
        // 量化路径先反量化出 1.5GB bf16，再叠加第二份 1.5GB bf16，
        // 显存直接爆掉 → MPS 开始换页 → 速度崩塌。
        org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tok = null;
        org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct = null;
        try {
            tok = loadTokenizer();
            ct = org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate
                    .detect(modelDir, cfg);
        } catch (Throwable t) {
            System.err.println("[" + backendName() + "] 分词器加载失败: " + t);
        }

        long dt = System.nanoTime() - t0;
        return new LoadedModel(model, cfg, modelDir, resolveDevice(),
                new LoadStats(dt, stats.numWeights, stats.numQuantized, stats.scheme,
                        stats.weightBytes, stats.deviceType),
                resource, tok, ct);
    }

    /**
     * 加载分词器（<b>不</b>加载模型权重）。
     *
     * <p>刻意不调用 {@code fromLocal} —— 那会把模型也加载一遍（显存翻倍）。</p>
     */
    protected org.bytedeco.pytorch.llm.tokenizers.FastTokenizer loadTokenizer() {
        try {
            java.nio.file.Path tokPath = modelDir.resolve("tokenizer.json");
            if (!java.nio.file.Files.isRegularFile(tokPath)) return null;
            return org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromFile(tokPath);
        } catch (Throwable t) {
            return null;
        }
    }

    // ---- 子类钩子 -------------------------------------------------------

    /**
     * 告诉模型「KV cache 里存的是几个 head 的 K/V」。
     *
     * <p>传 {@code cfg.numKeyValueHeads()} 可启用 MPS 原生 GQA
     * （{@code scaled_dot_product_attention(enable_gqa=true)}），
     * 彻底消除每层每步的 {@code repeatKv} 物化拷贝。</p>
     *
     * <p>实测（MpsGqaSdpaProbe）：ctx=512 省 7.4 ms/token，ctx=2048 省 45 ms/token，
     * 且数值结果与手工 repeatKv <b>逐位相同</b>。</p>
     *
     * <p>各模型类都实现了 {@code setKvCacheHeads(int)}，这里做鸭子类型分派。</p>
     *
     * @param model 模型模块
     * @param heads KV cache 中 K/V 的 head 数
     */
    protected static void applyKvCacheHeads(Module model, int heads) {
        if (model == null || heads <= 0) return;
        try {
            if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM m) {
                m.setKvCacheHeads(heads);
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM m) {
                m.setKvCacheHeads(heads);
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM m) {
                m.setKvCacheHeads(heads);
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM m) {
                m.setKvCacheHeads(heads);
            }
        } catch (Throwable t) {
            System.err.println("[ModelLoader] 设置 KV cache head 数失败: " + t);
        }
    }

    /**
     * 决定 KV cache 里存 K/V 的 head 数，并同步告诉模型。
     *
     * <p>两种几何：</p>
     * <ul>
     *   <li><b>{@code nKvHeads}（原生 GQA，默认）</b>：cache 存未 repeat 的 K/V，
     *       注意力走 MPS 的 {@code enable_gqa=true}，kernel 内部广播。
     *       <b>省掉每层每步的 repeatKv 物化拷贝</b>
     *       （实测 ctx=2048 省 45 ms/token，数值逐位相同）。</li>
     *   <li><b>{@code nHeads}（兼容模式）</b>：cache 存 repeat 之后的 K/V，
     *       走老的 {@code repeatKv} 路径。</li>
     * </ul>
     *
     * <p>用系统属性 {@code pytorch.kvCacheGqa=0/1} 切换（默认 1）。</p>
     *
     * @param model 模型模块
     * @param cfg   配置
     * @return cache 里应存的 head 数
     */
    public static int resolveKvCacheHeads(Module model, PretrainedConfig cfg) {
        int nHeads = cfg.numAttentionHeads();
        int nKv = cfg.numKeyValueHeads() > 0 ? cfg.numKeyValueHeads() : nHeads;
        boolean gqa = !"0".equals(System.getProperty("pytorch.kvCacheGqa", "1"));
        int heads = gqa ? nKv : nHeads;
        applyKvCacheHeads(model, heads);
        return heads;
    }

    /**
     * 建模块。
     *
     * @param quantized checkpoint 是否是量化格式。
     *                  量化时必须 {@code loadWeights=false}（权重由量化加载器提供）。
     */
    protected abstract Module createModule(PretrainedConfig cfg, boolean quantized)
            throws IOException;

    /** 后端专属资源（分页 cache / radix 前缀树 / 分层驻留 / 量化权重常驻 …）。 */
    protected abstract AutoCloseable createBackendResource(Module model,
                                                           PretrainedConfig cfg)
            throws IOException;

    /**
     * 权重绑定钩子。
     *
     * <p>默认实现：量化 checkpoint 走分块反量化；普通 checkpoint 的权重
     * 已在 {@link #createModule} 里 device-direct 加载完毕，这里只做统计。</p>
     *
     * <p>各后端可以覆盖以实现「按层分设备」「量化权重常驻不解包」等特色。</p>
     */
    protected LoadStats loadWeightsInto(Module model, PretrainedConfig cfg,
                                        boolean quantized)
            throws IOException {
        Device dev = resolveDevice();
        org.bytedeco.pytorch.global.torch.ScalarType dtype = resolveDtype(cfg);

        int numQuantized = 0;
        GroupQuantizer.Scheme scheme = GroupQuantizer.Scheme.INT8;
        long bytes = 0;

        if (quantized) {
            // ★ 量化路径：分块反量化，峰值内存 ~几 MB ★
            File qFile = modelDir.resolve("model.safetensors").toFile();
            QuantizedWeightLoader.Result qr =
                    QuantizedWeightLoader.load(qFile, dev, dtype);
            scheme = qr.scheme;
            numQuantized = qr.numQuantized;
            int bound = bindAll(model, qr.dequantized);
            bytes = estimateBytes(qr.dequantized);
            System.out.printf("[%s] 量化权重绑定完成: %d 个张量（%d 个量化）%n",
                    backendName(), bound, numQuantized);

            // ★ 重新 tie embedding ★
            // 绑定权重会把 embed_tokens / lm_head 的 storage 换掉，
            // 构造期的 set_() 共享就断了 —— 不重新 tie 的话 lm_head 用的是
            // 一份**未量化**的独立权重（显存多占 311MB，且与 embed 不一致）。
            retieWordEmbeddings(model, cfg);

            // ★ 释放原始 safetensors 的映射 ★
            // 不释放的话，量化值 + scale 全部常驻（0.4GB），
            // 叠加反量化后的 1.5GB，内存直接翻倍。
            qr.release();
        } else {
            // ★ 普通路径：权重已在 createModule 里 device-direct 加载完毕 ★
            // 这里只做统计，不再重复加载（重复加载会让 MPS 显存翻倍）。
            bytes = estimateBytes(WeightLoaderWeights.collect(model));
        }

        return new LoadStats(0, countParams(model), numQuantized, scheme, bytes,
                dev == null ? "cpu" : String.valueOf(dev.type()));
    }

    /**
     * 重新 tie word embeddings（量化路径必须调用）。
     *
     * <p>绑定权重会替换 {@code embed_tokens} 与 {@code lm_head} 的 storage，
     * 构造期的共享关系失效。</p>
     */
    protected void retieWordEmbeddings(Module model, PretrainedConfig cfg) {
        if (cfg == null || !cfg.tieWordEmbeddings()) return;
        try {
            if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM q3) {
                if (q3.retieWordEmbeddings()) {
                    System.out.println("[DEBUG] Re-tied Qwen3 lm_head ← embed_tokens");
                }
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM q2) {
                if (q2.retieWordEmbeddings()) {
                    System.out.println("[DEBUG] Re-tied Qwen2 lm_head ← embed_tokens");
                }
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.LlamaForCausalLM ll) {
                if (ll.retieWordEmbeddings()) {
                    System.out.println("[DEBUG] Re-tied Llama lm_head ← embed_tokens");
                }
            } else if (model instanceof org.bytedeco.pytorch.llm.transformers.modeling.GlmForCausalLM gl) {
                if (gl.retieWordEmbeddings()) {
                    System.out.println("[DEBUG] Re-tied Glm lm_head ← embed_tokens");
                }
            }
        } catch (Throwable t) {
            System.err.println("[" + backendName() + "] 重新 tie embedding 失败: " + t);
        }
    }

    /** 后端名（用于日志）。 */
    protected abstract String backendName();

    // ==================================================================
    // 共用工具
    // ==================================================================

    /** 读 config.json。 */
    protected PretrainedConfig readConfig() throws IOException {
        return org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                .readConfig(modelDir);
    }

    /** 解析目标设备。 */
    protected Device resolveDevice() {
        try {
            if ("cpu".equalsIgnoreCase(deviceSpec)) return new Device(torch.kCPU());
            if ("cuda".equalsIgnoreCase(deviceSpec)) {
                return new Device(torch.kCUDA(), (byte) 0);
            }
            if ("mps".equalsIgnoreCase(deviceSpec)) return new Device(torch.kMPS());
        } catch (Throwable ignored) {
        }
        return new Device(torch.kCPU());
    }

    /**
     * 解析目标 dtype。
     *
     * <p>★ 注意子串顺序 ★：{@code "bfloat16"} 包含 {@code "float16"}，
     * 先判 float16 会把 bf16 错判成 fp16。</p>
     */
    protected org.bytedeco.pytorch.global.torch.ScalarType resolveDtype(PretrainedConfig cfg) {
        if (forceDtype != null) return forceDtype;
        try {
            String dt = cfg.torchDtype();
            if (dt != null) {
                String d = dt.toLowerCase(java.util.Locale.ROOT);
                if (d.contains("bfloat16") || d.contains("bf16")) return torch.kBFloat16();
                if (d.contains("float16") || d.contains("fp16") || d.contains("half")) {
                    return torch.kHalf();
                }
                if (d.contains("float32") || d.contains("fp32")) return torch.kFloat();
            }
        } catch (Throwable ignored) {
        }
        return torch.kBFloat16();
    }

    /** 判断 checkpoint 是否是量化格式（带 {@code __metadata__} 量化标记）。 */
    protected boolean isQuantizedCheckpoint(File safetensors) {
        if (!safetensors.exists()) return false;
        try {
            Map<String, String> header =
                    org.bytedeco.pytorch.data.safetensors.SafeTensors.readMetadata(safetensors);
            if (header == null) return false;
            String s = header.get("quantization_scheme");
            return s != null && (s.equalsIgnoreCase("int8") || s.equalsIgnoreCase("int4"));
        } catch (Throwable t) {
            return false;
        }
    }

    /** 把权重绑定到模块参数（零拷贝重绑）。 */
    protected int bindAll(Module model, Map<String, Tensor> weights) {
        Map<String, Tensor> remapped = WeightMap.identity().apply(weights);
        Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(model);
        int n = 0;
        for (Map.Entry<String, Tensor> e : remapped.entrySet()) {
            Tensor dst = params.get(e.getKey());
            if (dst == null) continue;
            try {
                // ★★★ 必须先关掉 requires_grad ★★★
                //
                // 推理场景下参数不该带梯度。但量化路径绕过了
                // WeightLoader.bindInto（那里有 requires_grad_(false)），
                // 直接 set_data ⇒ 参数仍是 requires_grad=true。
                //
                // 后果（实测 int8 vs bf16）：
                //   · 每次 forward 都构建 autograd 图（每个 mm 多一个 Node）
                //   · 图持有所有中间激活 ⇒ 显存随步数增长
                //   · 解码速度：bf16 15.4 ms/token vs int8 26.5 ms/token（慢 72%）
                //   · 长文本生成时甚至会逐题恶化（题0 2385ms → 题2 8066ms）
                //
                // bf16 走 WeightLoader.ZERO_COPY 分支，已经有这行；
                // 量化路径必须补上，否则两个路径行为不一致。
                try { dst.requires_grad_(false); } catch (Throwable ignored) {}
                dst.set_data(e.getValue());
                n++;
            } catch (Throwable ignored) {
            }
        }
        return n;
    }

    /** 把源模块的权重复制到目标模块（用于复用 bundle 的加载结果）。 */
    protected void copyWeightsInto(Module src, Module dst) {
        Map<String, Tensor> s =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(src);
        bindAll(dst, s);
    }

    /** 数一数参数个数。 */
    protected int countParams(Module model) {
        try {
            return org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                    .collectNamedParameters(model).size();
        } catch (Throwable t) {
            return 0;
        }
    }

    /** 估算权重字节数。 */
    protected long estimateBytes(Map<String, Tensor> weights) {
        long total = 0;
        for (Tensor t : weights.values()) {
            if (t == null || !t.defined()) continue;
            try {
                long n = t.numel();
                int esz = org.bytedeco.pytorch.torch.DType.elementSizeBytes(t.scalar_type());
                total += n * esz;
            } catch (Throwable ignored) {
            }
        }
        return total;
    }

    /** 建一个设备上的目标 dtype 张量。 */
    protected static Tensor deviceTensor(long[] shape, Device dev,
                                         org.bytedeco.pytorch.global.torch.ScalarType dt) {
        return torch.zeros(shape,
                new TensorOptions(dt).device(new DeviceOptional(dev)));
    }

    /** 空实现占位（供子类用）。 */
    public static final class EmptyResource implements AutoCloseable {
        @Override public void close() {}
    }

    /** 收集模块权重的辅助类（避免与 WeightLoader 命名冲突）。 */
    static final class WeightLoaderWeights {
        static Map<String, Tensor> collect(Module model) {
            return org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                    .collectNamedParameters(model);
        }
    }
}
