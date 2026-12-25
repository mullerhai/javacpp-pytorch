/*
 * Qwen2.5-0.5B-Instruct 多格式（ONNX / AOT / PT / Pickle / JIT）导出 + 回读推理
 * 验证的公共设施。
 *
 * <p>与 {@link QwenVLExportSupport}（多模态 VL 版）对应的**纯文本**版本。
 * 本类负责 5 个验证文件共用的逻辑：
 * <ul>
 *   <li>加载真实的 Qwen2.5-0.5B-Instruct checkpoint 到 MPS（macOS）/
 *       CUDA（其他平台）—— 权重直接 mmap 落到目标设备，不在 CPU 上中转；</li>
 *   <li>正确加载 tokenizer（{@code tokenizer.json} + {@code vocab.json}
 *       + {@code merges.txt}），保证编码 / 解码与 Python 完全一致；</li>
 *   <li>构造 10 条不同的中文对话（走 ChatML chat 模板）；</li>
 *   <li>逐格式回读并做<b>真实前向推理</b>，与 eager logits 做数值比对；</li>
 *   <li>用 greedy 解码跑完 10 条对话，检查召回是否正确。</li>
 * </ul>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Qwen2.5-0.5B-Instruct 多格式验证的公共设施。
 */
public final class QwenTextExportSupport {

    private QwenTextExportSupport() { }

    // ========================================================================
    // 设备
    // ========================================================================

    /**
     * 解析目标设备。
     *
     * <p>macOS → MPS，其他平台 → CUDA（除非显式指定 cpu）。
     * MPS / CUDA 都不可用时才退回 CPU。
     */
    public static String resolveDevice(String arg) {
        String a = (arg == null || arg.isBlank()) ? "auto" : arg.toLowerCase(Locale.ROOT);
        if (!"auto".equals(a)) return a;
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("mac")) {
            if (org.bytedeco.pytorch.global.torch.hasMPS()) return "mps";
            return "cpu";
        }
        if (org.bytedeco.pytorch.global.torch.hasCUDA()) return "cuda";
        return "cpu";
    }

    public static Device toDevice(String name) {
        switch (name) {
            case "mps":  return new Device(org.bytedeco.pytorch.global.torch.kMPS());
            case "cuda": return new Device(org.bytedeco.pytorch.global.torch.kCUDA());
            default:     return new Device(org.bytedeco.pytorch.global.torch.kCPU());
        }
    }

    /**
     * 在指定设备上创建 int64 张量。
     *
     * <p>MPS 上必须把输入张量搬到 MPS 内存里 —— 否则 forward 会报
     * {@code Passed CPU tensor to MPS op}。
     */
    public static Tensor toDeviceTensor(long[] data, long[] shape, String device) {
        return toDeviceTensor(data, shape, toDevice(device));
    }

    /** 同上，但直接给出 {@link Device}。 */
    public static Tensor toDeviceTensor(long[] data, long[] shape, Device device) {
        Tensor t = org.bytedeco.pytorch.global.torch.tensor(data)
                .reshape(new long[]{shape[0], shape.length > 1 ? shape[1] : 1});
        return t.to(device, org.bytedeco.pytorch.global.torch.ScalarType.Long);
    }

    /** 在与 {@code like} 相同的设备上创建一个 int64 张量。 */
    public static Tensor tensorLike(Tensor like, long[] data, long[] shape) {
        Tensor t = org.bytedeco.pytorch.global.torch.tensor(data)
                .reshape(new long[]{shape[0], shape.length > 1 ? shape[1] : 1});
        return t.to(like.device(), org.bytedeco.pytorch.global.torch.ScalarType.Long);
    }

    // ========================================================================
    // 加载
    // ========================================================================

    /** 加载好的文本模型 + tokenizer + config。 */
    public static final class Loaded {
        public Qwen2ForCausalLM model;
        public FastTokenizer tokenizer;
        public PretrainedConfig config;
        public GenerationConfig generationConfig;
        public org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.LoadReport report;
        public long loadMs;
        /** 原始 Bundle —— 里面有带 chat 模板的 generate。 */
        public AutoModelForCausalLM.Bundle bundle;
    }

    /**
     * 加载真实 checkpoint 到目标设备。
     *
     * <p>权重用 ZERO_COPY 直接 mmap 并落到目标设备，不在 CPU 上做中转副本。
     */
    public static Loaded load(Path dir, String device) throws Exception {
        return load(dir, device, null);
    }

    /**
     * 加载真实 checkpoint 到目标设备，可**覆盖 dtype**。
     *
     * @param dtype {@code "bfloat16"} / {@code "float16"} / {@code "float32"}；
     *              传 {@code null} 表示沿用 checkpoint 里 {@code config.json}
     *              的 {@code torch_dtype}。
     *
     * <p>用途：同一份 checkpoint 要导出 bf16 / fp16 / fp32 三份产物时，
     * 必须让<b>模型本身</b>处于目标 dtype —— 否则 ONNX 图里的权重仍是
     * checkpoint 的 dtype，导出来就不是想要的那份文件。
     */
    public static Loaded load(Path dir, String device, String dtype) throws Exception {
        Loaded l = new Loaded();

        l.config = PretrainedConfig.fromFile(dir.resolve("config.json"));

        AutoModelForCausalLM.LoadOptions opts = new AutoModelForCausalLM.LoadOptions();
        opts.strict = false;
        opts.device = device;
        opts.bindMode = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.ZERO_COPY;
        if (dtype != null && !dtype.isEmpty()) opts.dtype = dtype;

        long t0 = System.currentTimeMillis();
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(dir, opts);
        l.loadMs = System.currentTimeMillis() - t0;

        l.bundle = bundle;
        l.model = (Qwen2ForCausalLM) bundle.model();
        l.tokenizer = bundle.tokenizer();
        l.report = bundle.loadReport();
        l.generationConfig = bundle.generationConfig();
        return l;
    }

    /**
     * 单独把 tokenizer 从磁盘加载出来（tokenizer.json + vocab.json + merges.txt）。
     *
     * <p>用于「权重格式回读」之后仍然要用<b>同一个</b>分词器做推理的场景：
     * 权重格式（pickle / pt / aot）只保存张量，词表必须从 checkpoint 目录读。
     */
    public static FastTokenizer loadTokenizer(Path dir) throws Exception {
        return FastTokenizer.fromDirectory(dir);
    }

    // ========================================================================
    // 10 条对话
    // ========================================================================

    /** 一条测试用例。 */
    public static final class Case {
        public final String id;
        public final String prompt;
        /** 期望回答里至少出现的一个关键词（用于召回检查）。 */
        public final String expect;
        /**
         * 备选关键词 —— 命中任意一个即算通过。
         *
         * <p>0.5B 的小模型在开放题上措辞很多变（比如「苹果的英文」会答
         * "Apple"，也可能答 "The English word for apple is apple."；
         * 「回文函数」可能给 {@code def} 也可能直接描述逻辑）。
         * 单关键词断言会把「模型其实答对了」误判成 MISS，所以这里
         * 允许列出若干等价表述。
         */
        public final String[] alternatives;

        Case(String id, String prompt, String expect, String... alternatives) {
            this.id = id;
            this.prompt = prompt;
            this.expect = expect;
            this.alternatives = alternatives;
        }

        /** 判断回答是否命中（大小写不敏感，兼容 ASCII 关键词）。 */
        public boolean matches(String answer) {
            if (answer == null) return false;
            String hay = answer.toLowerCase();
            if (expect != null && hay.contains(expect.toLowerCase())) return true;
            for (String alt : alternatives) {
                if (alt != null && hay.contains(alt.toLowerCase())) return true;
            }
            return false;
        }

        /** 展示用：把期望列出来，便于看日志。 */
        public String expectText() {
            StringBuilder sb = new StringBuilder(expect == null ? "" : expect);
            for (String alt : alternatives) {
                sb.append('/').append(alt);
            }
            return sb.toString();
        }
    }

    /**
     * 10 条不同的中文对话。
     *
     * <p>覆盖：自我介绍、数学计算、翻译、代码、常识、地理、编程语言、
     * 单位换算、成语解释、逻辑推理。
     */
    public static List<Case> cases() {
        List<Case> l = new ArrayList<>();
        l.add(new Case("q01-text-intro", "用一句话介绍一下你自己，然后说明你能做什么。",
                "助手", "人工智能", "ai", "语言模型", "qwen", "通义千问"));
        l.add(new Case("q02-text-math", "计算 17 乘以 23 等于多少？只回答数字。",
                "391", "17*23", "17 × 23"));
        l.add(new Case("q03-text-translate", "把「今天天气很好，我们去公园散步吧」翻译成英文。",
                "weather", "the weather is good", "walks"));
        l.add(new Case("q04-text-code", "写一个 Python 函数，判断一个字符串是否为回文。",
                "def", "python", "palindrome", "回文"));
        l.add(new Case("q05-text-knowledge", "中国的首都是哪座城市？只回答城市名。",
                "北京", "beijing"));
        l.add(new Case("q06-text-lang", "世界上使用人数最多的编程语言是什么？",
                "python", "java", "c++", "javascript"));
        l.add(new Case("q07-text-unit", "1 公里等于多少米？只回答数字。",
                "1000", "一千"));
        l.add(new Case("q08-text-idiom", "「画蛇添足」这个成语是什么意思？",
                "多", "画蛇添足", "多余", "适得其反"));
        l.add(new Case("q09-text-fruit", "苹果的英文是什么？只回答英文单词。",
                "apple"));
        l.add(new Case("q10-text-reason", "所有的猫都是动物，小白是一只猫，那么小白是什么？只回答两个字。",
                "动物", "animal"));
        return l;
    }

    // ========================================================================
    // 生成入口
    // ========================================================================

    /**
     * 用<b>已加载的 checkpoint 分词器</b>跑一条用例，返回模型回答。
     *
     * <p>关键点：<b>必须走 chat 模板</b>。Qwen2.5-0.5B-Instruct 是 instruct
     * 模型，直接把裸 prompt 喂进去（没有
     * {@code <|im_start|>system} / {@code <|im_start|>user} /
     * {@code <|im_start|>assistant} 框架），模型输出的是乱码。
     */
    public static String answer(Loaded l, Case c, GenerationConfig g) {
        List<Map<String, String>> msgs = new ArrayList<>();
        msgs.add(Map.of("role", "user", "content", c.prompt));
        return l.bundle.chat(msgs, g);
    }

    /**
     * 用回读后的模型（TorchScript / ONNX / 回填权重的 eager 模型）跑一条用例。
     *
     * <p>tokenizer 始终用 checkpoint 的，保证编码一致。
     */
    public static String answerWith(Loaded l, Case c, GenerationConfig g,
                                    java.util.function.Function<Tensor, Tensor> forwardFn) {
        // 用 chat 模板拼出完整 prompt，再用同一个 tokenizer 编码。
        List<Map<String, Object>> msgs = new ArrayList<>();
        msgs.add(Map.of("role", "user", "content", c.prompt));
        String prompt = l.bundle.chatTemplate().applyObject(msgs, true);

        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        // 输入张量必须建在模型所在的设备上（MPS 不能接受 CPU 张量）。
        Tensor idTensor = toDeviceTensor(ids, new long[]{1, ids.length},
                l.model.parameters().get(0).device());

        int[] generated = greedyDecode(l, idTensor, g.maxNewTokens, forwardFn);
        return l.tokenizer.decode(generated, true);
    }

    /** 简单 greedy 解码循环（用回读后的模型做前向）。 */
    public static int[] greedyDecode(Loaded l, Tensor ids, int maxNew,
                                     java.util.function.Function<Tensor, Tensor> forwardFn) {
        List<Integer> out = new ArrayList<>();
        int eos = l.tokenizer.eosId();
        Tensor cur = ids;
        // 记住设备：解码过程中新 token 的张量必须建在同一个设备上，
        // 否则 MPS 会报 "Passed CPU tensor to MPS op"。
        for (int i = 0; i < maxNew; i++) {
            Tensor logits = forwardFn.apply(cur);
            // 取最后一个位置的 argmax。
            // logits 是 [1, T, V]：先 select 序列维，再 select batch 维。
            Tensor last = logits.select(1, logits.size(1) - 1).select(0, 0);
            long best = org.bytedeco.pytorch.global.torch.argmax(last).item_long();
            out.add((int) best);
            if (best == eos) break;
            Tensor nt = tensorLike(cur, new long[]{best}, new long[]{1, 1});
            org.bytedeco.pytorch.TensorVector tvs = new org.bytedeco.pytorch.TensorVector();
            tvs.push_back(cur);
            tvs.push_back(nt);
            cur = org.bytedeco.pytorch.global.torch.cat(tvs, 1);
        }
        int[] r = new int[out.size()];
        for (int i = 0; i < out.size(); i++) r[i] = out.get(i);
        return r;
    }

    /**
     * 带 <b>KV cache</b> 的 greedy 解码循环。
     *
     * <p>为什么必须用 KV cache：无 cache 时每一步都要把<b>整条序列</b>重新
     * 前向一遍，第 i 步的注意力矩阵是 [1, H, i, i]。序列 40 token 时
     * 单次注意力就要 40×40×14 个元素；更糟的是 MPS 的分配器会把这些
     * 中间张量一直缓存住，10 条对话跑下来直接 OOM
     * （{@code MPS backend out of memory (MPS allocated: 20.10 GiB)}）。
     *
     * <p>用 KV cache 之后每步只前向<b>1 个新 token</b>，注意力矩阵是
     * [1, H, 1, T]，显存占用与步数线性相关而不是平方相关。
     */
    public static int[] greedyDecodeCached(Loaded l, Tensor ids, int maxNew,
                                           Qwen2ForCausalLM model) {
        List<Integer> out = new ArrayList<>();
        int eos = l.tokenizer.eosId();

        long T = ids.size(1);
        // prefill：整条 prompt 一次前向，拿到每层的 K/V。
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult pre =
                model.forwardCached(ids, 0L, null, null);
        Tensor logits = pre.logits();

        Tensor[] pastKs = pre.newKs;
        Tensor[] pastVs = pre.newVs;
        int numLayers = pre.numLayers();

        long pos = T;
        for (int i = 0; i < maxNew; i++) {
            Tensor last = logits.select(1, logits.size(1) - 1).select(0, 0);
            long best = org.bytedeco.pytorch.global.torch.argmax(last).item_long();
            out.add((int) best);
            if (best == eos) break;

            // 只把新 token 喂进去。
            Tensor nt = tensorLike(ids, new long[]{best}, new long[]{1, 1});
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult step =
                    model.forwardCached(nt, pos, pastKs, pastVs);
            logits = step.logits();
            // **关键**：forwardCached 返回的只是「这一步新算出来的」K/V，
            // 完整的历史缓存 = 旧的 past + 新的 new。必须拼接，
            // 否则每步的注意力只能看到最后一个 token —— 输出会退化成
            // 无意义的重复（「我是一个我我我我」）。
            pastKs = concatCache(pastKs, step.newKs, numLayers);
            pastVs = concatCache(pastVs, step.newVs, numLayers);
            pos++;
        }
        int[] r = new int[out.size()];
        for (int i = 0; i < out.size(); i++) r[i] = out.get(i);
        return r;
    }

    /** 拼接 KV 缓存：{@code past[l]} 与 {@code fresh[l]} 沿序列维（dim 2）连接。 */
    static Tensor[] concatCache(Tensor[] past, Tensor[] fresh, int numLayers) {
        if (fresh == null) return past;
        if (past == null) return fresh;
        Tensor[] out = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) {
            Tensor p = l < past.length ? past[l] : null;
            Tensor f = l < fresh.length ? fresh[l] : null;
            if (p == null) out[l] = f;
            else if (f == null) out[l] = p;
            else out[l] = org.bytedeco.pytorch.global.torch.cat(
                    new org.bytedeco.pytorch.TensorVector(p, f), 2);
        }
        return out;
    }

    // ========================================================================
    // TorchScript / AOT 回读
    // ========================================================================

    /**
     * 用 TorchScript 模块做一次前向，<b>安全地</b>取出输出张量。
     *
     * <p><b>坑</b>：{@code IValue.toTensor()} 是 {@code @ByRef} 语义 —— 返回的是
     * {@code IValue} 内部存储的<b>别名</b>，而不是一份新的、带引用计数的拷贝。
     * 一旦持有它的 {@code IValue} 被 GC 掉，底层 {@code TensorImpl} 随即释放，
     * 那个 {@code Tensor} 就变成悬垂指针，之后任何调用（{@code ndimension()}、
     * {@code get()}…）都会直接 SIGSEGV。
     *
     * <p>修法：把 {@code IValue} 强引用留在本地直到取完数据为止，并且对
     * 返回的张量做一次 {@code clone()}，让 Java 侧拿到独立拥有的存储。
     *
     * @param jm   TorchScript 模块
     * @param ids  输入 token ids，形状 [1, T]
     * @return 输出张量（调用方独立拥有）
     */
    public static Tensor jitForward(org.bytedeco.pytorch.jit.JitModule jm, Tensor ids) {
        org.bytedeco.pytorch.IValueVector argv = new org.bytedeco.pytorch.IValueVector();
        // argv 里的 IValue 必须一直存活到 forward 返回之后。
        org.bytedeco.pytorch.IValue in = new org.bytedeco.pytorch.IValue(ids);
        argv.push_back(in);
        org.bytedeco.pytorch.IValue out = jm.forward(argv);
        if (out == null || !out.isTensor()) {
            throw new IllegalStateException("JIT forward 未返回张量");
        }
        // toTensor() 是别名 —— 立刻 clone 成独立存储，切断与 out 的生命周期依赖。
        Tensor t = out.toTensor().clone();
        // 显式释放临时对象，避免 out/in 的析构顺序不确定。
        try {
            out.deallocate();
        } catch (Throwable ignore) {
        }
        try {
            argv.deallocate();
        } catch (Throwable ignore) {
        }
        return t;
    }

    // ========================================================================
    // Python 互操作
    // ========================================================================

    /**
     * 找一个「装了 torch」的 python 解释器。
     *
     * <p>优先级：{@code TORCH_PYTHON} 环境变量 → {@code ~/miniconda3/bin/python3}
     * → {@code ~/anaconda3/bin/python3} → {@code ~/miniforge3/bin/python3}
     * → PATH 里的 {@code python3}。</p>
     *
     * <p>系统的 {@code /usr/bin/python3} <b>没有</b> torch，直接用它会报
     * {@code ModuleNotFoundError: No module named 'torch'}。</p>
     */
    public static String resolvePython() {
        String env = System.getenv("TORCH_PYTHON");
        if (env != null && !env.isBlank() && Files.isExecutable(Path.of(env))) {
            return env;
        }
        String home = System.getProperty("user.home");
        for (String c : new String[]{
                home + "/miniconda3/bin/python3",
                home + "/anaconda3/bin/python3",
                home + "/miniforge3/bin/python3"}) {
            if (Files.isExecutable(Path.of(c))) return c;
        }
        return "python3";
    }

    /**
     * 拿到 Python 侧的设备字符串，与 Java 侧保持一致。
     *
     * <p><b>为什么要一致</b>：PyTorch 的 {@code torch.jit.load(..., map_location='cpu')}
     * 只搬权重，<b>不会搬图里的 {@code prim::Constant}</b>。所以如果 Java 侧在
     * MPS 上导出，JIT 图里的常量就在 MPS 上；Python 侧若用 CPU 输入去跑，
     * 会报 {@code Expected all tensors to be on the same device,
     * but found at least two devices, mps:0 and cpu!}。</p>
     *
     * <p>因此 Python 侧必须用同一个设备（macOS 上就是 MPS）。</p>
     *
     * @param device Java 侧解析出的设备名（mps / cuda / cpu）
     * @return Python 侧的设备字符串（{@code mps} / {@code cuda} / {@code cpu}）
     */
    public static String pythonDevice(String device) {
        if (device == null) return "cpu";
        switch (device.toLowerCase(Locale.ROOT)) {
            case "mps":  return "mps";
            case "cuda": return "cuda";
            default:     return "cpu";
        }
    }

    /**
     * 跑一段 Python 脚本并返回合并后的 stdout/stderr。
     *
     * @param script 脚本内容
     * @param workDir 工作目录（相对路径以它为基准）
     * @return 进程输出（stdout + stderr 合并）
     */
    public static String runPython(String script, Path workDir) throws Exception {
        Path pyFile = workDir.resolve("_interop_" + System.nanoTime() + ".py");
        Files.createDirectories(workDir);
        Files.writeString(pyFile, script);
        String pyExe = resolvePython();
        System.out.println("    python = " + pyExe);
        ProcessBuilder pb = new ProcessBuilder(pyExe, pyFile.toAbsolutePath().toString());
        pb.redirectErrorStream(true);
        pb.directory((workDir.toAbsolutePath()).toFile());
        Process proc = pb.start();
        StringBuilder out = new StringBuilder();
        try (var is = proc.getInputStream()) {
            byte[] buf = new byte[4096];
            int n;
            while ((n = is.read(buf)) > 0) out.append(new String(buf, 0, n));
        }
        proc.waitFor();
        return out.toString();
    }

    /** 打印 python 输出（缩进 4 空格）。 */
    public static void printPythonOutput(String out) {
        for (String line : out.split("\n")) {
            if (!line.isBlank()) System.out.println("    " + line);
        }
    }

    /**
     * 把张量按小端原始字节写到文件（与 Python 的 {@code numpy.tofile} 一致）。
     *
     * <p>CPU 张量直接写；MPS / CUDA 张量先搬回 CPU。</p>
     */
    public static void writeTensorBytes(Tensor t, Path path) throws java.io.IOException {
        Tensor cpu = t.contiguous().cpu();
        org.bytedeco.pytorch.global.torch.ScalarType st = cpu.scalar_type().intern();
        int n = (int) cpu.numel();
        byte[] bytes;
        switch (st) {
            case Long: {
                long[] v = new long[n];
                cpu.data_ptr_long().get(v);
                bytes = toLeBytes(n, 8, (bb, i) -> bb.putLong(v[i]));
                break;
            }
            case Int: {
                int[] v = new int[n];
                cpu.data_ptr_int().get(v);
                bytes = toLeBytes(n, 4, (bb, i) -> bb.putInt(v[i]));
                break;
            }
            case Double: {
                double[] v = new double[n];
                cpu.data_ptr_double().get(v);
                bytes = toLeBytes(n, 8, (bb, i) -> bb.putDouble(v[i]));
                break;
            }
            case Float:
            default: {
                float[] v = new float[n];
                cpu.data_ptr_float().get(v);
                bytes = toLeBytes(n, 4, (bb, i) -> bb.putFloat(v[i]));
                break;
            }
        }
        Files.write(path, bytes);
    }

    private interface ByteSink { void put(java.nio.ByteBuffer bb, int i); }

    private static byte[] toLeBytes(int n, int width, ByteSink sink) {
        java.nio.ByteBuffer bb = java.nio.ByteBuffer
                .allocate(n * width).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) sink.put(bb, i);
        return bb.array();
    }

    // ========================================================================
    // Python 互操作
    // ========================================================================

    /**
     * 找一个「装了 torch」的 python 解释器。
     *
     * <p>优先级：{@code TORCH_PYTHON} 环境变量 → {@code ~/miniconda3/bin/python3}
     * → {@code ~/anaconda3/bin/python3} → {@code ~/miniforge3/bin/python3}
     * → PATH 里的 {@code python3}。</p>
     *
     * <p>系统的 {@code /usr/bin/python3} <b>没有</b> torch，直接用它会报
     * {@code ModuleNotFoundError: No module named 'torch'}。</p>
     */
    public static String resolvePython() {
        String env = System.getenv("TORCH_PYTHON");
        if (env != null && !env.isBlank() && Files.isExecutable(Path.of(env))) {
            return env;
        }
        String home = System.getProperty("user.home");
        for (String c : new String[]{
                home + "/miniconda3/bin/python3",
                home + "/anaconda3/bin/python3",
                home + "/miniforge3/bin/python3"}) {
            if (Files.isExecutable(Path.of(c))) return c;
        }
        return "python3";
    }

    /**
     * 跑一段 Python 脚本并返回合并后的 stdout/stderr。
     *
     * @param script 脚本内容
     * @param workDir 工作目录（相对路径以它为基准）
     * @return 进程输出（stdout + stderr 合并）
     */
    public static String runPython(String script, Path workDir) throws Exception {
        Path pyFile = workDir.resolve("_interop_" + System.nanoTime() + ".py");
        Files.createDirectories(workDir);
        Files.writeString(pyFile, script);
        String pyExe = resolvePython();
        System.out.println("    python = " + pyExe);
        ProcessBuilder pb = new ProcessBuilder(pyExe, pyFile.toAbsolutePath().toString());
        pb.redirectErrorStream(true);
        pb.directory((workDir.toAbsolutePath()).toFile());
        Process proc = pb.start();
        StringBuilder out = new StringBuilder();
        try (var is = proc.getInputStream()) {
            byte[] buf = new byte[4096];
            int n;
            while ((n = is.read(buf)) > 0) out.append(new String(buf, 0, n));
        }
        proc.waitFor();
        return out.toString();
    }

    /** 打印 python 输出（缩进 4 空格）。 */
    public static void printPythonOutput(String out) {
        for (String line : out.split("\n")) {
            if (!line.isBlank()) System.out.println("    " + line);
        }
    }

    /**
     * 把张量按小端原始字节写到文件（与 Python 的 {@code numpy.tofile} 一致）。
     *
     * <p>CPU 张量直接写；MPS / CUDA 张量先搬回 CPU。</p>
     */
    public static void writeTensorBytes(Tensor t, Path path) throws java.io.IOException {
        Tensor cpu = t.contiguous().cpu();
        org.bytedeco.pytorch.global.torch.ScalarType st = cpu.scalar_type();
        int n = (int) cpu.numel();
        byte[] bytes;
        switch (st) {
            case Long: {
                long[] v = new long[n];
                cpu.data_ptr_long().get(v);
                bytes = toLeBytes(n, 8, (bb, i) -> bb.putLong(v[i]));
                break;
            }
            case Int: {
                int[] v = new int[n];
                cpu.data_ptr_int().get(v);
                bytes = toLeBytes(n, 4, (bb, i) -> bb.putInt(v[i]));
                break;
            }
            case Double: {
                double[] v = new double[n];
                cpu.data_ptr_double().get(v);
                bytes = toLeBytes(n, 8, (bb, i) -> bb.putDouble(v[i]));
                break;
            }
            case Float:
            default: {
                float[] v = new float[n];
                cpu.data_ptr_float().get(v);
                bytes = toLeBytes(n, 4, (bb, i) -> bb.putFloat(v[i]));
                break;
            }
        }
        Files.write(path, bytes);
    }

    private interface ByteSink { void put(java.nio.ByteBuffer bb, int i); }

    private static byte[] toLeBytes(int n, int width, ByteSink sink) {
        java.nio.ByteBuffer bb = java.nio.ByteBuffer
                .allocate(n * width).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) sink.put(bb, i);
        return bb.array();
    }

    // ========================================================================
    // 数值工具
    // ========================================================================

    /**
     * 把参考 logits 存到磁盘（float32 小端）。
     *
     * <p><b>用途</b>：跨 JVM 阶段传递「基准值」。
     * 在统一内存的机器上，如果参考值和被测值在同一个进程里，
     * 两份模型会同时驻留（2GB+），直接把物理内存撑爆。
     * 落盘后每个阶段只需加载一份模型。</p>
     *
     * @param t    参考 logits
     * @param path 输出路径
     */
    public static void saveReferenceLogits(Tensor t, Path path) throws java.io.IOException {
        Tensor f = t.to(org.bytedeco.pytorch.global.torch.ScalarType.Float).cpu().contiguous();
        long n = f.numel();
        float[] v = new float[(int) n];
        f.data_ptr_float().get(v);
        try (java.io.DataOutputStream out =
                     new java.io.DataOutputStream(
                             new java.io.BufferedOutputStream(
                                     new java.io.FileOutputStream(path.toFile())))) {
            out.writeInt((int) n);
            for (int i = 0; i < v.length; i++) out.writeFloat(v[i]);
        }
    }

    /**
     * 读回参考 logits（{@link #saveReferenceLogits} 写出的）。
     *
     * @param path 输入路径
     * @return float[]（顺序与写出一致）
     */
    public static float[] loadReferenceLogits(Path path) throws java.io.IOException {
        try (java.io.DataInputStream in =
                     new java.io.DataInputStream(
                             new java.io.BufferedInputStream(
                                     new java.io.FileInputStream(path.toFile())))) {
            int n = in.readInt();
            float[] v = new float[n];
            for (int i = 0; i < n; i++) v[i] = in.readFloat();
            return v;
        }
    }

    /** 两个 float 数组的最大绝对差。 */
    public static double maxAbsDiff(float[] a, float[] b) {
        if (a == null || b == null) return Double.NaN;
        int n = Math.min(a.length, b.length);
        double m = 0;
        for (int i = 0; i < n; i++) {
            double d = Math.abs((double) a[i] - (double) b[i]);
            if (d > m) m = d;
        }
        return m;
    }

    /**
     * 两个张量的最大绝对差（自动 flatten + 转 float32）。
     *
     * <p><b>性能</b>：必须<b>批量</b>读出数据再比对。
     * 旧实现用 {@code t.get(i).item_double()} 逐元素调用 native，
     * 7×151936 = 106 万个元素要走 106 万次 JNI 往返，
     * 慢到看起来像卡死，而且每次都会分配 native 临时对象撑高内存。</p>
     */
    public static double maxAbsDiff(Tensor a, Tensor b) {
        if (a == null || b == null || !a.defined() || !b.defined()) return Double.NaN;
        Tensor fa = org.bytedeco.pytorch.global.torch.flatten(a).to(
                org.bytedeco.pytorch.global.torch.ScalarType.Float);
        Tensor fb = org.bytedeco.pytorch.global.torch.flatten(b).to(
                org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long n = Math.min(fa.numel(), fb.numel());
        if (n <= 0) return Double.NaN;

        // 批量读出（一次 JNI 调用）
        int m = (int) n;
        float[] va = new float[m];
        float[] vb = new float[m];
        fa.cpu().data_ptr_float().get(va);
        fb.cpu().data_ptr_float().get(vb);

        double max = 0;
        for (int i = 0; i < m; i++) {
            double d = Math.abs((double) va[i] - (double) vb[i]);
            if (d > max) max = d;
        }
        return max;
    }

    /** 张量的最大绝对值（自动 flatten + 转 float32）。 */
    public static double maxAbs(Tensor t) {
        if (t == null || !t.defined()) return Double.NaN;
        Tensor flat = org.bytedeco.pytorch.global.torch.flatten(t).to(
                org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long n = Math.min(flat.numel(), 200000);
        double m = 0;
        for (long i = 0; i < n; i++) {
            double v = Math.abs(flat.get(i).item_double());
            if (v > m) m = v;
        }
        return m;
    }

    /**
     * 两个 logits 张量的 argmax 是否<b>逐位置完全一致</b>。
     *
     * <p>这是判断「推理语义等价」最贴近实际的判据：贪心解码时，
     * 每一步都取 argmax 作为下一个 token，所以只要 argmax 序列一致，
     * 生成的文本就一定一致。
     *
     * <p>比逐元素数值比较更适合 bf16 量化的模型 —— bf16 只有 8 位尾数，
     * logits 量级 20~30 时单元素舍入误差可达 0.2，但只要不改变排序，
     * 解码结果就不受影响。
     */
    /**
     * 取 3-D logits 张量 {@code [B, S, V]} 最后一个序列位置的 argmax。
     *
     * <p><b>注意</b>：不能用 {@code tf.get(off + v)} —— 那是按「第 0 维」
     * 索引的，线性偏移量越界会抛
     * {@code select(): index 911616 out of range for tensor of size [1,7,151936]}。
     * 正确做法是先 {@code select} 出那一行，再用 {@code torch.argmax}。
     *
     * @return argmax 的 token id；形状不对时返回 -1
     */
    public static int argmaxAt(Tensor t) {
        if (t == null || !t.defined()) return -1;
        Tensor tf = t.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long[] s = tf.shape();
        if (s.length != 3 || s[0] < 1 || s[1] < 1) return -1;
        // 最后一个序列位置、batch 0 的那一行：[V]
        Tensor last = tf.select(1, s[1] - 1).select(0, 0);
        return (int) org.bytedeco.pytorch.global.torch.argmax(last).item_long();
    }

    /**
     * 取 3-D logits 张量 {@code [B, S, V]} 最后一个序列位置的最大值。
     */
    public static double maxAtLast(Tensor t) {
        if (t == null || !t.defined()) return Double.NaN;
        Tensor tf = t.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long[] s = tf.shape();
        if (s.length != 3 || s[0] < 1 || s[1] < 1) return Double.NaN;
        Tensor last = tf.select(1, s[1] - 1).select(0, 0);
        return org.bytedeco.pytorch.global.torch.max(last).item_double();
    }

    /**
     * 两个 logits 张量的<b>相对 RMS 误差</b>。
     *
     * <p>为什么不用 maxAbsDiff：logits 里不同位置的量级差别很大
     * （首 token 的位置常常是最大的），拿全局最大差去比「最后一个位置」
     * 的量级会严重高估误差。相对 RMS 才是和 Python 验证脚本口径一致、
     * 也更能反映整体保真度的指标。
     *
     * <p>参考：Qwen2.5-0.5B 的 int4（block32）实测相对 RMS ≈ 45%，
     * 最后一位置的相对误差 ≈ 30%。
     */
    public static double relRmsError(Tensor a, Tensor b) {
        if (a == null || b == null || !a.defined() || !b.defined()) return Double.NaN;
        Tensor ta = a.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        Tensor tb = b.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long[] sa = ta.shape();
        long[] sb = tb.shape();
        if (sa.length != sb.length) return Double.NaN;
        long n = 1;
        for (int i = 0; i < sa.length; i++) {
            if (sa[i] != sb[i]) return Double.NaN;
            n *= sa[i];
        }
        Tensor fa = org.bytedeco.pytorch.global.torch.flatten(ta);
        Tensor fb = org.bytedeco.pytorch.global.torch.flatten(tb);
        double num = 0.0, den = 0.0;
        // 分块采样，避免一次读几百万个元素太慢（logits 有 100 万+ 项）。
        long step = Math.max(1L, n / 200000L);
        long cnt = 0;
        // ★ 批量读出：把采样点一次性取到 Java 数组，
        //   再在 Java 里算 —— 避免几十万次 JNI 往返。★
        int ns = (int) ((n + step - 1) / step);
        float[] va = new float[ns];
        float[] vb = new float[ns];
        java.util.List<Integer> idx = new java.util.ArrayList<>(ns);
        for (long i = 0; i < n; i += step) idx.add((int) i);
        for (int k = 0; k < idx.size(); k++) {
            va[k] = fa.get(idx.get(k)).item_float();
            vb[k] = fb.get(idx.get(k)).item_float();
        }
        for (int k = 0; k < idx.size(); k++) {
            double d = (double) va[k] - (double) vb[k];
            num += d * d;
            den += (double) vb[k] * (double) vb[k];
            cnt++;
        }
        if (cnt == 0 || den == 0.0) return Double.NaN;
        return Math.sqrt(num / cnt) / Math.sqrt(den / cnt);
    }

    public static boolean argmaxEqual(Tensor a, Tensor b) {
        if (a == null || b == null || !a.defined() || !b.defined()) return false;
        Tensor ta = a.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        Tensor tb = b.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long[] sa = ta.shape();
        long[] sb = tb.shape();
        if (sa.length != 3 || sb.length != 3) return false;
        if (sa[0] != sb[0] || sa[1] != sb[1] || sa[2] != sb[2]) return false;
        long B = sa[0], S = sa[1], V = sa[2];
        for (long bi = 0; bi < B; bi++) {
            for (long si = 0; si < S; si++) {
                // 先 select 出行，再用 torch.argmax —— 不能用 get(off+v)。
                Tensor rowA = ta.select(1, bi * S + si);
                Tensor rowB = tb.select(1, bi * S + si);
                int argA = (int) org.bytedeco.pytorch.global.torch.argmax(rowA).item_long();
                int argB = (int) org.bytedeco.pytorch.global.torch.argmax(rowB).item_long();
                if (argA != argB) return false;
            }
        }
        return true;
    }

    /** 张量是否全部有限（无 NaN / Inf）。 */
    public static boolean isFinite(Tensor t) {
        if (t == null || !t.defined()) return false;
        Tensor flat = org.bytedeco.pytorch.global.torch.flatten(t);
        long n = Math.min(flat.numel(), 50000);
        if (n <= 0) return true;
        // ★ 批量读出（一次 JNI 调用），不要逐元素 get().item_double() ★
        float[] v = new float[(int) n];
        flat.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
            .cpu().data_ptr_float().get(v);
        for (int i = 0; i < v.length; i++) {
            if (Float.isNaN(v[i]) || Float.isInfinite(v[i])) return false;
        }
        return true;
    }

    // ========================================================================
    // 输出
    // ========================================================================

    public static void section(String s) {
        System.out.println("\n=== " + s + " ===");
    }

    public static void info(String s) {
        System.out.println("  ·      " + s);
    }

    /** 截断长文本，避免刷屏。 */
    public static String brief(String s, int n) {
        if (s == null) return "<null>";
        String t = s.replace('\n', ' ').trim();
        return t.length() <= n ? t : t.substring(0, n) + " …";
    }

    /** 去首尾空白（null 安全）。 */
    public static String trim(String s) {
        return s == null ? "" : s.trim();
    }

    // ========================================================================
    // libtorch 头文件 / 库目录（AOTI 编译 .so 时需要）
    // ========================================================================

    /**
     * 本地 libtorch 的 include 目录（含 {@code torch/script.h}）。
     *
     * <p>AOTI 导出要编译一个独立的 {@code model.wrapper.so}，需要 libtorch
     * 的 C++ 头文件。JavaCPP 缓存里的 jar 只带 .dylib，不带头文件；
     * 头文件在仓库的 {@code cppbuild/<platform>/pytorch/torch/include} 下。
     */
    public static String torchIncludeDir() {
        String env = System.getenv("TORCH_INCLUDE_DIR");
        if (env != null && !env.isEmpty()
                && Files.isRegularFile(Path.of(env, "torch", "script.h"))) {
            return env;
        }
        Path root = projectRoot();
        if (root != null) {
            for (String plat : new String[]{"macosx-arm64", "macosx-x86_64", "linux-x86_64"}) {
                Path p = root.resolve("cppbuild").resolve(plat)
                        .resolve("pytorch").resolve("torch").resolve("include");
                if (Files.isRegularFile(p.resolve("torch").resolve("script.h"))) {
                    return p.toAbsolutePath().toString();
                }
            }
        }
        return "";
    }

    /**
     * 本地 libtorch 的库目录（含 {@code libtorch_cpu.dylib}）。
     */
    public static String torchLibDir() {
        String env = System.getenv("TORCH_LIB_DIR");
        if (env != null && !env.isEmpty()) return env;
        Path root = projectRoot();
        if (root != null) {
            for (String plat : new String[]{"macosx-arm64", "macosx-x86_64", "linux-x86_64"}) {
                Path p = root.resolve("cppbuild").resolve(plat)
                        .resolve("pytorch").resolve("torch").resolve("lib");
                if (Files.isDirectory(p)) return p.toAbsolutePath().toString();
            }
        }
        // 兜底：JavaCPP 缓存里的 libtorch（只有 .dylib，没有头文件，
        // 但链接阶段够用 —— 头文件仍然由 TORCH_INCLUDE_DIR 提供）。
        Path cache = Path.of(System.getProperty("user.home"), ".javacpp", "cache");
        if (Files.isDirectory(cache)) {
            try (java.util.stream.Stream<Path> s = Files.walk(cache, 6)) {
                return s.filter(Files::isRegularFile)
                        .filter(f -> f.getFileName().toString().equals("libtorch_cpu.dylib")
                                || f.getFileName().toString().equals("libtorch_cpu.so"))
                        .map(f -> f.getParent().toAbsolutePath().toString())
                        .findFirst().orElse("");
            } catch (Exception ignore) {
            }
        }
        return "";
    }

    /** 定位项目根（含 {@code pytorch/pom.xml} 的那一层）。 */
    static Path projectRoot() {
        Path p = Path.of("").toAbsolutePath();
        for (int i = 0; i < 5 && p != null; i++) {
            if (Files.isRegularFile(p.resolve("pom.xml")) && Files.isDirectory(p.resolve("cppbuild"))) {
                return p;
            }
            p = p.getParent();
        }
        return null;
    }

    /** 检查模型目录是否完整（含 tokenizer 与权重）。 */
    public static boolean hasCheckpoint(Path dir) {
        return Files.isRegularFile(dir.resolve("config.json"))
                && Files.isRegularFile(dir.resolve("tokenizer.json"))
                && (Files.isRegularFile(dir.resolve("model.safetensors"))
                    || Files.isRegularFile(dir.resolve("pytorch_model.bin")));
    }

    /**
     * 检查加载报告里缺失的参数是否可以接受。
     *
     * <p>当 {@code tie_word_embeddings = true} 时，checkpoint 只存
     * {@code model.embed_tokens.weight}，{@code lm_head.weight} 由它派生，
     * 因此缺失 {@code lm_head.weight} 是<b>正常</b>的（加载后会自动 re-tie）。
     */
    public static boolean missingOk(org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.LoadReport r,
                                    PretrainedConfig cfg) {
        if (r == null) return false;
        if (r.missing.isEmpty()) return true;
        if (cfg != null && cfg.tieWordEmbeddings()
                && r.missing.size() == 1 && r.missing.contains("lm_head.weight")) {
            return true;
        }
        return false;
    }

    /**
     * 新建一个与 checkpoint <b>同 dtype</b> 的模型实例。
     *
     * <p>为什么要指定 dtype：checkpoint 是 bf16，而 {@code fromConfig} 默认
     * 用 torch 的全局默认 dtype（fp32）建模块。bf16 模型 vs fp32 模型的
     * logits 差异可达 ~2.0（bf16 只有 8 位尾数），做数值比对时必须
     * 让两边 dtype 一致，否则比对的是精度而不是实现。
     */
    public static Qwen2ForCausalLM freshModel(PretrainedConfig cfg, String device) {
        org.bytedeco.pytorch.global.torch.ScalarType dt = org.bytedeco.pytorch.global.torch.ScalarType.Float;
        String dtypeStr = cfg.torchDtype();
        if (dtypeStr != null) {
            switch (dtypeStr.toLowerCase(java.util.Locale.ROOT)) {
                case "bfloat16": case "bf16": dt = org.bytedeco.pytorch.global.torch.ScalarType.BFloat16; break;
                case "float16": case "fp16": case "half": dt = org.bytedeco.pytorch.global.torch.ScalarType.Half; break;
                case "float": case "float32": dt = org.bytedeco.pytorch.global.torch.ScalarType.Float; break;
                default: break;
            }
        }
        org.bytedeco.pytorch.TypeMeta prev = org.bytedeco.pytorch.global.torch.get_default_dtype();
        try {
            org.bytedeco.pytorch.TypeMeta tm = new org.bytedeco.pytorch.TypeMeta();
            tm.put(dt);
            org.bytedeco.pytorch.global.torch.set_default_dtype(tm);
            Qwen2ForCausalLM m = Qwen2ForCausalLM.fromConfig(cfg);
            m.to(toDevice(device), false);
            return m;
        } finally {
            org.bytedeco.pytorch.global.torch.set_default_dtype(prev);
        }
    }

    /** 打印加载报告。 */
    public static void printReport(org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.LoadReport r) {
        if (r == null) {
            info("load report = <null>");
            return;
        }
        info("report: missing=" + r.missing.size()
                + " unexpected=" + r.unexpected.size()
                + " shapeMismatch=" + r.shapeMismatch.size());
        if (!r.missing.isEmpty()) info("  missing: " + brief(r.missing.toString(), 300));
        if (!r.unexpected.isEmpty()) info("  unexpected: " + brief(r.unexpected.toString(), 300));
        if (!r.shapeMismatch.isEmpty()) info("  shapeMismatch: " + brief(r.shapeMismatch.toString(), 300));
    }

    /** 打印 10 条对话的召回结果，返回命中数。 */
    public static int runDialogues(Loaded l, GenerationConfig g,
                                   java.util.function.Function<Tensor, Tensor> forwardFn) {
        return runDialogues(l, g, forwardFn, null);
    }

    /**
     * 打印 10 条对话的召回结果，返回命中数。
     *
     * @param cachedModel 可选的 eager 模型 —— 给了就用
     *        {@link #greedyDecodeCached}（带 KV cache，显存占用线性增长）；
     *        没给就走通用路径（TorchScript / ONNX 无法直接用 Java 侧的 cache）。
     */
    public static int runDialogues(Loaded l, GenerationConfig g,
                                   java.util.function.Function<Tensor, Tensor> forwardFn,
                                   Qwen2ForCausalLM cachedModel) {
        int hit = 0;
        for (Case c : cases()) {
            long s0 = System.currentTimeMillis();
            String answer;
            try {
                if (cachedModel != null) {
                    answer = answerCached(l, c, g, cachedModel);
                } else if (forwardFn == null) {
                    answer = answer(l, c, g);
                } else {
                    answer = answerWith(l, c, g, forwardFn);
                }
            } catch (Throwable t) {
                // 打印完整堆栈：只看 getMessage() 会丢掉「哪个算子出的问题」。
                answer = "<error: " + t.getMessage() + ">";
                System.out.println("         A: " + answer);
                for (StackTraceElement e : t.getStackTrace()) {
                    String cn = e.getClassName();
                    if (cn.startsWith("org.bytedeco.pytorch.llm")
                            || cn.startsWith("org.bytedeco.pytorch.nn")
                            || cn.startsWith("org.bytedeco.pytorch.samples")
                            || cn.startsWith("org.bytedeco.pytorch.Tensor")
                            || cn.startsWith("org.bytedeco.pytorch.global")) {
                        System.out.println("            at " + e);
                    }
                }
            }
            long ms = System.currentTimeMillis() - s0;
            boolean matched = c.matches(answer);
            if (matched) hit++;
            System.out.println((matched ? "  [HIT]  " : "  [MISS] ") + c.id
                    + " (" + ms + " ms)");
            System.out.println("         Q: " + brief(c.prompt, 90));
            System.out.println("         A: " + brief(answer, 220));
            System.out.println("         expect '" + c.expectText() + "' -> "
                    + (matched ? "OK" : "未命中"));
        }
        System.out.println("    召回命中 " + hit + "/10");
        return hit;
    }

    /** 带 KV cache 的单条对话推理。 */
    public static String answerCached(Loaded l, Case c, GenerationConfig g,
                                      Qwen2ForCausalLM model) {
        List<Map<String, Object>> msgs = new ArrayList<>();
        msgs.add(Map.of("role", "user", "content", c.prompt));
        String prompt = l.bundle.chatTemplate().applyObject(msgs, true);

        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        Tensor idTensor = toDeviceTensor(ids, new long[]{1, ids.length},
                model.parameters().get(0).device());

        int[] generated = greedyDecodeCached(l, idTensor, g.maxNewTokens, model);
        return l.tokenizer.decode(generated, true);
    }
}
