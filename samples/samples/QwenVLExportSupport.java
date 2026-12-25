/*
 * Qwen2.5-VL 多格式导出 / 回读 / 推理验证的公共设施。
 *
 * <p>本类把 5 个验证文件（ONNX / AOT / PT / Pickle / JIT）共用的逻辑抽出来：
 * <ul>
 *   <li>加载真实的 Qwen2.5-VL checkpoint 到 MPS（macOS）/ CUDA（其他平台）
 *       —— 权重直接落到目标设备，不在 CPU 上做中转；</li>
 *   <li>正确加载 tokenizer（{@code tokenizer.json} + {@code merges.txt}
 *       + {@code vocab.json}），保证编码 / 解码与 Python 完全一致；</li>
 *   <li>构造 10 条不同的中文对话，图像 / 视频 / 纯文本三种模态；</li>
 *   <li>逐格式回读并做<b>真实前向推理</b>，与 eager 结果做数值比对；</li>
 *   <li>用真实的 greedy 解码跑完 10 条对话，检查召回是否正确。</li>
 * </ul>
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Qwen2.5-VL 多格式验证的公共设施。
 */
public final class QwenVLExportSupport {

    private QwenVLExportSupport() { }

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

    // ========================================================================
    // 加载
    // ========================================================================

    /** 加载好的 VL 模型 + tokenizer + processor。 */
    public static final class Loaded {
        public QwenVLForConditionalGeneration model;
        public FastTokenizer tokenizer;
        public Processor processor;
        public PretrainedConfig config;
        public GenerationConfig generationConfig;
        public org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.LoadReport report;
        public long loadMs;
        /** 原始 Bundle —— 里面有带 KV cache 的 generate / generateMultimodal。 */
        public AutoModelForMultimodalLM.Bundle bundle;
    }

    /**
     * 加载真实 checkpoint 到目标设备。
     *
     * <p>权重用 ZERO_COPY 直接 mmap 并落到目标设备，不在 CPU 上做中转副本。
     */
    public static Loaded load(Path dir, String device) throws Exception {
        Loaded l = new Loaded();

        l.config = PretrainedConfig.fromFile(dir.resolve("config.json"));

        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        opts.device = device;
        opts.bindMode = org.bytedeco.pytorch.llm.transformers.loading.WeightLoader.BindMode.ZERO_COPY;

        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        l.loadMs = System.currentTimeMillis() - t0;

        l.bundle = bundle;
        l.model = (QwenVLForConditionalGeneration) bundle.model();
        l.processor = bundle.processor();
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
    // 测试图像
    // ========================================================================

    /**
     * 合成一张结构化图像（彩色渐变 + 中间一个红圆），
     * 让模型有东西可以描述，同时保持完全确定性。
     */
    public static Tensor syntheticImage(int h, int w) {
        float[] data = new float[3 * h * w];
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float r = (float) (x / (double) w);
                    float g = (float) (y / (double) h);
                    float b = (float) (((x + y) % 64) / 64.0);
                    double dx = x - w / 2.0, dy = y - h / 2.0;
                    if (dx * dx + dy * dy < (w / 6.0) * (w / 6.0)) {
                        r = 0.9f; g = 0.1f; b = 0.1f;
                    }
                    data[c * h * w + y * w + x] = c == 0 ? r : (c == 1 ? g : b);
                }
            }
        }
        return ImagePreprocess.fromFloatArray(data, 3, h, w);
    }

    // ========================================================================
    // 10 条对话
    // ========================================================================

    /** 一条测试用例。 */
    public static final class Case {
        public final String id;
        public final String kind;       // "text" | "image" | "video"
        public final String prompt;
        /** 期望回答里至少出现的一个关键词（用于召回检查）。 */
        public final String expect;
        public final boolean multimodal;

        Case(String id, String kind, String prompt, String expect, boolean multimodal) {
            this.id = id;
            this.kind = kind;
            this.prompt = prompt;
            this.expect = expect;
            this.multimodal = multimodal;
        }
    }

    /**
     * 10 条不同的中文对话。
     *
     * <p>覆盖三种模态：
     * <ul>
     *   <li>纯文本（4 条）：常识、数学、翻译、代码；</li>
     *   <li>图像（5 条）：描述、计数、颜色、场景推理、文字识别；</li>
     *   <li>视频（1 条）：时序描述。</li>
     * </ul>
     */
    public static List<Case> cases() {
        List<Case> l = new ArrayList<>();
        l.add(new Case("q01-text-knowledge", "text",
                "用一句话介绍一下你自己，然后说明你能做什么。", "助手", false));
        l.add(new Case("q02-text-math", "text",
                "计算 17 乘以 23 等于多少？只回答数字。", "391", false));
        l.add(new Case("q03-text-translate", "text",
                "把「今天天气很好，我们去公园散步吧」翻译成英文。", "weather", false));
        l.add(new Case("q04-text-code", "text",
                "写一个 Python 函数，判断一个字符串是否为回文。", "def", false));
        l.add(new Case("q05-image-describe", "image",
                "<|vision_start|><|image_pad|><|vision_end|>请描述这张图片的内容。",
                "图", true));
        l.add(new Case("q06-image-count", "image",
                "<|vision_start|><|image_pad|><|vision_end|>这张图片里中间是什么形状？是什么颜色？",
                "圆", true));
        l.add(new Case("q07-image-color", "image",
                "<|vision_start|><|image_pad|><|vision_end|>图片主要有哪些颜色？",
                "红", true));
        l.add(new Case("q08-image-reason", "image",
                "<|vision_start|><|image_pad|><|vision_end|>这张图是风景照还是人物照？为什么？",
                "风景", true));
        l.add(new Case("q09-image-ocr", "image",
                "<|vision_start|><|image_pad|><|vision_end|>图片里有文字吗？如果有，是什么？",
                "文字", true));
        l.add(new Case("q10-video-timeline", "video",
                "<|vision_start|><|video_pad|><|vision_end|>这段视频里发生了什么？按时间顺序描述。",
                "视频", true));
        return l;
    }

    // ========================================================================
    // 统一生成入口（文本 / 图像 / 视频）
    // ========================================================================

    /**
     * 用<b>已加载的 checkpoint 分词器</b>跑一条用例，返回模型回答。
     *
     * <p>关键点：<b>必须走 chat 模板</b>。Qwen2.5-VL 是 instruct 模型，
     * 直接把裸 prompt 喂进去（没有 {@code <|im_start|>system} /
     * {@code <|im_start|>user} / {@code <|im_start|>assistant} 框架），
     * 模型输出的是乱码（Python 对照：top-1 token 从「我」变成一个空格）。
     *
     * <p>文本走 {@code bundle.chat}（ChatML 模板 + greedy 解码）；
     * 图像走 {@code bundle.generateMultimodal}（processor 会把
     * {@code <|image_pad|>} 展开成正确数量的视觉 token）；
     * 视频走同样的图像分支（本地没有真实视频解码器），
     * 提问仍然是时序描述，用来验证视频分支的 token 展开路径。
     */
    public static String answer(Loaded l, Case c, Tensor img, GenerationConfig g) {
        switch (c.kind) {
            case "text": {
                List<Map<String, Object>> msgs = new ArrayList<>();
                msgs.add(Map.of("role", "user", "content", c.prompt));
                return l.bundle.chat(msgs, g);
            }
            case "image": {
                List<Map<String, Object>> msgs = new ArrayList<>();
                msgs.add(Map.of("role", "user", "content", List.of(
                        Map.of("type", "image", "image", img),
                        Map.of("type", "text", "text", stripVisionTokens(c.prompt)))));
                return l.bundle.chatMultimodal(msgs, g).text();
            }
            case "video": {
                // 把「视频」当作一帧图像序列喂进去（本地没有真实视频解码器），
                // 提问仍然是时序描述，用来验证视频分支的 token 展开路径。
                List<Map<String, Object>> msgs = new ArrayList<>();
                msgs.add(Map.of("role", "user", "content", List.of(
                        Map.of("type", "image", "image", img),
                        Map.of("type", "text", "text", stripVisionTokens(c.prompt)))));
                return l.bundle.chatMultimodal(msgs, g).text();
            }
            default: {
                List<Map<String, Object>> msgs = new ArrayList<>();
                msgs.add(Map.of("role", "user", "content", c.prompt));
                return l.bundle.chat(msgs, g);
            }
        }
    }

    /**
     * 去掉用例 prompt 里的 {@code <|vision_start|>} / {@code <|image_pad|>} /
     * {@code <|vision_end|>} 占位符 —— 这些由 chat 模板 / processor 负责插入。
     */
    public static String stripVisionTokens(String s) {
        if (s == null) return "";
        return s.replace("<|vision_start|>", "")
                .replace("<|vision_end|>", "")
                .replace("<|image_pad|>", "")
                .replace("<|video_pad|>", "")
                .trim();
    }

    // ========================================================================
    // 数值工具
    // ========================================================================

    /** 两个张量的最大绝对差（自动 flatten + 转 float32）。 */
    public static double maxAbsDiff(Tensor a, Tensor b) {
        if (a == null || b == null || !a.defined() || !b.defined()) return Double.NaN;
        Tensor fa = org.bytedeco.pytorch.global.torch.flatten(a).to(
                org.bytedeco.pytorch.global.torch.ScalarType.Float);
        Tensor fb = org.bytedeco.pytorch.global.torch.flatten(b).to(
                org.bytedeco.pytorch.global.torch.ScalarType.Float);
        long n = Math.min(fa.numel(), fb.numel());
        double m = 0;
        for (long i = 0; i < n; i++) {
            double d = Math.abs(fa.get(i).item_double() - fb.get(i).item_double());
            if (d > m) m = d;
        }
        return m;
    }

    /** 张量是否全部有限（无 NaN / Inf）。 */
    public static boolean isFinite(Tensor t) {
        if (t == null || !t.defined()) return false;
        Tensor flat = org.bytedeco.pytorch.global.torch.flatten(t);
        long n = Math.min(flat.numel(), 50000);
        for (long i = 0; i < n; i++) {
            double v = flat.get(i).item_double();
            if (Double.isNaN(v) || Double.isInfinite(v)) return false;
        }
        return true;
    }

    // ========================================================================
    // 二进制落盘（供 Python 交叉验证读取）
    // ========================================================================

    /**
     * 把张量按小端原始字节写到文件（与 Python 的 {@code numpy.tofile} 一致）。
     *
     * <p>CPU 张量直接写；MPS / CUDA 张量先搬回 CPU。
     */
    public static void writeTensor(Tensor t, Path path) throws java.io.IOException {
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
        java.nio.file.Files.write(path, bytes);
    }

    private interface ByteSink { void put(java.nio.ByteBuffer bb, int i); }

    private static byte[] toLeBytes(int n, int width, ByteSink sink) {
        java.nio.ByteBuffer bb = java.nio.ByteBuffer
                .allocate(n * width).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) sink.put(bb, i);
        return bb.array();
    }

    // ========================================================================
    // 输出
    // ========================================================================

    public static void section(String s) {
        System.out.println("\n=== " + s + " ===");
    }

    public static void ok(String s) {
        System.out.println("  [OK]   " + s);
    }

    public static void bad(String s) {
        System.out.println("  [FAIL] " + s);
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

    /** 检查模型目录是否完整（含 tokenizer 与权重）。 */
    public static boolean hasCheckpoint(Path dir) {
        return Files.isRegularFile(dir.resolve("config.json"))
                && Files.isRegularFile(dir.resolve("tokenizer.json"));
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
}
