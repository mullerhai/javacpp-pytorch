/*
 * Real-checkpoint multimodal inference verification (Qwen2-VL / Qwen2.5-VL / Qwen3-VL).
 *
 * Unlike {@code VerifyMultimodalEnterprise} (which uses a tiny synthetic
 * checkpoint), this runner loads an <b>actual</b> VL checkpoint and verifies:
 *
 *   A. every HF tensor binds (no missing / unexpected / shape mismatch)
 *   B. the processor expands {@code <|image_pad|>} to the exact number of
 *      merged visual tokens
 *   C. the vision tower output reaches the language model (logits change when
 *      the image changes)
 *   D. end-to-end multimodal generation on the requested device (MPS by
 *      default on macOS, CUDA elsewhere, CPU only when explicitly asked)
 *   E. throughput (tok/s) for the prefill + decode phases
 *
 * Usage:
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenVLReal \
 *       models/Qwen_Qwen2.5-VL-3B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionTower;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class VerifyQwenVLReal {

    static int passed = 0, failed = 0;
    static final List<String> failures = new ArrayList<>();

    static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  [通过] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [失败] " + name + " :: " + detail);
        }
    }

    static void section(String s) {
        System.out.println("\n=== " + s + " ===");
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen_Qwen2.5-VL-3B-Instruct");
        String deviceArg = "auto";
        int maxNew = 64;
        int imgSize = 336;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--image-size": imgSize = Integer.parseInt(args[++i]); break;
                default: break;
            }
        }
        System.out.println("模型目录: " + dir.toAbsolutePath());
        if (!Files.isRegularFile(dir.resolve("config.json"))) {
            System.out.println("!! 找不到 config.json —— 无法验证。");
            System.exit(2);
        }

        String device = resolveDevice(deviceArg);
        System.out.println("运行设备: " + device);
        System.out.println("最大新词: " + maxNew);
        System.out.println("图像尺寸: " + imgSize);

        section("A. 配置解析");
        PretrainedConfig cfg = PretrainedConfig.fromFile(dir.resolve("config.json"));
        System.out.println("    模型类型       = " + cfg.modelType());
        System.out.println("    隐藏维度       = " + cfg.hiddenSize());
        System.out.println("    层数           = " + cfg.numHiddenLayers());
        System.out.println("    视觉隐藏维度   = " + cfg.visionHiddenSize()
                + " depth=" + cfg.visionDepth()
                + " heads=" + cfg.visionNumHeads()
                + " patch=" + cfg.visionPatchSize()
                + " merge=" + cfg.visionSpatialMergeSize());
        System.out.println("    图像 token id  = " + cfg.imageTokenId()
                + " videoTokenId=" + cfg.videoTokenId());
        System.out.println("    权重精度       = " + cfg.torchDtype());
        check("config/has-vision", cfg.hasVisionConfig(), "hasVisionConfig=" + cfg.hasVisionConfig());

        section("B. 模型加载 (" + device + ")");
        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        // Load the weights straight into the target device — no CPU staging.
        opts.device = device;
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        long loadMs = System.currentTimeMillis() - t0;
        System.out.println("    加载耗时 = " + (loadMs / 1000.0) + " 秒");

        check("load/vl-model",
                bundle.model() instanceof QwenVLForConditionalGeneration,
                "model=" + bundle.model().getClass().getSimpleName());

        var report = bundle.loadReport();
        System.out.println("    装载报告: " + report);
        check("load/no-missing", report.missing.isEmpty(),
                "missing=" + report.missing.size() + " " + firstN(report.missing, 10));
        check("load/no-unexpected", report.unexpected.isEmpty(),
                "unexpected=" + report.unexpected.size() + " " + firstN(report.unexpected, 10));
        check("load/no-shape-mismatch", report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + report.shapeMismatch.size() + " " + firstN(report.shapeMismatch, 10));

        // The model was already moved to the device during the load.
        System.out.println("    设备 = " + bundle.model().parameters().get(0).device());

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();
        QwenVisionTower tower = vl.visual();
        System.out.println("    合并器类型 = " + tower.mergerKind()
                + " patchEmbed=" + tower.patchEmbedKind());

        section("C. 处理器与图像 token 展开");
        Processor proc = bundle.processor();
        check("processor/loaded", proc != null,
                "processor=" + (proc == null ? "null" : proc.getClass().getSimpleName()));

        Tensor img = syntheticImage(imgSize, imgSize);
        String prompt = "<|vision_start|><|image_pad|><|vision_end|>描述这张图片。";

        Processor.ProcessorOutput out = proc.process(
                Processor.ProcessingInput.ofImages(prompt, List.of(img)));
        check("proc/pixel-values", out.pixelValues() != null && out.pixelValues().defined(),
                "shape=" + (out.pixelValues() == null ? "null"
                        : java.util.Arrays.toString(out.pixelValues().shape())));
        check("proc/grid", out.imageGridTHW() != null && out.imageGridTHW().defined(),
                "grid=" + (out.imageGridTHW() == null ? "null"
                        : java.util.Arrays.toString(out.imageGridTHW().shape())));

        int imageTokenId = cfg.imageTokenId();
        int tokens = countToken(out.inputIds(), imageTokenId);
        System.out.println("    输入 token 数 = " + out.inputIds().size(1)
                + "  imageTokens = " + tokens);

        long t1 = System.currentTimeMillis();
        Tensor vision = tower.forward(out.pixelValues(), out.imageGridTHW());
        long visionMs = System.currentTimeMillis() - t1;
        System.out.println("    视觉 token 数 = " + vision.size(0)
                + " dim=" + vision.size(1) + "  (" + visionMs + " ms)");
        check("merge/count-match", tokens == vision.size(0),
                "tokens=" + tokens + " vision=" + vision.size(0));
        check("vision/finite", isFinite(vision), "");
        check("vision/out-dim", vision.size(1) == cfg.hiddenSize(),
                "outDim=" + vision.size(1) + " hidden=" + cfg.hiddenSize());
        // 视觉特征用完即弃：它在 MPS 上占着显存，后面还要跑两次前向。
        vision.close();
        try {
            org.bytedeco.pytorch.global.torch.emptyCache();
        } catch (Throwable ignored) {
        }

        section("D. 视觉特征送达语言模型");
        // 把 ids 搬回 CPU 一次（.cpu()），而不是 70 次 get() ——
        // 每次 get() 都会创建一个 Tensor，在 MPS 上就是泄漏。
        Tensor flatIds = org.bytedeco.pytorch.global.torch.flatten(out.inputIds())
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Long).cpu();
        long[] ids = new long[(int) flatIds.numel()];
        org.bytedeco.javacpp.LongPointer idPtr = flatIds.data_ptr_long();
        idPtr.get(ids);
        flatIds.close();
        Tensor idsTensor = org.bytedeco.pytorch.global.torch.tensor(ids).reshape(
                new long[]{1, ids.length});

        long t2 = System.currentTimeMillis();
        System.out.println("    [探针] 开始带图前向, RSS=" + rss() + " MiB");
        Tensor logitsImg = vl.forwardNoGrad(idsTensor, null, out.pixelValues(), out.imageGridTHW());
        long prefillMs = System.currentTimeMillis() - t2;
        System.out.println("    [探针] 带图前向完成, RSS=" + rss() + " MiB");
        double diff;
        {
            // ★ 顺序至关重要：先 close 再 emptyCache。
            //   MPS 的缓存块是它自己分配的；如果还有活着的张量指向那些块，
            //   在 emptyCache() 期间释放它们会直接崩掉进程（SIGKILL，无栈）。
            // ★ R3 红线：logits 是 [1,70,151936] = 42 MB。两份同时驻留 MPS
            //   会挤爆 16GB 机器，所以第二个前向前先释放第一份。
            //   差值在设备上算，不要把两个 42MB 张量拷回 CPU。
            Tensor logitsNoImg = vl.forwardNoGrad(idsTensor, null, null, null);
            diff = maxAbsDiffOnDevice(logitsImg, logitsNoImg);
            logitsNoImg.close();
            logitsImg.close();
            try {
                org.bytedeco.pytorch.global.torch.emptyCache();
            } catch (Throwable ignored) {
            }
        }
        System.out.println("    预填充 = " + prefillMs + " 毫秒，处理 " + ids.length + " 个 token");
        System.out.println("    图像前后 logits 最大差 = " + diff);
        check("forward/image-affects-logits", diff > 1e-6, "diff=" + diff);
        try {
            org.bytedeco.pytorch.global.torch.emptyCache();
        } catch (Throwable ignored) {
        }

        section("E. 端到端多模态生成");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();
        long t3 = System.currentTimeMillis();
        String text = bundle.generateMultimodal(prompt, List.of(img), g);
        long genMs = System.currentTimeMillis() - t3;
        System.out.println("    生成结果 (" + genMs + " 毫秒):");
        System.out.println("    " + text);
        check("generate/non-empty", text != null && !text.trim().isEmpty(), "");

        // Approximate throughput: prompt tokens + generated tokens.
        int genTokens = bundle.tokenizer() == null ? 0
                : bundle.tokenizer().encode(text, false).ids().length;
        double tokPerSec = genMs > 0 ? genTokens / (genMs / 1000.0) : 0;
        System.out.printf(Locale.ROOT, "    吞吐 ≈ %.2f tok/s（%d 个新 token / %d 毫秒）%n",
                tokPerSec, genTokens, genMs);

        section("汇总");
        System.out.println("通过=" + passed + " 失败=" + failed);
        for (String f : failures) System.out.println("  失败 " + f);
        if (failed > 0) System.exit(1);
    }

    // ------------------------------------------------------------------

    static String resolveDevice(String arg) {
        if (!"auto".equals(arg)) return arg;
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("mac")) return "mps";
        if (System.getenv("CUDA_VISIBLE_DEVICES") != null) return "cuda";
        return "cpu";
    }

    static void moveTo(org.bytedeco.pytorch.nn.Module model, String device) {
        try {
            org.bytedeco.pytorch.Device d;
            switch (device) {
                case "mps": d = new org.bytedeco.pytorch.Device(
                        org.bytedeco.pytorch.global.torch.kMPS()); break;
                case "cuda": d = new org.bytedeco.pytorch.Device(
                        org.bytedeco.pytorch.global.torch.kCUDA()); break;
                default: d = new org.bytedeco.pytorch.Device(
                        org.bytedeco.pytorch.global.torch.kCPU()); break;
            }
            model.to(d, false);
        } catch (Throwable t) {
            System.out.println("    (device move skipped: " + t.getMessage() + ")");
        }
    }

    static Tensor syntheticImage(int h, int w) {
        float[] data = new float[3 * h * w];
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    // A colourful gradient plus a red "circle" in the middle so the
                    // model has something structured to look at.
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
        return org.bytedeco.pytorch.llm.vllm.multimodal.encoders.ImagePreprocess
                .fromFloatArray(data, 3, h, w);
    }

    /** 读出本进程的常驻集大小（MiB）。 */
    static String rss() {
        try {
            Process p = new ProcessBuilder("ps", "-o", "rss=", "-p",
                    String.valueOf(ProcessHandle.current().pid())).start();
            java.io.BufferedReader r = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream()));
            String line = r.readLine();
            if (line != null) return String.valueOf(Long.parseLong(line.trim()) / 1024);
        } catch (Exception ignored) {
        }
        return "?";
    }

    static int countToken(Tensor ids, int tokenId) {
        if (ids == null || !ids.defined()) return 0;
        // 逐元素 get() 每次都会创建一个 Tensor —— 在 MPS 上这就是泄漏。
        // 用一次相等比较 + 求和来计数。
        try {
            Tensor flat = ids.dim() > 1
                    ? org.bytedeco.pytorch.global.torch.flatten(ids)
                    : ids;
            Tensor eq = org.bytedeco.pytorch.global.torch.eq(flat,
                    new org.bytedeco.pytorch.Scalar(tokenId));
            double n = org.bytedeco.pytorch.global.torch.sum(eq.to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Float)).item_double();
            eq.close();
            return (int) n;
        } catch (Throwable t) {
            Tensor flat = ids.dim() > 1
                    ? org.bytedeco.pytorch.global.torch.flatten(ids)
                    : ids;
            int n = 0;
            for (long i = 0; i < flat.numel(); i++) {
                if (flat.get(i).item_long() == tokenId) n++;
            }
            return n;
        }
    }

    static boolean isFinite(Tensor t) {
        // ★ 逐元素 get() 会为每次调用创建一个新的 Tensor —— 20000 次就是
        //   20000 个泄漏的 MPS 张量，直接把 16GB 机器撑爆（CONSTRAINTS.md R3）。
        //   改成在设备上一次算完。
        try {
            Tensor flat = org.bytedeco.pytorch.global.torch.flatten(t);
            Tensor ok = org.bytedeco.pytorch.global.torch.isfinite(flat);
            // 全部有限 → min == 1；只要有一个非有限 → min == 0。
            double min = org.bytedeco.pytorch.global.torch.min(ok.to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Float)).item_double();
            flat.close();
            ok.close();
            return min == 1.0;
        } catch (Throwable e) {
            // 回退：只抽查前 2000 个元素。
            Tensor flat = org.bytedeco.pytorch.global.torch.flatten(t);
            for (long i = 0; i < Math.min(flat.numel(), 2000); i++) {
                double v = flat.get(i).item_double();
                if (Double.isNaN(v) || Double.isInfinite(v)) return false;
            }
            return true;
        }
    }

    static double maxAbsDiff(Tensor a, Tensor b) {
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

    /**
     * 计算两个 logits 张量的最大逐元素差，<b>在设备上完成</b>。
     *
     * <p>不用逐元素 get() 是因为那会把两个 42 MB 的张量从 MPS 拷回 CPU；
     * 而且 151 936 次 JNI 跨界调用本身就极慢。这里用一次减法 + 一次
     * {@code max}，结果只在最后取回一个标量。</p>
     */
    static double maxAbsDiffOnDevice(Tensor a, Tensor b) {
        try {
            Tensor d = org.bytedeco.pytorch.global.torch.sub(a, b).abs();
            Tensor m = org.bytedeco.pytorch.global.torch.max(d);
            double v = m.item_double();
            d.close();
            m.close();
            return v;
        } catch (Throwable t) {
            return maxAbsDiff(a, b);
        }
    }

    static String firstN(List<String> l, int n) {
        return l.size() <= n ? l.toString() : l.subList(0, n).toString() + "...";
    }
}
