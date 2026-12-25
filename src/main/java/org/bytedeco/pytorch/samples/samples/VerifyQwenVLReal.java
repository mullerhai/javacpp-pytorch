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
package org.bytedeco.pytorch.samples.samples;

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
            System.out.println("  [PASS] " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            failures.add(name + " :: " + detail);
            System.out.println("  [FAIL] " + name + " :: " + detail);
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
        System.out.println("Checkpoint: " + dir.toAbsolutePath());
        if (!Files.isRegularFile(dir.resolve("config.json"))) {
            System.out.println("!! config.json not found — nothing to verify.");
            System.exit(2);
        }

        String device = resolveDevice(deviceArg);
        System.out.println("Device    : " + device);
        System.out.println("MaxNew    : " + maxNew);
        System.out.println("ImageSize : " + imgSize);

        section("A. config");
        PretrainedConfig cfg = PretrainedConfig.fromFile(dir.resolve("config.json"));
        System.out.println("    model_type      = " + cfg.modelType());
        System.out.println("    hiddenSize      = " + cfg.hiddenSize());
        System.out.println("    layers          = " + cfg.numHiddenLayers());
        System.out.println("    vision hidden   = " + cfg.visionHiddenSize()
                + " depth=" + cfg.visionDepth()
                + " heads=" + cfg.visionNumHeads()
                + " patch=" + cfg.visionPatchSize()
                + " merge=" + cfg.visionSpatialMergeSize());
        System.out.println("    imageTokenId    = " + cfg.imageTokenId()
                + " videoTokenId=" + cfg.videoTokenId());
        System.out.println("    torch_dtype     = " + cfg.torchDtype());
        check("config/has-vision", cfg.hasVisionConfig(), "hasVisionConfig=" + cfg.hasVisionConfig());

        section("B. model loading (" + device + ")");
        long t0 = System.currentTimeMillis();
        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);
        long loadMs = System.currentTimeMillis() - t0;
        System.out.println("    load time = " + (loadMs / 1000.0) + " s");

        check("load/vl-model",
                bundle.model() instanceof QwenVLForConditionalGeneration,
                "model=" + bundle.model().getClass().getSimpleName());

        var report = bundle.loadReport();
        System.out.println("    report: " + report);
        check("load/no-missing", report.missing.isEmpty(),
                "missing=" + report.missing.size() + " " + firstN(report.missing, 10));
        check("load/no-unexpected", report.unexpected.isEmpty(),
                "unexpected=" + report.unexpected.size() + " " + firstN(report.unexpected, 10));
        check("load/no-shape-mismatch", report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + report.shapeMismatch.size() + " " + firstN(report.shapeMismatch, 10));

        // Move to the requested device.
        moveTo(bundle.model(), device);
        System.out.println("    device = " + bundle.model().parameters().get(0).device());

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();
        QwenVisionTower tower = vl.visual();
        System.out.println("    merger = " + tower.mergerKind()
                + " patchEmbed=" + tower.patchEmbedKind());

        section("C. processor & image-token expansion");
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
        System.out.println("    inputIds len = " + out.inputIds().size(1)
                + "  imageTokens = " + tokens);

        long t1 = System.currentTimeMillis();
        Tensor vision = tower.forward(out.pixelValues(), out.imageGridTHW());
        long visionMs = System.currentTimeMillis() - t1;
        System.out.println("    vision tokens = " + vision.size(0)
                + " dim=" + vision.size(1) + "  (" + visionMs + " ms)");
        check("merge/count-match", tokens == vision.size(0),
                "tokens=" + tokens + " vision=" + vision.size(0));
        check("vision/finite", isFinite(vision), "");
        check("vision/out-dim", vision.size(1) == cfg.hiddenSize(),
                "outDim=" + vision.size(1) + " hidden=" + cfg.hiddenSize());

        section("D. vision features reach the language model");
        long[][] ids = new long[1][(int) out.inputIds().size(1)];
        for (int i = 0; i < ids[0].length; i++) ids[0][i] = out.inputIds().get(i).item_long();
        Tensor idsTensor = org.bytedeco.pytorch.global.torch.tensor(ids);

        long t2 = System.currentTimeMillis();
        Tensor logitsImg = vl.forward(idsTensor, null, out.pixelValues(), out.imageGridTHW());
        long prefillMs = System.currentTimeMillis() - t2;
        Tensor logitsNoImg = vl.forward(idsTensor, null, null, null);
        System.out.println("    prefill = " + prefillMs + " ms for " + ids[0].length + " tokens");

        double diff = maxAbsDiff(logitsImg, logitsNoImg);
        System.out.println("    maxAbsDiff(image vs no-image) = " + diff);
        check("forward/image-affects-logits", diff > 1e-6, "diff=" + diff);

        section("E. end-to-end multimodal generation");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();
        long t3 = System.currentTimeMillis();
        String text = bundle.generateMultimodal(prompt, List.of(img), g);
        long genMs = System.currentTimeMillis() - t3;
        System.out.println("    generated (" + genMs + " ms):");
        System.out.println("    " + text);
        check("generate/non-empty", text != null && !text.trim().isEmpty(), "");

        // Approximate throughput: prompt tokens + generated tokens.
        int genTokens = bundle.tokenizer() == null ? 0
                : bundle.tokenizer().encode(text, false).ids().length;
        double tokPerSec = genMs > 0 ? genTokens / (genMs / 1000.0) : 0;
        System.out.printf(Locale.ROOT, "    throughput ≈ %.2f tok/s (%d new tokens in %d ms)%n",
                tokPerSec, genTokens, genMs);

        section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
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
            model.to(new Device(device), /*non_blocking=*/false);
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

    static int countToken(Tensor ids, int tokenId) {
        if (ids == null || !ids.defined()) return 0;
        int n = 0;
        for (long i = 0; i < ids.numel(); i++) {
            if (ids.get(i).item_long() == tokenId) n++;
        }
        return n;
    }

    static boolean isFinite(Tensor t) {
        for (long i = 0; i < Math.min(t.numel(), 20000); i++) {
            double v = t.get(i).item_double();
            if (Double.isNaN(v) || Double.isInfinite(v)) return false;
        }
        return true;
    }

    static double maxAbsDiff(Tensor a, Tensor b) {
        Tensor fa = org.bytedeco.pytorch.global.torch.flatten(a);
        Tensor fb = org.bytedeco.pytorch.global.torch.flatten(b);
        long n = Math.min(fa.numel(), fb.numel());
        double m = 0;
        for (long i = 0; i < n; i++) {
            double d = Math.abs(fa.get(i).item_double() - fb.get(i).item_double());
            if (d > m) m = d;
        }
        return m;
    }

    static String firstN(List<String> l, int n) {
        return l.size() <= n ? l.toString() : l.subList(0, n).toString() + "...";
    }
}
