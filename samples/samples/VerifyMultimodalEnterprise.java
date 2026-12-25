/*
 * Enterprise verification suite for the multimodal (VL) pipeline.
 *
 * Covers:
 *   A. Checkpoint layout detection (vision tower + merger flavour)
 *   B. Model loading: every HF tensor must bind (no missing / no unexpected)
 *   C. Vision tower forward: patch counts, visual-token counts
 *   D. Image-token expansion: the <|image_pad|> count must equal the number
 *      of merged visual tokens (this is what makes the merge land correctly)
 *   E. Vision-feature merging: the logits must actually change when the image
 *      changes (proving the vision tower is wired into the LM, not ignored)
 *   F. End-to-end multimodal generation
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForMultimodalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.loading.VisionCheckpointLayout;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.llm.transformers.vision.QwenVisionTower;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class VerifyMultimodalEnterprise {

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
        Path dir = Path.of(args.length > 0 ? args[0] : "models/_synthetic_qwen2vl");
        System.out.println("Checkpoint: " + dir.toAbsolutePath());

        section("A. checkpoint layout detection");
        VisionCheckpointLayout.Layout layout = VisionCheckpointLayout.detect(dir);
        check("layout/vision-tower", layout.hasVisionTower(), "hasVisionTower=" + layout.hasVisionTower());
        check("layout/merger-qwen2", layout.merger() == QwenVisionTower.Merger.QWEN2,
                "merger=" + layout.merger());
        check("layout/patch-embed-conv3d",
                layout.patchEmbed() == QwenVisionTower.PatchEmbed.CONV3D_PROJ,
                "patchEmbed=" + layout.patchEmbed());

        section("B. model loading");
        PretrainedConfig cfg = PretrainedConfig.fromFile(dir.resolve("config.json"));
        check("config/has-vision", cfg.hasVisionConfig(), "hasVisionConfig=" + cfg.hasVisionConfig());
        check("config/vision-hidden", cfg.visionHiddenSize() == 32,
                "visionHiddenSize=" + cfg.visionHiddenSize());
        check("config/vision-depth", cfg.visionDepth() == 2, "visionDepth=" + cfg.visionDepth());
        check("config/vision-merge", cfg.visionSpatialMergeSize() == 2,
                "merge=" + cfg.visionSpatialMergeSize());
        check("config/image-token-id", cfg.imageTokenId() == 151655,
                "imageTokenId=" + cfg.imageTokenId());

        AutoModelForMultimodalLM.LoadOptions opts = new AutoModelForMultimodalLM.LoadOptions();
        opts.strict = false;
        AutoModelForMultimodalLM.Bundle bundle = AutoModelForMultimodalLM.fromDirectory(dir, opts);

        check("load/model-type",
                bundle.model() instanceof QwenVLForConditionalGeneration,
                "model=" + bundle.model().getClass().getSimpleName());

        var report = bundle.loadReport();
        System.out.println("    report: " + report);
        check("load/no-missing", report.missing.isEmpty(),
                "missing=" + report.missing.size() + " " + firstN(report.missing, 8));
        check("load/no-unexpected", report.unexpected.isEmpty(),
                "unexpected=" + report.unexpected.size() + " " + firstN(report.unexpected, 8));
        check("load/no-shape-mismatch", report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + report.shapeMismatch.size() + " " + firstN(report.shapeMismatch, 8));
        check("load/all-bound", report.matchedCount() >= 53,
                "matched=" + report.matchedCount());

        section("C. processor & image-token expansion");
        Processor proc = bundle.processor();
        check("processor/type", proc instanceof org.bytedeco.pytorch.llm.transformers.processor.QwenVLProcessor,
                "processor=" + (proc == null ? "null" : proc.getClass().getSimpleName()));

        QwenVLForConditionalGeneration vl = (QwenVLForConditionalGeneration) bundle.model();
        QwenVisionTower tower = vl.visual();
        check("tower/merger", tower.mergerKind() == QwenVisionTower.Merger.QWEN2,
                "merger=" + tower.mergerKind());

        // Two synthetic images of different sizes.
        Tensor imgA = syntheticImage(112, 112);
        Tensor imgB = syntheticImage(224, 168);

        Processor.ProcessorOutput outA = proc.process(
                Processor.ProcessingInput.ofImages("describe", List.of(imgA)));
        Processor.ProcessorOutput outB = proc.process(
                Processor.ProcessingInput.ofImages("describe", List.of(imgB)));

        check("proc/pixel-values", outA.pixelValues() != null && outA.pixelValues().defined(),
                "shape=" + (outA.pixelValues() == null ? "null"
                        : java.util.Arrays.toString(outA.pixelValues().shape())));
        check("proc/grid", outA.imageGridTHW() != null && outA.imageGridTHW().defined(),
                "grid=" + (outA.imageGridTHW() == null ? "null"
                        : java.util.Arrays.toString(outA.imageGridTHW().shape())));

        // The number of image tokens in inputIds must equal the number of
        // merged visual tokens the tower produces.
        int imageTokenId = cfg.imageTokenId();
        int tokensA = countToken(outA.inputIds(), imageTokenId);
        int tokensB = countToken(outB.inputIds(), imageTokenId);

        Tensor visionA = tower.forward(outA.pixelValues(), outA.imageGridTHW());
        Tensor visionB = tower.forward(outB.pixelValues(), outB.imageGridTHW());

        System.out.println("    imageA: tokens=" + tokensA + " vision=" + visionA.size(0));
        System.out.println("    imageB: tokens=" + tokensB + " vision=" + visionB.size(0));

        check("merge/count-match-A", tokensA == visionA.size(0),
                "tokens=" + tokensA + " vision=" + visionA.size(0));
        check("merge/count-match-B", tokensB == visionB.size(0),
                "tokens=" + tokensB + " vision=" + visionB.size(0));
        check("vision/finite", isFinite(visionA), "shape="
                + java.util.Arrays.toString(visionA.shape()));
        check("vision/out-dim", visionA.size(1) == cfg.hiddenSize(),
                "outDim=" + visionA.size(1) + " hidden=" + cfg.hiddenSize());

        section("D. vision features reach the language model");
        long[][] ids = new long[1][(int) outA.inputIds().size(1)];
        for (int i = 0; i < ids[0].length; i++) ids[0][i] = outA.inputIds().get(i).item_long();
        Tensor idsTensor = org.bytedeco.pytorch.global.torch.tensor(ids);

        Tensor logitsA = vl.forward(idsTensor, null, outA.pixelValues(), outA.imageGridTHW());
        Tensor logitsNoImage = vl.forward(idsTensor, null, null, null);

        check("forward/logits-shape", logitsA.size(0) == 1 && logitsA.size(1) == ids[0].length,
                "shape=" + java.util.Arrays.toString(logitsA.shape()));

        double diff = maxAbsDiff(logitsA, logitsNoImage);
        System.out.println("    maxAbsDiff(image vs no-image) = " + diff);
        check("forward/image-affects-logits", diff > 1e-6,
                "diff=" + diff + " (must be > 0: the vision tower must be merged)");

        // Two different images must produce different logits.
        Tensor logitsB = vl.forward(idsTensor, null, outB.pixelValues(), outB.imageGridTHW());
        double diffAB = maxAbsDiff(logitsA, logitsB);
        System.out.println("    maxAbsDiff(imageA vs imageB) = " + diffAB);
        check("forward/different-images-differ", diffAB > 1e-6, "diff=" + diffAB);

        section("E. end-to-end multimodal generation");
        GenerationConfig g = GenerationConfig.builder().maxNewTokens(8).doSample(false).build();
        String text = bundle.generateMultimodal("describe", List.of(imgA), g);
        System.out.println("    generated: '" + text + "'");
        check("generate/non-empty", text != null && !text.trim().isEmpty(), "text='" + text + "'");

        section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    // ------------------------------------------------------------------

    static Tensor syntheticImage(int h, int w) {
        float[] data = new float[3 * h * w];
        for (int c = 0; c < 3; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    data[c * h * w + y * w + x] = (float) (((x * 7 + y * 13 + c * 29) % 255) / 255.0);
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
        for (long i = 0; i < Math.min(t.numel(), 5000); i++) {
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
