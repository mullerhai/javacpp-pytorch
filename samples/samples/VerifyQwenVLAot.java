/*
 * Qwen2.5-VL → AOT（TorchScript 归档 / AOTInductor）导出 + 回读推理验证。
 *
 * <p>验证内容：
 * <ol>
 *   <li>用真实的 Qwen2.5-VL checkpoint（3B）导出 AOT 归档（.pt）；</li>
 *   <li>回读 AOT 归档，做<b>真实前向推理</b>，与 eager 的 logits 数值比对；</li>
 *   <li>跑 10 条不同对话（文本 / 图像 / 视频），检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenVLAot \
 *       models/Qwen_Qwen2.5-VL-3B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.aot.AOTExporter;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenVLAot {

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

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen_Qwen2.5-VL-3B-Instruct");
        String deviceArg = "auto";
        int maxNew = 48;
        int imgSize = 336;
        Path outDir = null;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--image-size": imgSize = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/aot");

        System.out.println("Checkpoint: " + dir.toAbsolutePath());
        System.out.println("Output    : " + outDir.toAbsolutePath());
        if (!QwenVLExportSupport.hasCheckpoint(dir)) {
            System.out.println("!! checkpoint 不完整，退出。");
            System.exit(2);
        }
        String device = QwenVLExportSupport.resolveDevice(deviceArg);
        System.out.println("Device    : " + device);

        // ------------------------------------------------------------------
        // A. 加载
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("A. 加载真实 checkpoint 到 " + device);
        QwenVLExportSupport.Loaded l = QwenVLExportSupport.load(dir, device);
        QwenVLExportSupport.info("load = " + (l.loadMs / 1000.0) + " s");
        QwenVLExportSupport.printReport(l.report);
        check("load/no-missing", l.report.missing.isEmpty(),
                "missing=" + l.report.missing.size());
        check("load/tokenizer", l.tokenizer != null,
                "vocabSize=" + (l.tokenizer == null ? -1 : l.tokenizer.vocabSize()));

        QwenVLForConditionalGeneration vl = l.model;

        // ------------------------------------------------------------------
        // B. 示例输入 + eager 基准
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("B. 示例输入 + eager 基准");
        Tensor img = QwenVLExportSupport.syntheticImage(imgSize, imgSize);
        String imgPrompt = "<|vision_start|><|image_pad|><|vision_end|>描述这张图片。";
        Processor.ProcessorOutput po = l.processor.process(
                Processor.ProcessingInput.ofImages(imgPrompt, List.of(img)));
        Tensor inputIds = po.inputIds();
        Tensor pixelValues = po.pixelValues();
        Tensor gridTHW = po.imageGridTHW();
        System.out.println("    inputIds = " + java.util.Arrays.toString(inputIds.shape())
                + "  pixels = " + java.util.Arrays.toString(pixelValues.shape()));

        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = vl.forward(inputIds, po.attentionMask(), pixelValues, gridTHW);
        System.out.println("    eager logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + (System.currentTimeMillis() - t0) + " ms)");
        check("eager/finite", QwenVLExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // C. 导出 AOT
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("C. 导出 AOT（TorchScript 归档）");
        Files.createDirectories(outDir);
        Path aotPath = outDir.resolve("qwen2_5_vl_aot.pt");

        AOTExporter.Options opt = new AOTExporter.Options();
        opt.device = AOTExporter.Device.parse(device);
        opt.freeze = true;
        opt.optimize = false;
        opt.mobile = false;   // 标准 .pt 归档，Python 的 torch.jit.load 也能读
        opt.debugInfo = false;

        long t1 = System.currentTimeMillis();
        long bytes = AOTExporter.export(vl,
                new Tensor[]{inputIds, po.attentionMask(), pixelValues, gridTHW},
                opt, aotPath.toFile());
        long exportMs = System.currentTimeMillis() - t1;
        System.out.println("    aot = " + aotPath.toAbsolutePath()
                + "  (" + (bytes / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("aot/file-exists", Files.isRegularFile(aotPath) && bytes > 0, "bytes=" + bytes);

        // ------------------------------------------------------------------
        // D. 回读 AOT + 真实推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("D. AOT 回读 + 真实推理");
        try {
            long t2 = System.currentTimeMillis();
            JitModule jm = AOTExporter.load(aotPath.toFile());
            long loadMs = System.currentTimeMillis() - t2;
            System.out.println("    reload = " + loadMs + " ms");

            long t3 = System.currentTimeMillis();
            Tensor aotLogits = forwardJit(jm, inputIds, po.attentionMask(),
                    pixelValues, gridTHW);
            long inferMs = System.currentTimeMillis() - t3;
            System.out.println("    aot logits = " + java.util.Arrays.toString(aotLogits.shape())
                    + "  (" + inferMs + " ms)");

            double diff = QwenVLExportSupport.maxAbsDiff(eagerLogits, aotLogits);
            System.out.println("    maxAbsDiff(eager, aot) = " + diff);
            check("aot/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), aotLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " aot=" + java.util.Arrays.toString(aotLogits.shape()));
            check("aot/numeric-match", diff < 1e-2, "diff=" + diff);
            check("aot/finite", QwenVLExportSupport.isFinite(aotLogits), "");
        } catch (Throwable t) {
            check("aot/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        // ------------------------------------------------------------------
        // E. 10 条对话推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("E. 10 条对话推理（tokenizer = checkpoint 的）");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();

        int hit = 0;
        for (QwenVLExportSupport.Case c : QwenVLExportSupport.cases()) {
            long s0 = System.currentTimeMillis();
            String answer;
            try {
                if ("image".equals(c.kind)) {
                    answer = QwenVLExportSupport.answer(l, c, img, g);
                } else {
                    answer = QwenVLExportSupport.answer(l, c, img, g);
                }
            } catch (Throwable t) {
                answer = "<error: " + t.getMessage() + ">";
            }
            long ms = System.currentTimeMillis() - s0;
            boolean matched = answer != null && answer.contains(c.expect);
            if (matched) hit++;
            System.out.println((matched ? "  [HIT]  " : "  [MISS] ") + c.id
                    + " (" + ms + " ms)");
            System.out.println("         Q: " + QwenVLExportSupport.brief(c.prompt, 90));
            System.out.println("         A: " + QwenVLExportSupport.brief(answer, 220));
            System.out.println("         expect '" + c.expect + "' -> " + (matched ? "OK" : "未命中"));
        }
        System.out.println("    召回命中 " + hit + "/10");
        check("dialogue/recall", hit >= 7, "hit=" + hit + "/10");

        QwenVLExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    /** 调用回读后的 TorchScript 模块做前向。 */
    static Tensor forwardJit(JitModule jm, Tensor ids, Tensor mask,
                             Tensor pixels, Tensor grid) {
        // 回读后的模块 forward 签名与 eager 一致：4 个输入。
        org.bytedeco.pytorch.IValueVector iv =
                new org.bytedeco.pytorch.IValueVector();
        iv.push_back(new org.bytedeco.pytorch.IValue(ids));
        iv.push_back(new org.bytedeco.pytorch.IValue(mask));
        iv.push_back(new org.bytedeco.pytorch.IValue(pixels));
        iv.push_back(new org.bytedeco.pytorch.IValue(grid));

        org.bytedeco.pytorch.IValue out = jm.forward(iv);
        if (out.isTuple()) {
            org.bytedeco.pytorch.c10.Tuple t = out.toTuple();
            return t.elements().get(0).toTensor();
        }
        return out.toTensor();
    }
}
