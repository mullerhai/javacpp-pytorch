/*
 * Qwen2.5-VL → PT（TorchScript JIT）导出 + 回读推理验证。
 *
 * <p>验证内容：
 * <ol>
 *   <li>把 Qwen2.5-VL trace 成 TorchScript 模块并保存成 .pt；</li>
 *   <li>回读 .pt，做<b>真实前向推理</b>，与 eager 的 logits 数值比对；</li>
 *   <li>跑 10 条不同对话（文本 / 图像 / 视频），检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenVLPT \
 *       models/Qwen_Qwen2.5-VL-3B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.onnx.ONNXExporter;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenVLPT {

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
        if (outDir == null) outDir = dir.resolve("export/pt");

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
        Tensor mask = po.attentionMask();

        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = vl.forward(inputIds, mask, pixelValues, gridTHW);
        System.out.println("    eager logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + (System.currentTimeMillis() - t0) + " ms)");
        check("eager/finite", QwenVLExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // C. 导出 PT（TorchScript JIT）
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("C. 导出 PT（TorchScript JIT）");
        Files.createDirectories(outDir);
        Path ptPath = outDir.resolve("qwen2_5_vl_jit.pt");

        long t1 = System.currentTimeMillis();
        JitModule jm = ONNXExporter.script(vl,
                new Tensor[]{inputIds, mask, pixelValues, gridTHW}, "QwenVLExport");
        long traceMs = System.currentTimeMillis() - t1;
        jm.save(ptPath.toAbsolutePath().toString());
        long size = Files.size(ptPath);
        System.out.println("    pt = " + ptPath.toAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, trace " + traceMs + " ms)");
        check("pt/file-exists", size > 0, "bytes=" + size);

        // ------------------------------------------------------------------
        // D. 回读 PT + 真实推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("D. PT 回读 + 真实推理");
        try {
            long t2 = System.currentTimeMillis();
            JitModule reloaded = ModelLoader.loadJit(ptPath.toFile());
            System.out.println("    reload = " + (System.currentTimeMillis() - t2) + " ms");

            long t3 = System.currentTimeMillis();
            Tensor ptLogits = forwardJit(reloaded, inputIds, mask, pixelValues, gridTHW);
            System.out.println("    pt logits = " + java.util.Arrays.toString(ptLogits.shape())
                    + "  (" + (System.currentTimeMillis() - t3) + " ms)");

            double diff = QwenVLExportSupport.maxAbsDiff(eagerLogits, ptLogits);
            System.out.println("    maxAbsDiff(eager, pt) = " + diff);
            check("pt/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), ptLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " pt=" + java.util.Arrays.toString(ptLogits.shape()));
            check("pt/numeric-match", diff < 1e-2, "diff=" + diff);
            check("pt/finite", QwenVLExportSupport.isFinite(ptLogits), "");
        } catch (Throwable t) {
            check("pt/reload-infer", false, String.valueOf(t.getMessage()));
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

    /** 调用 TorchScript 模块前向。 */
    static Tensor forwardJit(JitModule jm, Tensor ids, Tensor mask,
                             Tensor pixels, Tensor grid) {
        IValueVector iv = new IValueVector();
        iv.push_back(new IValue(ids));
        iv.push_back(new IValue(mask));
        iv.push_back(new IValue(pixels));
        iv.push_back(new IValue(grid));
        IValue out = jm.forward(iv);
        if (out.isTuple()) {
            org.bytedeco.pytorch.c10.Tuple t = out.toTuple();
            return t.elements().get(0).toTensor();
        }
        return out.toTensor();
    }
}
