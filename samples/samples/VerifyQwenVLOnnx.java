/*
 * Qwen2.5-VL → ONNX 导出 + 回读推理验证。
 *
 * <p>验证内容：
 * <ol>
 *   <li>用真实的 Qwen2.5-VL checkpoint（3B）导出 ONNX；</li>
 *   <li>ONNX 图<b>输入 / 输出都带 dynamic axes</b>
 *       （dim 0 = "batch"，序列维 = "seq" / "dynamic_N"），
 *       否则换一个 batch / 序列长度就会报形状不匹配；</li>
 *   <li>用 javacpp onnxruntime 读回 ONNX，做<b>真实前向推理</b>，
 *       与 eager 的 logits 做数值比对；</li>
 *   <li>跑 10 条不同对话（文本 / 图像 / 视频），检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenVLOnnx \
 *       models/Qwen_Qwen2.5-VL-3B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.onnx.ExportOptions;
import org.bytedeco.pytorch.onnx.ONNXExporter;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXModelInfo;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXSession;
import org.bytedeco.pytorch.serving.onnxruntime.ONNXTensorInfo;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class VerifyQwenVLOnnx {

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
        if (outDir == null) outDir = dir.resolve("export/onnx");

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
        check("load/no-shape-mismatch", l.report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + l.report.shapeMismatch.size());
        check("load/tokenizer", l.tokenizer != null,
                "vocabSize=" + (l.tokenizer == null ? -1 : l.tokenizer.vocabSize()));
        check("load/processor", l.processor != null,
                "processor=" + (l.processor == null ? "null" : l.processor.getClass().getSimpleName()));

        QwenVLForConditionalGeneration vl = l.model;
        Tensor dev0 = vl.model().languageModel().embed_tokens.weight();
        System.out.println("    权重设备 = " + dev0.device());

        // ------------------------------------------------------------------
        // B. 准备示例输入
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("B. 准备示例输入（processor 展开 image token）");
        Tensor img = QwenVLExportSupport.syntheticImage(imgSize, imgSize);
        String imgPrompt = "<|vision_start|><|image_pad|><|vision_end|>描述这张图片。";
        Processor.ProcessorOutput po = l.processor.process(
                Processor.ProcessingInput.ofImages(imgPrompt, List.of(img)));

        Tensor inputIds = po.inputIds();
        Tensor pixelValues = po.pixelValues();
        Tensor gridTHW = po.imageGridTHW();
        System.out.println("    inputIds    = " + java.util.Arrays.toString(inputIds.shape()));
        System.out.println("    pixelValues = " + java.util.Arrays.toString(pixelValues.shape()));
        System.out.println("    gridTHW     = " + java.util.Arrays.toString(gridTHW.shape()));

        check("proc/ids-defined", inputIds != null && inputIds.defined(), "");
        check("proc/pixels-defined", pixelValues != null && pixelValues.defined(), "");

        // ------------------------------------------------------------------
        // C. eager 前向（基准）
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("C. eager 前向（基准 logits）");
        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = vl.forward(inputIds, po.attentionMask(), pixelValues, gridTHW);
        long eagerMs = System.currentTimeMillis() - t0;
        System.out.println("    logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + eagerMs + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenVLExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // D. 导出 ONNX（带 dynamic axes）
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("D. 导出 ONNX（dynamic axes）");
        Files.createDirectories(outDir);
        Path onnxPath = outDir.resolve("qwen2_5_vl.onnx");

        ExportOptions opt = new ExportOptions();
        opt.opsetVersion = 17;
        opt.inputNames = List.of("input_ids", "attention_mask", "pixel_values", "image_grid_thw");
        opt.outputNames = List.of("logits");
        opt.keepInitializersAsInputs = false;
        opt.doConstantFolding = true;

        // dynamic axes：dim 0 = batch，序列维 = seq，其余 = dynamic_N
        Map<String, Map<Integer, String>> dyn = new LinkedHashMap<>();
        dyn.put("input_ids", Map.of(0, "batch", 1, "seq"));
        dyn.put("attention_mask", Map.of(0, "batch", 1, "seq"));
        dyn.put("pixel_values", Map.of(0, "dynamic_num_patches"));
        dyn.put("image_grid_thw", Map.of(0, "dynamic_num_images"));
        dyn.put("logits", Map.of(0, "batch", 1, "seq"));
        opt.dynamicAxes = dyn;

        long t1 = System.currentTimeMillis();
        java.io.File onnxFile = ONNXExporter.exportToFile(
                vl, new Tensor[]{inputIds, po.attentionMask(), pixelValues, gridTHW}, opt,
                onnxPath.toFile());
        long exportMs = System.currentTimeMillis() - t1;
        long size = onnxFile.length();
        System.out.println("    onnx = " + onnxFile.getAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("onnx/file-exists", onnxFile.exists() && size > 0, "bytes=" + size);

        // ------------------------------------------------------------------
        // E. 回读 ONNX + 真实推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("E. ONNX 回读 + 真实推理");
        try (ONNXSession session = ONNXSession.load(onnxPath)) {
            ONNXModelInfo info = session.getModelInfo();
            System.out.println("    inputs  = " + info.getInputNames());
            System.out.println("    outputs = " + info.getOutputNames());
            for (ONNXTensorInfo ti : info.getInputs()) {
                System.out.println("      in  " + ti.getName() + " : " + ti.getElementTypeString()
                        + " shape=" + java.util.Arrays.toString(ti.getShape()));
            }
            for (ONNXTensorInfo ti : info.getOutputs()) {
                System.out.println("      out " + ti.getName() + " : " + ti.getElementTypeString()
                        + " shape=" + java.util.Arrays.toString(ti.getShape()));
            }

            // dynamic axes：ONNX 里表现为「维度名不是具体数字」
            boolean hasDynamic = false;
            StringBuilder dynReport = new StringBuilder();
            for (ONNXTensorInfo ti : info.getInputs()) {
                dynReport.append(ti.getName()).append("=")
                        .append(java.util.Arrays.toString(ti.getShape())).append(" ");
                for (long d : ti.getShape()) {
                    if (d < 0) hasDynamic = true;
                }
            }
            for (ONNXTensorInfo ti : info.getOutputs()) {
                dynReport.append(ti.getName()).append("=")
                        .append(java.util.Arrays.toString(ti.getShape())).append(" ");
                for (long d : ti.getShape()) {
                    if (d < 0) hasDynamic = true;
                }
            }
            System.out.println("    dims = " + dynReport);
            check("onnx/dynamic-axes-present", hasDynamic, dynReport.toString());

            Map<String, Tensor> feeds = new LinkedHashMap<>();
            List<String> inNames = info.getInputNames();
            Tensor[] vals = {inputIds, po.attentionMask(), pixelValues, gridTHW};
            for (int i = 0; i < inNames.size() && i < vals.length; i++) {
                feeds.put(inNames.get(i), vals[i]);
            }

            long t2 = System.currentTimeMillis();
            Map<String, Tensor> outs = session.run(feeds);
            long inferMs = System.currentTimeMillis() - t2;
            Tensor onnxLogits = outs.values().iterator().next();
            System.out.println("    onnx logits = " + java.util.Arrays.toString(onnxLogits.shape())
                    + "  (" + inferMs + " ms)");

            double diff = QwenVLExportSupport.maxAbsDiff(eagerLogits, onnxLogits);
            System.out.println("    maxAbsDiff(eager, onnx) = " + diff);
            check("onnx/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), onnxLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " onnx=" + java.util.Arrays.toString(onnxLogits.shape()));
            check("onnx/numeric-match", diff < 1e-2, "diff=" + diff);
            check("onnx/finite", QwenVLExportSupport.isFinite(onnxLogits), "");
        } catch (Throwable t) {
            check("onnx/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        // ------------------------------------------------------------------
        // F. 10 条对话推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("F. 10 条对话推理（tokenizer = checkpoint 的）");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();

        int hit = 0;
        for (QwenVLExportSupport.Case c : QwenVLExportSupport.cases()) {
            long s0 = System.currentTimeMillis();
            String answer;
            try {
                answer = QwenVLExportSupport.answer(l, c, img, g);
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

    // ------------------------------------------------------------------

    /** 纯文本生成（走 processor 的纯文本路径 + checkpoint 的 tokenizer）。 */
    static String generateText(QwenVLExportSupport.Loaded l, String prompt,
                               GenerationConfig g) {
        Processor.ProcessorOutput po = l.processor.process(
                Processor.ProcessingInput.of(prompt));
        Tensor ids = po.inputIds();
        long[] flat = toLongArray(org.bytedeco.pytorch.global.torch.flatten(ids));
        Tensor idTensor = org.bytedeco.pytorch.global.torch.tensor(flat)
                .reshape(new long[]{1, flat.length});

        int[] generated = greedyDecode(l, idTensor, g.maxNewTokens);
        return l.tokenizer.decode(generated, true);
    }

    /** 多模态生成。 */
    static String generateMultimodal(QwenVLExportSupport.Loaded l, String prompt,
                                     Tensor img, GenerationConfig g) {
        Processor.ProcessorOutput po = l.processor.process(
                Processor.ProcessingInput.ofImages(prompt, List.of(img)));
        Tensor ids = po.inputIds();
        long[] flat = toLongArray(org.bytedeco.pytorch.global.torch.flatten(ids));
        Tensor idTensor = org.bytedeco.pytorch.global.torch.tensor(flat)
                .reshape(new long[]{1, flat.length});

        int[] generated = greedyDecode(l, idTensor, g.maxNewTokens, po.pixelValues(),
                po.imageGridTHW());
        return l.tokenizer.decode(generated, true);
    }

    /** 简单 greedy 解码循环。 */
    static int[] greedyDecode(QwenVLExportSupport.Loaded l, Tensor ids, int maxNew) {
        return greedyDecode(l, ids, maxNew, null, null);
    }

    static int[] greedyDecode(QwenVLExportSupport.Loaded l, Tensor ids, int maxNew,
                              Tensor pixelValues, Tensor gridTHW) {
        List<Integer> out = new ArrayList<>();
        int eos = l.tokenizer.eosId();
        Tensor cur = ids;
        for (int i = 0; i < maxNew; i++) {
            Tensor logits = l.model.forward(cur, null, pixelValues, gridTHW);
            // 取最后一个位置的 argmax。
            // logits 是 [1, T, V]：先 select 序列维，再 select batch 维。
            // （写成 select(0, T-1) 会越界：batch 维只有 1 个元素。）
            Tensor last = logits.select(1, logits.size(1) - 1).select(0, 0);
            long best = org.bytedeco.pytorch.global.torch.argmax(last).item_long();
            out.add((int) best);
            if (best == eos) break;
            // 把新 token 拼到序列末尾
            Tensor nt = org.bytedeco.pytorch.global.torch.tensor(new long[]{best})
                    .reshape(new long[]{1, 1});
            org.bytedeco.pytorch.TensorVector tvs =
                    new org.bytedeco.pytorch.TensorVector();
            tvs.push_back(cur);
            tvs.push_back(nt);
            cur = org.bytedeco.pytorch.global.torch.cat(tvs, 1);
        }
        int[] r = new int[out.size()];
        for (int i = 0; i < out.size(); i++) r[i] = out.get(i);
        return r;
    }

    static long[] toLongArray(Tensor t) {
        long n = t.numel();
        long[] r = new long[(int) n];
        for (int i = 0; i < n; i++) r[i] = t.get(i).item_long();
        return r;
    }
}
