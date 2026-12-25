/*
 * Qwen2.5-0.5B-Instruct → ONNX 导出 + 回读推理验证。
 *
 * <p>验证内容：
 * <ol>
 *   <li>用真实的 Qwen2.5-0.5B-Instruct checkpoint 导出 ONNX；</li>
 *   <li>ONNX 图<b>输入 / 输出都带 dynamic axes</b>
 *       （dim 0 = "batch"，序列维 = "seq"），否则换一个 batch /
 *       序列长度就会报形状不匹配；</li>
 *   <li>用 javacpp onnxruntime 读回 ONNX，做<b>真实前向推理</b>，
 *       与 eager 的 logits 做数值比对；</li>
 *   <li>跑 10 条不同对话（文本），检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextOnnx \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.options.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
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

public class VerifyQwenTextOnnx {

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
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct");
        String deviceArg = "auto";
        int maxNew = 48;
        Path outDir = null;
        boolean exportOnly = false;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                case "--export-only": exportOnly = true; break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/onnx");

        System.out.println("Checkpoint: " + dir.toAbsolutePath());
        System.out.println("Output    : " + outDir.toAbsolutePath());
        if (!QwenTextExportSupport.hasCheckpoint(dir)) {
            System.out.println("!! checkpoint 不完整，退出。");
            System.exit(2);
        }
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        System.out.println("Device    : " + device);

        // ------------------------------------------------------------------
        // A. 加载
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("A. 加载真实 checkpoint 到 " + device);
        QwenTextExportSupport.Loaded l = QwenTextExportSupport.load(dir, device);
        QwenTextExportSupport.info("load = " + (l.loadMs / 1000.0) + " s");
        QwenTextExportSupport.printReport(l.report);
        check("load/no-missing", QwenTextExportSupport.missingOk(l.report, l.config),
                "missing=" + l.report.missing.size() + " (tie_word_embeddings=" 
                + l.config.tieWordEmbeddings() + ")");
        check("load/no-shape-mismatch", l.report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + l.report.shapeMismatch.size());
        check("load/tokenizer", l.tokenizer != null,
                "vocabSize=" + (l.tokenizer == null ? -1 : l.tokenizer.vocabSize()));

        // ------------------------------------------------------------------
        // B. 10 条中文对话推理（最先跑 —— 直接看效果）
        //
        //    用 checkpoint 自己的 tokenizer（tokenizer.json + vocab.json +
        //    merges.txt 全部加载）+ ChatML chat 模板，走 MPS，
        //    并用 KV cache 增量解码（显存占用随步数线性增长，不会 OOM）。
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("B. 10 条中文对话推理（MPS + KV cache）");
        GenerationConfig g = GenerationConfig.builder()
                .maxNewTokens(maxNew)
                .doSample(false)
                .build();
        int eagerHit = QwenTextExportSupport.runDialogues(l, g, null, l.model);
        check("dialogue/eager-recall", eagerHit >= 6, "hit=" + eagerHit + "/10");

        // ------------------------------------------------------------------
        // C. 示例输入 + eager 基准
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("C. 示例输入 + eager 基准");
        String prompt = "你好，请用一句话介绍你自己。";
        int[] idsRaw = l.tokenizer.encode(prompt, false).ids();
        long[] ids = new long[idsRaw.length];
        for (int i = 0; i < idsRaw.length; i++) ids[i] = idsRaw[i];
        Tensor inputIds = QwenTextExportSupport.toDeviceTensor(
                ids, new long[]{1, ids.length}, device);
        System.out.println("    inputIds = " + java.util.Arrays.toString(inputIds.shape())
                + "  tokens=" + ids.length);

        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = l.model.forward(inputIds);
        long eagerMs = System.currentTimeMillis() - t0;
        System.out.println("    eager logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + eagerMs + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // D. 导出 ONNX（带 dynamic axes）
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. 导出 ONNX（dynamic axes）");
        Files.createDirectories(outDir);
        Path onnxPath = outDir.resolve("qwen2_5_0_5b.onnx");

        ExportOptions opt = new ExportOptions();
        opt.opsetVersion = 17;
        opt.inputNames = List.of("input_ids");
        opt.outputNames = List.of("logits");
        opt.keepInitializersAsInputs = false;
        opt.doConstantFolding = true;

        // ★★ fp32 + external data（必须）★★
        //
        // 1) **dtype 必须转成 fp32**：ONNX 官方的 opset 里
        //    Add/Mul/MatMul 等算子的 type constraint 只覆盖
        //    tensor(float) / tensor(double) / tensor(float16)，
        //    **没有 bfloat16**。ONNX Runtime 的 CPU EP 因此报
        //       "Could not find an implementation for Mul(14) node"
        //    （14 = bfloat16 的 elem_type），
        //    并且 fp32 常量与 bf16 激活混用会报类型不匹配
        //       ("Unexpected input data type" / type error on Add_4369)。
        //
        // 2) **必须开 external data**：protobuf 单条消息上限 2GiB，
        //    fp32 的 0.5B 模型有 ~2GB 权重，不外置的话序列化直接报
        //       "The serialized model is larger than the 2GiB limit
        //        imposed by the protobuf library"。
        //
        // 详见 ExportOptions.forceDtype() / externalData() 的注释。
        opt.forceFloat32();
        opt.externalData(onnxPath.toString(), true, 0);

        // dynamic axes：dim 0 = batch，序列维 = seq
        Map<String, Map<Integer, String>> dyn = new LinkedHashMap<>();
        dyn.put("input_ids", Map.of(0, "batch", 1, "seq"));
        dyn.put("logits", Map.of(0, "batch", 1, "seq"));
        opt.dynamicAxes = dyn;

        long t1 = System.currentTimeMillis();
        java.io.File onnxFile = ONNXExporter.exportToFile(
                l.model, new Tensor[]{inputIds}, opt, onnxPath.toFile());
        long exportMs = System.currentTimeMillis() - t1;
        long size = onnxFile.length();
        System.out.println("    onnx = " + onnxFile.getAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("onnx/file-exists", onnxFile.exists() && size > 0, "bytes=" + size);

        if (exportOnly) {
            QwenTextExportSupport.section("EXPORT-ONLY: 产物已生成，跳过回读推理");
            System.out.println("  文件: " + outDir.toAbsolutePath());
            QwenTextExportSupport.section("SUMMARY");
            System.out.println("passed=" + passed + " failed=" + failed);
            for (String ff : failures) System.out.println("  FAIL " + ff);
            return;
        }

        // ------------------------------------------------------------------
        // E. 回读 ONNX + 真实推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. ONNX 回读 + 真实推理");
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
            Tensor[] vals = {inputIds};
            for (int i = 0; i < inNames.size() && i < vals.length; i++) {
                feeds.put(inNames.get(i), vals[i]);
            }

            long t2 = System.currentTimeMillis();
            Map<String, Tensor> outs = session.run(feeds);
            long inferMs = System.currentTimeMillis() - t2;
            Tensor onnxLogits = outs.values().iterator().next();
            System.out.println("    onnx logits = " + java.util.Arrays.toString(onnxLogits.shape())
                    + "  (" + inferMs + " ms)");

            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, onnxLogits);
            System.out.println("    maxAbsDiff(eager, onnx) = " + diff);
            check("onnx/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), onnxLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " onnx=" + java.util.Arrays.toString(onnxLogits.shape()));
            check("onnx/numeric-match", diff < 1e-2, "diff=" + diff);
            check("onnx/finite", QwenTextExportSupport.isFinite(onnxLogits), "");
            // 用回读后的 ONNX 模型再跑一遍 10 条对话（证明产物本身可用）。
            QwenTextExportSupport.section("F. 回读后的 ONNX 模型 —— 10 条对话推理");
            int hit = QwenTextExportSupport.runDialogues(l, g, t -> {
                Map<String, Tensor> f = new LinkedHashMap<>();
                List<String> ns = session.getModelInfo().getInputNames();
                for (int i = 0; i < ns.size() && i < 1; i++) f.put(ns.get(i), t);
                Map<String, Tensor> o = session.run(f);
                return o.values().iterator().next();
            });
            check("dialogue/onnx-recall", hit >= 6, "hit=" + hit + "/10");


        } catch (Throwable t) {
            check("onnx/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
