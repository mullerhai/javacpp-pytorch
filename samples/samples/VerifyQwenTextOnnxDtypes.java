/*
 * Qwen2.5-0.5B-Instruct → ONNX <b>三种精度</b>（bfloat16 / float16 / float32）
 * 导出 + 回读推理验证。
 *
 * <p><b>为什么要有这个 runner</b>：之前 bf16 的 ONNX 能导出成功，但
 * ONNX Runtime 一加载就报：
 * <pre>
 * Type Error: Type parameter (T) of Optype (Add) bound to different types
 * (tensor(float) and tensor(bfloat16) in node (Add_4369))
 * </pre>
 * 这个错是 ONNX <b>图级别</b>的类型绑定问题 —— 图里同一个二值算子的两个
 * 输入被写成了不同 dtype。要定位到底是「converter 的类型推断错了」还是
 * 「ORT 本身不支持某种 dtype」，必须把 <b>三种精度各导一份</b>，各跑一次：
 * <ul>
 *   <li>三种都成功 → 之前是 checkpoint dtype 恰好踩中某个 converter 分支；</li>
 *   <li>只有 fp32 成功 → bf16/fp16 的类型推断有 bug；</li>
 *   <li>三种都失败 → converter 的类型推断逻辑整体有问题（与 dtype 无关）。</li>
 * </ul>
 *
 * <p>每种精度都是<b>独立的一次加载</b>（<code>--dtype bf16</code>），这样
 * 避免三个模型同时驻留 MPS 显存导致 OOM。批量跑用
 * {@code scripts/run_qwen_onnx_dtypes.sh}。
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextOnnxDtypes \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps --dtype bfloat16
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
import java.util.Locale;
import java.util.Map;

public class VerifyQwenTextOnnxDtypes {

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

    /** dtype 名 → 文件名后缀。 */
    static String tag(String dtype) {
        String d = dtype.toLowerCase(Locale.ROOT);
        if (d.startsWith("bf")) return "bf16";
        if (d.startsWith("fp16") || d.equals("half") || d.equals("float16")) return "fp16";
        if (d.startsWith("fp32") || d.equals("float") || d.equals("float32")) return "fp32";
        return d;
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args.length > 0 ? args[0] : "models/Qwen__Qwen2.5-0.5B-Instruct");
        String deviceArg = "auto";
        String dtype = "bfloat16";
        int maxNew = 48;
        Path outDir = null;
        boolean exportOnly = false;
        boolean skipDialogue = false;
        boolean external = false;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--dtype": dtype = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                case "--export-only": exportOnly = true; break;
                case "--skip-dialogue": skipDialogue = true; break;
                case "--external": external = true; break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/onnx");

        System.out.println("Checkpoint : " + dir.toAbsolutePath());
        System.out.println("Output     : " + outDir.toAbsolutePath());
        System.out.println("Dtype      : " + dtype);
        if (!QwenTextExportSupport.hasCheckpoint(dir)) {
            System.out.println("!! checkpoint 不完整，退出。");
            System.exit(2);
        }
        String device = QwenTextExportSupport.resolveDevice(deviceArg);
        System.out.println("Device     : " + device);

        // ------------------------------------------------------------------
        // A. 以目标 dtype 加载
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("A. 以 " + dtype + " 加载 checkpoint 到 " + device);
        QwenTextExportSupport.Loaded l =
                QwenTextExportSupport.load(dir, device, dtype);
        QwenTextExportSupport.info("load = " + (l.loadMs / 1000.0) + " s");
        QwenTextExportSupport.printReport(l.report);
        check("load/no-missing", QwenTextExportSupport.missingOk(l.report, l.config),
                "missing=" + l.report.missing.size()
                        + " (tie_word_embeddings=" + l.config.tieWordEmbeddings() + ")");
        check("load/no-shape-mismatch", l.report.shapeMismatch.isEmpty(),
                "shapeMismatch=" + l.report.shapeMismatch.size());

        // 模型真实 dtype —— 必须和目标一致，否则导出的 ONNX 权重 dtype 就不是要的
        String actualDtype = l.model.parameters().get(0).scalar_type().intern().name();
        System.out.println("    model param dtype = " + actualDtype);
        check("load/dtype-as-requested", actualDtype.equalsIgnoreCase(
                        org.bytedeco.pytorch.global.torch.ScalarType.valueOf(
                                canonDtype(dtype)).intern().name()),
                "requested=" + dtype + " actual=" + actualDtype);

        // ------------------------------------------------------------------
        // B. 示例输入 + eager 基准
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("B. 示例输入 + eager 基准");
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
                + "  dtype=" + eagerLogits.scalar_type().intern().name()
                + "  (" + eagerMs + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // C. 导出 ONNX（带 dynamic axes）
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("C. 导出 ONNX（" + dtype + ", dynamic axes）");
        Files.createDirectories(outDir);
        String tg = tag(dtype);
        Path onnxPath = outDir.resolve("qwen2_5_0_5b_" + tg + ".onnx");

        ExportOptions opt = new ExportOptions();
        opt.opsetVersion = 17;
        opt.inputNames = List.of("input_ids");
        opt.outputNames = List.of("logits");
        opt.keepInitializersAsInputs = false;
        opt.doConstantFolding = true;

        // dynamic axes：dim 0 = batch，序列维 = seq
        Map<String, Map<Integer, String>> dyn = new LinkedHashMap<>();
        dyn.put("input_ids", Map.of(0, "batch", 1, "seq"));
        dyn.put("logits", Map.of(0, "batch", 1, "seq"));
        opt.dynamicAxes = dyn;

        // ★ 动态序列长度（关键）
        //
        // Java / C++ 的 eager 代码用 x.size(1) 取序列长度，tracer 会把它
        // 求值成常量，于是 trace 时的 seq（例如 7）被烘焙进 Reshape：
        //     Reshape_4399  shape = [1, 7, 2, 64]
        // 运行期换一个长度的 prompt 就崩：
        //     "input_shape_size == requested_shape_size was false.
        //      Input shape:{1,31,128}, requested shape:{1,7,2,64}"
        //
        // 开启后转换器会把那一维改写成 Shape(input_ids) + Gather 链，
        // 序列长度就真正动态了（这是 Python 导出器天然有、
        // C++ 侧必须补齐的部分）。
        opt.dynamicAxes(true, 1, ids.length, "input_ids");

        // ★ external data（突破 protobuf 2GiB 限制）
        //
        // fp32 的 Qwen2.5-0.5B 权重约 2.0GB，正好撞上 protobuf 的单消息
        // 上限，直接序列化会报：
        //   "The serialized model is larger than the 2GiB limit imposed
        //    by the protobuf library"
        // fp16 / bf16 / int4 体积小，不需要（也不该）开。
        if (external) {
            opt.externalData(onnxPath.toString(), true, 0);
            System.out.println("    external data 已开启 -> " + onnxPath + ".data");
        }
        // 调试：把原始 ATen 图打到 stderr（ONNX_ATEN_DEBUG_GRAPH=1）
        if (System.getenv("ONNX_ATEN_DEBUG_GRAPH") != null) opt.verbose = true;

        long t1 = System.currentTimeMillis();
        java.io.File onnxFile;
        try {
            onnxFile = ONNXExporter.exportToFile(
                    l.model, new Tensor[]{inputIds}, opt, onnxPath.toFile());
        } catch (Throwable t) {
            check("onnx/export", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
            summary();
            return;
        }
        long exportMs = System.currentTimeMillis() - t1;
        long size = onnxFile.length();
        System.out.println("    onnx = " + onnxFile.getAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("onnx/file-exists", onnxFile.exists() && size > 0, "bytes=" + size);

        if (exportOnly) {
            QwenTextExportSupport.section("EXPORT-ONLY: 产物已生成，跳过回读推理");
            System.out.println("  文件: " + onnxFile.getAbsolutePath());
            summary();
            return;
        }

        // ------------------------------------------------------------------
        // D. 回读 ONNX + 真实推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. ONNX 回读 + 真实推理（" + tg + "）");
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

            boolean hasDynamic = false;
            StringBuilder dynReport = new StringBuilder();
            for (ONNXTensorInfo ti : info.getInputs()) {
                dynReport.append(ti.getName()).append("=")
                        .append(java.util.Arrays.toString(ti.getShape())).append(" ");
                for (long d : ti.getShape()) if (d < 0) hasDynamic = true;
            }
            for (ONNXTensorInfo ti : info.getOutputs()) {
                dynReport.append(ti.getName()).append("=")
                        .append(java.util.Arrays.toString(ti.getShape())).append(" ");
                for (long d : ti.getShape()) if (d < 0) hasDynamic = true;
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
                    + "  dtype=" + onnxLogits.scalar_type().intern().name()
                    + "  (" + inferMs + " ms)");

            check("onnx/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), onnxLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " onnx=" + java.util.Arrays.toString(onnxLogits.shape()));
            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, onnxLogits);
            System.out.println("    maxAbsDiff(eager, onnx) = " + diff);
            check("onnx/numeric-match", diff < 1e-2, "diff=" + diff);
            check("onnx/finite", QwenTextExportSupport.isFinite(onnxLogits), "");

            if (!skipDialogue) {
                QwenTextExportSupport.section("E. 回读后的 ONNX 模型 —— 10 条对话推理");
                GenerationConfig g = GenerationConfig.builder()
                        .maxNewTokens(maxNew).doSample(false).build();
                int hit = QwenTextExportSupport.runDialogues(l, g, t -> {
                    Map<String, Tensor> f = new LinkedHashMap<>();
                    List<String> ns = session.getModelInfo().getInputNames();
                    for (int i = 0; i < ns.size() && i < 1; i++) f.put(ns.get(i), t);
                    Map<String, Tensor> o = session.run(f);
                    return o.values().iterator().next();
                });
                check("dialogue/onnx-recall", hit >= 6, "hit=" + hit + "/10");
            }
        } catch (Throwable t) {
            check("onnx/reload-infer", false, String.valueOf(t.getMessage()));
            System.out.println("  >>> 加载/推理失败 —— 这就是该 dtype 的问题点 <<<");
            t.printStackTrace();
        }

        summary();
    }

    /** 把用户给的 dtype 名规整成 torch ScalarType 的枚举名。 */
    static String canonDtype(String d) {
        switch (d.toLowerCase(Locale.ROOT)) {
            case "bf16": case "bfloat16": return "BFloat16";
            case "fp16": case "half": case "float16": return "Half";
            case "fp32": case "float": case "float32": return "Float";
            default: return d;
        }
    }

    static void summary() {
        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
