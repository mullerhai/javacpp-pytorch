/*
 * Qwen2.5-VL → JIT（TorchScript JIT 归档）导出 + 回读推理验证。
 *
 * <p>「JIT」与「PT」的区别：
 * <ul>
 *   <li><b>PT</b>：用 {@code torch.jit.save} 保存的 TorchScript 归档，
 *       Java 侧通过 {@code ModelLoader.loadJit} 回读；</li>
 *   <li><b>JIT</b>：同一份 TorchScript 归档，但额外用 <b>Python 的
 *       {@code torch.jit.load}</b> 独立回读并做真实推理，
 *       验证「Java 导出的产物能被 Python 原生加载并算出同样的 logits」——
 *       这是最严格的一条交叉验证。</li>
 * </ul>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenVLJit \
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

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenVLJit {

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
        boolean skipPython = false;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--image-size": imgSize = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                case "--no-python": skipPython = true; break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/jit");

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
        // C. 导出 TorchScript 归档
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("C. 导出 TorchScript 归档（JIT）");
        Files.createDirectories(outDir);
        Path jitPath = outDir.resolve("qwen2_5_vl_jit.pt");

        long t1 = System.currentTimeMillis();
        JitModule jm = ONNXExporter.script(vl,
                new Tensor[]{inputIds, mask, pixelValues, gridTHW}, "QwenVLJit");
        jm.save(jitPath.toAbsolutePath().toString());
        long size = Files.size(jitPath);
        System.out.println("    jit = " + jitPath.toAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + (System.currentTimeMillis() - t1) + " ms)");
        check("jit/file-exists", size > 0, "bytes=" + size);

        // ------------------------------------------------------------------
        // D. Java 侧回读 + 真实推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("D. Java 侧回读 + 真实推理");
        try {
            long t2 = System.currentTimeMillis();
            JitModule reloaded = ModelLoader.loadJit(jitPath.toFile());
            System.out.println("    reload = " + (System.currentTimeMillis() - t2) + " ms");

            long t3 = System.currentTimeMillis();
            Tensor jitLogits = forwardJit(reloaded, inputIds, mask, pixelValues, gridTHW);
            System.out.println("    jit logits = " + java.util.Arrays.toString(jitLogits.shape())
                    + "  (" + (System.currentTimeMillis() - t3) + " ms)");

            double diff = QwenVLExportSupport.maxAbsDiff(eagerLogits, jitLogits);
            System.out.println("    maxAbsDiff(eager, jit) = " + diff);
            check("jit/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), jitLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " jit=" + java.util.Arrays.toString(jitLogits.shape()));
            check("jit/numeric-match", diff < 1e-2, "diff=" + diff);
            check("jit/finite", QwenVLExportSupport.isFinite(jitLogits), "");
        } catch (Throwable t) {
            check("jit/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }

        // ------------------------------------------------------------------
        // E. Python 原生 torch.jit.load 交叉验证（真实推理）
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("E. Python 原生 torch.jit.load 交叉验证");
        if (skipPython) {
            QwenVLExportSupport.info("已通过 --no-python 跳过");
        } else {
            // 把 eager 的 logits 与输入张量导出给 Python 做比对
            Path workDir = outDir.resolve("_xval");
            Files.createDirectories(workDir);
            Path idsBin = workDir.resolve("input_ids.bin");
            Path maskBin = workDir.resolve("attention_mask.bin");
            Path pixBin = workDir.resolve("pixel_values.bin");
            Path gridBin = workDir.resolve("image_grid_thw.bin");
            Path logitsBin = workDir.resolve("eager_logits.bin");

            QwenVLExportSupport.writeTensor(inputIds, idsBin);
            QwenVLExportSupport.writeTensor(mask, maskBin);
            QwenVLExportSupport.writeTensor(pixelValues, pixBin);
            QwenVLExportSupport.writeTensor(gridTHW, gridBin);
            QwenVLExportSupport.writeTensor(eagerLogits, logitsBin);

            String script = "import torch, sys\n"
                    + "p = sys.argv[1]\n"
                    + "m = torch.jit.load(p + '/qwen2_5_vl_jit.pt', map_location='cpu')\n"
                    + "def rd(n):\n"
                    + "    return torch.from_numpy(torch.fromfile(p + '/' + n, dtype=torch.float32))"
                    + ".reshape(torch.load(p + '/' + n + '.shape'))\n"
                    + "ids = torch.from_file(p + '/input_ids.bin', dtype=torch.int64, size="
                    + inputIds.numel() + ").reshape(" + shapeStr(inputIds.shape()) + ")\n"
                    + "mask = torch.from_file(p + '/attention_mask.bin', dtype=torch.int64, size="
                    + mask.numel() + ").reshape(" + shapeStr(mask.shape()) + ")\n"
                    + "pix = torch.from_file(p + '/pixel_values.bin', dtype=torch.float32, size="
                    + pixelValues.numel() + ").reshape(" + shapeStr(pixelValues.shape()) + ")\n"
                    + "grid = torch.from_file(p + '/image_grid_thw.bin', dtype=torch.int64, size="
                    + gridTHW.numel() + ").reshape(" + shapeStr(gridTHW.shape()) + ")\n"
                    + "ref = torch.from_file(p + '/eager_logits.bin', dtype=torch.float32, size="
                    + eagerLogits.numel() + ").reshape(" + shapeStr(eagerLogits.shape()) + ")\n"
                    + "out = m(ids, mask, pix, grid)\n"
                    + "if isinstance(out, (tuple, list)): out = out[0]\n"
                    + "d = (out.float() - ref.float()).abs().max().item()\n"
                    + "print('PYTHON_MAXDIFF', d)\n"
                    + "print('PYTHON_OK', d < 1e-2)\n";

            Path pyFile = workDir.resolve("xval.py");
            Files.writeString(pyFile, script, StandardCharsets.UTF_8);

            try {
                ProcessBuilder pb = new ProcessBuilder("python3", pyFile.toString(),
                        workDir.toAbsolutePath().toString());
                pb.redirectErrorStream(true);
                Process pr = pb.start();
                StringBuilder sb = new StringBuilder();
                try (BufferedReader br = new BufferedReader(
                        new InputStreamReader(pr.getInputStream(), StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = br.readLine()) != null) sb.append(line).append('\n');
                }
                pr.waitFor();
                String out = sb.toString();
                System.out.println("    --- python 输出 ---");
                for (String line : out.split("\n")) {
                    if (!line.isBlank()) System.out.println("    " + line);
                }
                double pyDiff = Double.NaN;
                for (String line : out.split("\n")) {
                    if (line.startsWith("PYTHON_MAXDIFF")) {
                        pyDiff = Double.parseDouble(line.split("\\s+")[1]);
                    }
                }
                check("jit/python-cross-valid", !Double.isNaN(pyDiff) && pyDiff < 1e-2,
                        "pyDiff=" + pyDiff);
            } catch (Throwable t) {
                check("jit/python-cross-valid", false, String.valueOf(t.getMessage()));
            }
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

    static String shapeStr(long[] shape) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < shape.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(shape[i]);
        }
        return sb.append("]").toString();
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
