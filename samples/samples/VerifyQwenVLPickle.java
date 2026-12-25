/*
 * Qwen2.5-VL → Pickle（state_dict 权重容器）导出 + 回填推理验证。
 *
 * <p>Pickle 格式只保存<b>权重</b>（state_dict），不保存网络结构。
 * 因此验证流程是：
 * <ol>
 *   <li>把 Qwen2.5-VL 的 state_dict 写成 Python 原生的 pickle .pt；</li>
 *   <li>裸读 pickle —— 验证 pickle 解析本身能拿到全部张量；</li>
 *   <li>把 pickle 里的权重灌回<b>同结构的新实例</b>，做<b>真实前向推理</b>，
 *       与 eager 的 logits 数值比对；</li>
 *   <li>跑 10 条不同对话（文本 / 图像 / 视频），检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenVLPickle \
 *       models/Qwen_Qwen2.5-VL-3B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.QwenVLForConditionalGeneration;
import org.bytedeco.pytorch.llm.transformers.processor.Processor;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class VerifyQwenVLPickle {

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
        if (outDir == null) outDir = dir.resolve("export/pickle");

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

        org.bytedeco.pytorch.StringTensorUMap sd = vl.state_dict();
        System.out.println("    state_dict 张量数 = " + sd.size());

        // ------------------------------------------------------------------
        // C. 导出 pickle
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("C. 导出 pickle（state_dict）");
        Files.createDirectories(outDir);
        Path picklePath = outDir.resolve("qwen2_5_vl_pickle.pt");

        long t1 = System.currentTimeMillis();
        // 流式导出：3B 模型的 state_dict 有 825 个张量 / 7.5 GB，
        // 用 saveNativePt 会把全部张量物化成 Java 数组 -> OOM。
        ModelLoader.saveNativePtStreaming(vl, picklePath.toFile());
        long exportMs = System.currentTimeMillis() - t1;
        long size = Files.size(picklePath);
        System.out.println("    pickle = " + picklePath.toAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("pickle/file-exists", size > 0, "bytes=" + size);

        // ------------------------------------------------------------------
        // D. 裸读 pickle + 回填推理
        // ------------------------------------------------------------------
        QwenVLExportSupport.section("D. pickle 裸读 + 回填推理");
        try {
            // (1) 裸读通路：验证 pickle 解析本身
            Module container = ModelLoader.loadNativePt(picklePath.toFile());
            check("pickle/raw-read", container != null,
                    "container=" + (container == null ? "null" : "ok"));
            if (container != null) {
                org.bytedeco.pytorch.StringTensorUMap cSd = container.state_dict();
                System.out.println("    裸读得到张量数 = " + cSd.size());
                check("pickle/tensor-count", cSd.size() == sd.size(),
                        "裸读=" + cSd.size() + " 原始=" + sd.size());
            }

            // (2) 回填通路：新建同结构实例，灌权重，前向
            QwenVLForConditionalGeneration fresh =
                    QwenVLForConditionalGeneration.fromConfig(l.config);
            fresh.to(QwenVLExportSupport.toDevice(device), false);
            int n = ModelLoader.loadNativePtInto(picklePath.toFile(), fresh);
            System.out.println("    回填 " + n + " 个张量");
            check("pickle/load-into", n > 0, "n=" + n);

            long t2 = System.currentTimeMillis();
            Tensor pickleLogits = fresh.forward(inputIds, mask, pixelValues, gridTHW);
            System.out.println("    pickle logits = "
                    + java.util.Arrays.toString(pickleLogits.shape())
                    + "  (" + (System.currentTimeMillis() - t2) + " ms)");

            double diff = QwenVLExportSupport.maxAbsDiff(eagerLogits, pickleLogits);
            System.out.println("    maxAbsDiff(eager, pickle) = " + diff);
            check("pickle/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), pickleLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " pickle=" + java.util.Arrays.toString(pickleLogits.shape()));
            check("pickle/numeric-match", diff < 1e-2, "diff=" + diff);
            check("pickle/finite", QwenVLExportSupport.isFinite(pickleLogits), "");
        } catch (Throwable t) {
            check("pickle/reload-infer", false, String.valueOf(t.getMessage()));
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
}
