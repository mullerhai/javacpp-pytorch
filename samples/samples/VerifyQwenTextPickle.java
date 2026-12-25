/*
 * Qwen2.5-0.5B-Instruct → Pickle（state_dict 权重容器）导出 + 回填推理验证。
 *
 * <p>Pickle 格式只保存<b>权重</b>（state_dict），不保存网络结构。
 * 回读流程：新建同结构实例 → 灌权重 → 前向 → 与 eager logits 比对。
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextPickle \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenTextPickle {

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
        if (outDir == null) outDir = dir.resolve("export/pickle");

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
        System.out.println("    eager logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + (System.currentTimeMillis() - t0) + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");

        org.bytedeco.pytorch.StringTensorUMap sd = l.model.state_dict();
        System.out.println("    state_dict 张量数 = " + sd.size());

        // ------------------------------------------------------------------
        // D. 导出 pickle
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. 导出 pickle（state_dict）");
        Files.createDirectories(outDir);
        Path picklePath = outDir.resolve("qwen2_5_0_5b_pickle.pt");

        long t1 = System.currentTimeMillis();
        // 流式导出：避免把全部张量物化成 Java 数组导致 OOM。
        ModelLoader.saveNativePtStreaming(l.model, picklePath.toFile());
        long exportMs = System.currentTimeMillis() - t1;
        long size = Files.size(picklePath);
        System.out.println("    pickle = " + picklePath.toAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("pickle/file-exists", size > 0, "bytes=" + size);

        if (exportOnly) {
            QwenTextExportSupport.section("EXPORT-ONLY: 产物已生成，跳过回读推理");
            System.out.println("  文件: " + outDir.toAbsolutePath());
            QwenTextExportSupport.section("SUMMARY");
            System.out.println("passed=" + passed + " failed=" + failed);
            for (String ff : failures) System.out.println("  FAIL " + ff);
            return;
        }

        // ------------------------------------------------------------------
        // E. 裸读 pickle + 回填推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. pickle 裸读 + 回填推理");
        Qwen2ForCausalLM fresh = null;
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
            fresh = QwenTextExportSupport.freshModel(l.config, device);
            int n = ModelLoader.loadNativePtInto(picklePath.toFile(), fresh);
            System.out.println("    回填 " + n + " 个张量");
            check("pickle/load-into", n > 0, "n=" + n);

            long t2 = System.currentTimeMillis();
            Tensor pickleLogits = fresh.forward(inputIds);
            System.out.println("    pickle logits = "
                    + java.util.Arrays.toString(pickleLogits.shape())
                    + "  (" + (System.currentTimeMillis() - t2) + " ms)");

            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, pickleLogits);
            System.out.println("    maxAbsDiff(eager, pickle) = " + diff);
            check("pickle/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), pickleLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " pickle=" + java.util.Arrays.toString(pickleLogits.shape()));
            check("pickle/numeric-match", diff < 1e-2, "diff=" + diff);
            check("pickle/finite", QwenTextExportSupport.isFinite(pickleLogits), "");
            // 用回填权重的模型再跑一遍 10 条对话（证明产物本身可用）。
            QwenTextExportSupport.section("F. 回填权重后的模型 —— 10 条对话推理");
            int hit = QwenTextExportSupport.runDialogues(l, g, null, fresh);
            check("dialogue/pickle-recall", hit >= 6, "hit=" + hit + "/10");

        } catch (Throwable t) {
            check("pickle/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }


        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
