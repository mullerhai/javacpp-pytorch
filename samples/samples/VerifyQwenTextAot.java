/*
 * Qwen2.5-0.5B-Instruct → AOT（TorchScript 归档 / AOTInductor）导出 + 回读推理验证。
 *
 * <p>验证内容：
 * <ol>
 *   <li>用真实的 Qwen2.5-0.5B-Instruct checkpoint 导出 AOT 归档（.pt）；</li>
 *   <li>用 {@code torch.jit.load} 回读 AOT 归档，做<b>真实前向推理</b>，
 *       与 eager 的 logits 做数值比对；</li>
 *   <li>用回读后的模型跑 10 条不同的中文对话，检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextAot \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.jit.*;

import org.bytedeco.pytorch.IValue;
import org.bytedeco.pytorch.IValueVector;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.aot.AOTExporter;
import org.bytedeco.pytorch.jit.JitModule;
import org.bytedeco.pytorch.loader.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class VerifyQwenTextAot {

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
        if (outDir == null) outDir = dir.resolve("export/aot");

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
        // D. 导出 AOT
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. 导出 AOT（TorchScript 归档）");
        Files.createDirectories(outDir);
        Path aotPath = outDir.resolve("qwen2_5_0_5b_aot.pt");

        AOTExporter.Options opt = new AOTExporter.Options()
                .device(AOTExporter.Device.parse(device))
                .freeze(true)
                .optimize(false)
                .mobile(false);

        long t1 = System.currentTimeMillis();
        long bytes = AOTExporter.export(l.model, new Tensor[]{inputIds}, opt, aotPath.toFile());
        long exportMs = System.currentTimeMillis() - t1;
        long size = Files.size(aotPath);
        System.out.println("    aot = " + aotPath.toAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("aot/file-exists", size > 0, "bytes=" + bytes);

        if (exportOnly) {
            QwenTextExportSupport.section("EXPORT-ONLY: 产物已生成，跳过回读推理");
            System.out.println("  文件: " + outDir.toAbsolutePath());
            QwenTextExportSupport.section("SUMMARY");
            System.out.println("passed=" + passed + " failed=" + failed);
            for (String ff : failures) System.out.println("  FAIL " + ff);
            return;
        }

        // ------------------------------------------------------------------
        // E. 回读 AOT + 真实推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. AOT 回读 + 真实推理");
        JitModule reloaded = null;
        try {
            reloaded = ModelLoader.loadJit(aotPath.toFile());
            check("aot/reload", reloaded != null, "");

            long t2 = System.currentTimeMillis();
            Tensor aotLogits = forwardJit(reloaded, inputIds);
            long inferMs = System.currentTimeMillis() - t2;
            System.out.println("    aot logits = " + java.util.Arrays.toString(aotLogits.shape())
                    + "  (" + inferMs + " ms)");

            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, aotLogits);
            System.out.println("    maxAbsDiff(eager, aot) = " + diff);
            check("aot/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), aotLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " aot=" + java.util.Arrays.toString(aotLogits.shape()));
            check("aot/numeric-match", diff < 1e-2, "diff=" + diff);
            check("aot/finite", QwenTextExportSupport.isFinite(aotLogits), "");
            // 用回读后的 AOT 模型再跑一遍 10 条对话（证明产物本身可用）。
            QwenTextExportSupport.section("F. 回读后的 AOT 模型 —— 10 条对话推理");
            final JitModule jm = reloaded;
            int hit = QwenTextExportSupport.runDialogues(l, g, t -> forwardJit(jm, t));
            check("dialogue/aot-recall", hit >= 6, "hit=" + hit + "/10");

        } catch (Throwable t) {
            check("aot/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }


        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }

    /** 用 TorchScript 模块做前向。 */
    static Tensor forwardJit(JitModule jm, Tensor ids) {
        return QwenTextExportSupport.jitForward(jm, ids);
    }
}
