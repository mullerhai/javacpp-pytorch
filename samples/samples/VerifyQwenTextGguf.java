/*
 * Qwen2.5-0.5B-Instruct → GGUF 导出 + 回读推理验证。
 *
 * <p>GGUF 是 llama.cpp 生态的权重容器：只保存<b>权重</b>（state_dict），
 * 不保存网络结构。回读流程：
 * <ol>
 *   <li>裸读 GGUF：验证文件头 / 元数据 / 张量表能被正确解析；</li>
 *   <li>回填权重：新建同结构实例 → 灌 GGUF 里的张量 → 前向 → 与 eager
 *       logits 做数值比对；</li>
 *   <li>用回填后的模型 + KV cache 跑 10 条中文对话，检查召回。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>{@code
 *   ./scripts/run_java.sh org.bytedeco.pytorch.samples.VerifyQwenTextGguf \
 *       models/Qwen__Qwen2.5-0.5B-Instruct --device mps
 * }</pre>
 */
package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.gguf.GGUFReader;
import org.bytedeco.pytorch.export.GGUFExporter;
import org.bytedeco.pytorch.llm.transformers.generation.GenerationConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class VerifyQwenTextGguf {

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
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--device": deviceArg = args[++i]; break;
                case "--max-new": maxNew = Integer.parseInt(args[++i]); break;
                case "--out": outDir = Path.of(args[++i]); break;
                default: break;
            }
        }
        if (outDir == null) outDir = dir.resolve("export/gguf");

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
                "missing=" + l.report.missing.size());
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

        long t0 = System.currentTimeMillis();
        Tensor eagerLogits = l.model.forward(inputIds);
        System.out.println("    eager logits = " + java.util.Arrays.toString(eagerLogits.shape())
                + "  (" + (System.currentTimeMillis() - t0) + " ms)");
        check("eager/logits-shape", eagerLogits.dim() == 3, "dim=" + eagerLogits.dim());
        check("eager/finite", QwenTextExportSupport.isFinite(eagerLogits), "");

        // ------------------------------------------------------------------
        // D. 导出 GGUF
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("D. 导出 GGUF");
        Files.createDirectories(outDir);
        Path ggufPath = outDir.resolve("qwen2_5_0_5b.gguf");

        long t1 = System.currentTimeMillis();
        java.io.File ggufFile = GGUFExporter.export(l.model, ggufPath.toFile(), "qwen2");
        long exportMs = System.currentTimeMillis() - t1;
        long size = ggufFile.length();
        System.out.println("    gguf = " + ggufFile.getAbsolutePath()
                + "  (" + (size / 1024 / 1024) + " MB, " + exportMs + " ms)");
        check("gguf/file-exists", ggufFile.exists() && size > 0, "bytes=" + size);

        // ------------------------------------------------------------------
        // D. 裸读 GGUF + 回填推理
        // ------------------------------------------------------------------
        QwenTextExportSupport.section("E. GGUF 裸读 + 回填推理");
        Qwen2ForCausalLM fresh = null;
        try (GGUFReader reader = new GGUFReader(ggufFile)) {
            System.out.println("    version = " + reader.version());
            Map<String, Object> meta = reader.metadata();
            System.out.println("    metadata = " + meta);
            check("gguf/metadata", meta.containsKey("general.architecture"),
                    "architecture=" + meta.get("general.architecture"));

            Map<String, Tensor> all = reader.loadAll();
            System.out.println("    张量数 = " + all.size());
            check("gguf/tensor-count", all.size() > 100, "n=" + all.size());

            // 回填：新建同 dtype 实例 → 灌权重 → 前向
            fresh = QwenTextExportSupport.freshModel(l.config, device);
            int n = org.bytedeco.pytorch.data.safetensors.SafeTensors
                    .loadIntoModule(fresh, all, /*strict=*/false);
            System.out.println("    回填 " + n + " 个张量");
            check("gguf/load-into", n > 0, "n=" + n);

            long t2 = System.currentTimeMillis();
            Tensor ggufLogits = fresh.forward(inputIds);
            System.out.println("    gguf logits = "
                    + java.util.Arrays.toString(ggufLogits.shape())
                    + "  (" + (System.currentTimeMillis() - t2) + " ms)");

            double diff = QwenTextExportSupport.maxAbsDiff(eagerLogits, ggufLogits);
            System.out.println("    maxAbsDiff(eager, gguf) = " + diff);
            check("gguf/shape-match",
                    java.util.Arrays.equals(eagerLogits.shape(), ggufLogits.shape()),
                    "eager=" + java.util.Arrays.toString(eagerLogits.shape())
                            + " gguf=" + java.util.Arrays.toString(ggufLogits.shape()));
            check("gguf/numeric-match", diff < 1e-2, "diff=" + diff);
            check("gguf/finite", QwenTextExportSupport.isFinite(ggufLogits), "");
            // 用回填权重的模型再跑一遍 10 条对话（证明产物本身可用）。
            QwenTextExportSupport.section("F. 回填权重后的模型 —— 10 条对话推理");
            int hit = QwenTextExportSupport.runDialogues(l, g, null, fresh);
            check("dialogue/gguf-recall", hit >= 6, "hit=" + hit + "/10");

        } catch (Throwable t) {
            check("gguf/reload-infer", false, String.valueOf(t.getMessage()));
            t.printStackTrace();
        }


        QwenTextExportSupport.section("SUMMARY");
        System.out.println("passed=" + passed + " failed=" + failed);
        for (String f : failures) System.out.println("  FAIL " + f);
        if (failed > 0) System.exit(1);
    }
}
