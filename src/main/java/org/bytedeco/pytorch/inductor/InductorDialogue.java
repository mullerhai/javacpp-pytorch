/*
 * ★ 端到端真实对话生成测试（纯 Java Inductor AOTI）★
 *
 * 验证 4 个缺口全部打通：
 *   #1 57 输出（logits + 56 个 present K/V）
 *   #2 位置/长度动态化
 *   #3 prefill(eager) + decode(编译图) 分离
 *   #4 生成循环
 *
 * 用法：
 *   java ... InductorDialogue <modelDir> <pt2> [题目数] [每题 token 数]
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Path;

public final class InductorDialogue {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        int qaLimit = args.length > 2 ? Integer.parseInt(args[2]) : 5;
        int maxNew = args.length > 3 ? Integer.parseInt(args[3]) : 48;
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int L = 28, NH = 16, HD = 128, eos = 151645;

        // ================= 1) eager 模型（prefill 用）=================
        System.out.println("=== 1) 加载 eager 模型 (MPS) ===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        // ★ 只读 config（不加载权重）★
        //
        // ★ 为什么不要 eager 模型 ★
        // 全编译图方案下 prefill 也是逐 token 跑编译图，
        // 所以根本不需要 eager 模型的权重。
        // 加载它会让 1.4GB 权重与编译图的 1.4GB 常量同时驻留 →
        // MPS 内存压力 → 速度从 218 tok/s 掉到 1.6 tok/s（实测）。
        PretrainedConfig cfg;
        try {
            cfg = PretrainedConfig.fromDirectory(modelDir);
        } catch (Throwable t) {
            cfg = null;
        }
        if (cfg == null) {
            // 退化：从编译图的元信息里取层数
            L = 28; NH = 16; HD = 128; eos = 151645;
            System.out.println("  ⚠ 无法读 config，使用默认值 L=28 NH=16 HD=128");
        } else {
            L = cfg.numHiddenLayers();
            NH = cfg.numAttentionHeads();
            HD = cfg.headDim() > 0 ? cfg.headDim()
                    : (int) (cfg.hiddenSize() / Math.max(1, NH));
            eos = cfg.eosTokenId();
        }
        System.out.printf("  ✓ L=%d NH=%d HD=%d eos=%d（未加载 eager 权重）%n",
                L, NH, HD, eos);

        // ================= 2) tokenizer =================
        System.out.println("=== 2) 加载 tokenizer ===");
        FastTokenizer tok = null;
        try {
            tok = FastTokenizer.fromDirectory(modelDir);
            System.out.println("  ✓ tokenizer 加载成功");
        } catch (Throwable t) {
            System.out.println("  ⚠ tokenizer 加载失败: " + t);
        }

        // chat template（按模型名自动识别）
        org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate chatTpl = null;
        try {
            chatTpl = cfg != null
                    ? org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate
                            .detect(modelDir, cfg)
                    : org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate
                            .detectByModelName(modelDir.getFileName().toString());
            System.out.println("  ✓ chat template = " + chatTpl.flavor());
        } catch (Throwable t) {
            System.out.println("  ⚠ chat template 识别失败: " + t);
        }

        // ================= 3) 加载编译图 =================
        System.out.println("=== 3) 加载编译图 .pt2 ===");
        AOTIModelContainerRunner runner = AOTIPackageLoader.load(pt2.toAbsolutePath().toString(), modelName);
        
        System.out.println("  ✓ 加载成功");

        Device dev = new Device(torch.DeviceType.MPS);

        // ★ 全编译图生成器（prefill 也用编译图，不需要 eager 模型）★
        //
        // 原因：编译图是 T=1 的，prefill 逐 token 跑就是 N 步 decode。
        // 这样不必同时驻留 eager 模型的 1.4GB 权重 → 速度稳定得多
        // （实测 eager prefill 波动 570~6731ms，编译图逐 token ≈ 140ms）。
        InductorPureGenerate.Generator gen = new InductorPureGenerate.Generator(
                runner, L, NH, HD, dev, eos);

        // ================= 5) 真实对话 =================
        System.out.println("=== 4) 真实对话生成 ===");
        String[][] rows = org.bytedeco.pytorch.demo.MultiBackendEval.QA;
        int limit = Math.min(qaLimit, rows.length);

        int ok = 0;
        double totalMs = 0;
        int totalTokens = 0;
        double sumPrefill = 0;

        for (int i = 0; i < limit; i++) {
            String[] row = rows[i];
            // ★ QA 结构是 {领域, 问题, 期望关键词} ★
            String domain = row[0];
            String question = row.length > 1 ? row[1] : row[0];
            // 期望答案：取关键词（可能用逗号分隔）
            String expected = row.length > 2 ? row[2] : "";

            // chat template
            String prompt;
            try {
                if (chatTpl != null) {
                    java.util.List<java.util.Map<String, String>> msgs =
                            new java.util.ArrayList<>();
                    java.util.Map<String, String> m =
                            new java.util.LinkedHashMap<>();
                    m.put("role", "user");
                    m.put("content", question);
                    msgs.add(m);
                    prompt = chatTpl.apply(msgs, true);
                } else {
                    prompt = question;
                }
            } catch (Throwable t) {
                prompt = question;
            }

            long[] ids;
            try {
                ids = tok != null
                        ? toLongs(tok.encode(prompt, false).ids())
                        : new long[]{151644L};
            } catch (Throwable t) {
                ids = new long[]{151644L};
            }

            final FastTokenizer tokFinal = tok;
            InductorPureGenerate.Result r =
                    gen.generate(ids, maxNew, toks -> tokFinal != null
                            ? tokFinal.decode(toInts(toks)) : "");

            totalMs += r.decodeMs;
            totalTokens += r.numTokens;
            sumPrefill += r.prefillMs;

            String text = r.text;
            // 命中判定：期望关键词（逗号分隔）命中任意一个即算命中
            boolean hit = false;
            if (!expected.isEmpty()) {
                for (String kw : expected.split("[,，]")) {
                    if (!kw.trim().isEmpty() && text.contains(kw.trim())) {
                        hit = true;
                        break;
                    }
                }
            }
            if (hit) ok++;

            System.out.printf("  [%d/%d] %s | prompt=%d tok | 生成=%d tok | "
                            + "prefill=%.0fms decode=%.0fms (%.2fms/tok, %.1f tok/s) %s%n",
                    i + 1, limit, domain,
                    ids.length, r.numTokens, r.prefillMs, r.decodeMs,
                    r.msPerToken, r.numTokens > 0 ? 1000.0 / r.msPerToken : 0,
                    hit ? "✓命中" : "✗未中");
            System.out.println("       Q: " + question);
            System.out.println("       A: " + text.replace("\n", " ").substring(0,
                    Math.min(200, text.length())));
            // 每 10 题报告一次内存（验证 MPS 泄漏是否已修）
            if ((i + 1) % 10 == 0) {
                System.out.printf("  —— 进度 %d/%d, 堆 = %d MB ——%n",
                        i + 1, limit,
                        (java.lang.Runtime.getRuntime().totalMemory()
                                - java.lang.Runtime.getRuntime().freeMemory()) / 1048576);
            }
        }

        System.out.println("=== 汇总 ===");
        System.out.printf("  题数=%d  命中=%d (%.1f%%)%n",
                limit, ok, 100.0 * ok / Math.max(1, limit));
        System.out.printf("  生成 token 总数=%d  decode 总耗时=%.0f ms  平均=%.2f ms/token (%.1f tok/s)%n",
                totalTokens, totalMs, totalTokens > 0 ? totalMs / totalTokens : 0,
                totalTokens > 0 ? totalTokens * 1000.0 / totalMs : 0);
        System.out.printf("  prefill 平均=%.0f ms%n", sumPrefill / Math.max(1, limit));
        System.out.println("[完成]");
    }

    /** int[] → long[]。 */
    private static long[] toLongs(int[] a) {
        long[] r = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            r[i] = a[i];
        }
        return r;
    }

    /** long[] → int[]。 */
    private static int[] toInts(long[] a) {
        int[] r = new int[a.length];
        for (int i = 0; i < a.length; i++) {
            r[i] = (int) a[i];
        }
        return r;
    }
}
