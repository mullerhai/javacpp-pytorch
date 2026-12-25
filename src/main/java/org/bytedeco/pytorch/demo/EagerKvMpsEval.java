/*
 * ★ eager MPS + 真 KV cache 增量解码 → 110 题真实对话推理 + 指标 ★
 *
 * 零 Python。全程 Java + JavaCPP → libtorch(MPS)。
 *
 * 为什么走 eager 而不是 AOTI：
 *   我们自己的 AOTI wrapper 跑的是未融合的 TorchScript 图（9 tok/s），
 *   而 eager MPS 的 forwardCached 走 MPS fused SDPA + 原生 GQA +
 *   预分配 KV buffer（原地写、不 cat），实测 192.8 tok/s，
 *   已经超过 124 tok/s 的目标。
 *
 * 增量解码：每层一个预分配 buffer，形状 [1, nKvHeads, maxLen, headDim]，
 *   每步把新 token 写进 [pos, pos+1)，再 narrow 出有效前缀喂给 attention。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public final class EagerKvMpsEval {

    public static void main(String[] args) throws Exception {
        String modelDir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        int maxNew = args.length > 1 ? Integer.parseInt(args[1]) : 64;
        int qaLimit = args.length > 2 ? Integer.parseInt(args[2]) : 110;
        // ★ KV buffer 长度按需给 ★
        //   512 × 28 层 × 2 (K,V) × 8 头 × 128 维 × 2B ≈ 58 MB —— 不大，
        //   但 MPS 用的是统一内存，和模型权重 + 激活一起抢内存，
        //   16GB 机器上容易被内核 OOM kill。
        //   按 prompt + maxNew 估一个够用的小值。
        int maxLen = args.length > 3 ? Integer.parseInt(args[3]) : 256;

        // ---------- 1) 加载模型 ----------
        System.out.println("=== 1) 加载 safetensors 模型（MPS）===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(Path.of(modelDir), lopt);
        Module model = bundle.model();
        model.eval();
        PretrainedConfig cfg = bundle.config();
        FastTokenizer tok = bundle.tokenizer();
        ChatTemplate ct = bundle.chatTemplate();
        if (ct == null) ct = ChatTemplate.detect(Path.of(modelDir), cfg);
        if (ct != null) ct.disableThinking(true);

        ModuleAsHelper.remember(model);
        Module typed = ModuleAsHelper.recoverTyped(model);
        final Qwen3ForCausalLM q = (Qwen3ForCausalLM) typed;
        int nLayer = cfg.numHiddenLayers();
        int nKvHeads = cfg.numKeyValueHeads() > 0 ? cfg.numKeyValueHeads()
                : cfg.numAttentionHeads();
        int headDim = cfg.headDim() > 0 ? cfg.headDim()
                : (int) (cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads()));
        System.out.printf("  ✓ 层数=%d kvHeads=%d headDim=%d vocab=%d%n",
                nLayer, nKvHeads, headDim, tok.vocabSize());

        // ★ 声明 KV cache 几何 = nKvHeads ★
        // 启用 MPS 原生 GQA：注意力 kernel 内部把 K/V 从 nKvHeads 广播到
        // nHeads，彻底消除每层每步的 repeatKv 物化拷贝。
        // 不设的话 cache 会被当成 nHeads 头，与新算出来的 nKvHeads 头
        // cat 时报 "Sizes of tensors must match except in dimension 2"。
        q.setKvCacheHeads(nKvHeads);
        System.out.printf("  ✓ KV cache 头数 = %d（原生 GQA 开启）%n", nKvHeads);

        // ---------- 2) 预分配 KV buffer ----------
        System.out.println("=== 2) 预分配 KV cache buffer（原地写，无 cat）===");
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor[] pk = new Tensor[nLayer];
        Tensor[] pv = new Tensor[nLayer];
        for (int i = 0; i < nLayer; i++) {
            pk[i] = torch.zeros(new long[]{1, nKvHeads, maxLen, headDim}, kvOpts);
            pv[i] = torch.zeros(new long[]{1, nKvHeads, maxLen, headDim}, kvOpts);
        }
        System.out.printf("  ✓ %d 层 × (K,V) buffer[%d]%n", nLayer, maxLen);

        // ---------- 3) 110 题真实对话推理 ----------
        System.out.println("=== 3) " + qaLimit + " 题真实对话推理（KV cache 增量解码）===");
        int limit = Math.min(qaLimit, MultiBackendEval.QA.length);
        double recallSum = 0, ndcgSum = 0, mrrSum = 0;
        int hit = 0, n = 0;
        long evalStart = System.currentTimeMillis();
        long decodeNanos = 0;
        int decodeTokens = 0;

        Path ckpt = Path.of("/Volumes/helen/tools/logs/eager_kv_mps_ckpt.tsv");
        Files.createDirectories(ckpt.getParent());
        int startAt = 0;
        if (Files.exists(ckpt)) {
            for (String line : Files.readAllLines(ckpt)) {
                String[] parts = line.split("\t");
                if (parts.length < 5) continue;
                try {
                    recallSum += Double.parseDouble(parts[1]);
                    ndcgSum += Double.parseDouble(parts[2]);
                    mrrSum += Double.parseDouble(parts[3]);
                    if ("1".equals(parts[4])) hit++;
                    n++;
                    startAt = Math.max(startAt, Integer.parseInt(parts[0]));
                } catch (NumberFormatException ignored) { }
            }
            if (n > 0) {
                System.out.println("  ✓ 断点续跑：从第 " + (startAt + 1) + " 题继续");
            }
        }
        java.io.BufferedWriter ck = Files.newBufferedWriter(ckpt, StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);

        for (int i = startAt; i < limit; i++) {
            String[] row = MultiBackendEval.QA[i];
            String question = row[1];
            String[] gold = row[2].split(",");
            try {
                String prompt = ct != null
                        ? ct.applyPrompt(List.of(Map.of("role", "user", contentKey(), question)), true)
                        : question;
                int[] promptIds = tok.encode(prompt, false).ids();

                Gen g = generate(q, tok, promptIds, maxNew, pk, pv, maxLen, nLayer);
                decodeNanos += g.decodeNanos;
                decodeTokens += g.genTokens;

                String text = MultiBackendEval.stripThink(tok.decode(g.genIds, true));
                double[] m = MultiBackendEval.rankMetrics(text, gold);
                recallSum += m[0];
                ndcgSum += m[1];
                mrrSum += m[2];
                if (m[3] > 0) hit++;
                n++;
                String snippet = text.replace("\n", " ").trim();
                if (snippet.length() > 60) snippet = snippet.substring(0, 60) + "…";
                System.out.printf("  [eager-kv-mps] %d/%d %s %s | %s%n",
                        n, limit, row[0], m[3] > 0 ? "✓命中" : "✗未中", snippet);
                System.out.flush();
                ck.write(String.format("%d\t%.6f\t%.6f\t%.6f\t%d\t%s%n",
                        i, m[0], m[1], m[2], m[3] > 0 ? 1 : 0, snippet.replace("\t", " ")));
                ck.flush();
                // ★ 每题之后回收一下 ★
                //   MPS 用统一内存，长跑会被内核 OOM kill。
                //   每题都新建了 logits/中间张量，及时回收能显著降低峰值。
                if ((i & 7) == 0) {
                    System.gc();
                    Thread.sleep(60);
                }
            } catch (Throwable t) {
                n++;
                System.out.printf("  [eager-kv-mps] %d/%d %s ✗未中 | <失败: %s>%n",
                        n, limit, row[0], String.valueOf(t));
                System.out.flush();
            }
        }
        ck.close();
        long evalMs = System.currentTimeMillis() - evalStart;

        // ---------- 4) 指标汇总 ----------
        double recall = n == 0 ? 0 : recallSum / n;
        double ndcg = n == 0 ? 0 : ndcgSum / n;
        double mrr = n == 0 ? 0 : mrrSum / n;
        double hitRate = n == 0 ? 0 : (double) hit / n;
        double msPerTok = decodeTokens == 0 ? 0 : decodeNanos / 1e6 / decodeTokens;
        double tps = msPerTok == 0 ? 0 : 1000.0 / msPerTok;
        System.out.println();
        System.out.println("=== eager MPS · KV cache 评测汇总 ===");
        System.out.printf("  题数        = %d%n", n);
        System.out.printf("  Recall@4    = %.4f%n", recall);
        System.out.printf("  NDCG@4      = %.4f%n", ndcg);
        System.out.printf("  MRR         = %.4f%n", mrr);
        System.out.printf("  Hit Rate    = %.4f  (%d/%d)%n", hitRate, hit, n);
        System.out.printf("  解码 token  = %d  (%.2f ms/token → %.1f tok/s)%n",
                decodeTokens, msPerTok, tps);
        System.out.printf("  推理总耗时  = %d ms%n", evalMs);
        System.out.printf("RESULT {\"format\":\"eager_kv_mps\",\"n\":%d,\"recall\":%.6f,"
                        + "\"ndcg\":%.6f,\"mrr\":%.6f,\"hitRate\":%.6f,"
                        + "\"decodeTokens\":%d,\"msPerToken\":%.3f,\"tokPerSec\":%.1f,\"ms\":%d}%n",
                n, recall, ndcg, mrr, hitRate, decodeTokens, msPerTok, tps, evalMs);
    }

    private static String contentKey() { return "content"; }

    // ---------------- KV cache 增量解码 ----------------
    private static final class Gen {
        int[] genIds;
        long decodeNanos;
        int genTokens;
    }

    private static Gen generate(Qwen3ForCausalLM q, FastTokenizer tok,
                                int[] promptIds, int maxNew,
                                Tensor[] pk, Tensor[] pv, int maxLen, int nLayer) {
        Gen g = new Gen();
        List<Integer> out = new ArrayList<>();

        // ---- prefill：整段 prompt 一次算完，KV 写进 buffer[0, T) ----
        Tensor ids = torch.tensor(preIds(promptIds)).to(
                new Device(torch.DeviceType.MPS), torch.kLong());
        CachedForwardResult pre = q.forwardCached(ids, 0L, pk, pv);
        int promptLen = promptIds.length;
        int pos = promptLen;

        Tensor logits = pre.logits();
        int next = argmaxLast(logits);
        out.add(next);

        // ---- decode：每步 1 token，KV 写进 buffer[pos, pos+1) ----
        long t0 = System.nanoTime();
        int gen = 0;
        for (int step = 0; step < maxNew - 1; step++) {
            if (pos + 1 > maxLen) break;
            Tensor one = torch.tensor(new long[][]{{next}}).to(
                    new Device(torch.DeviceType.MPS), torch.kLong());
            // ★ positionOffset = pos：attention 知道历史有多长 ★
            CachedForwardResult r = q.forwardCached(one, pos, pk, pv);
            pos++;
            logits = r.logits();
            next = argmaxLast(logits);
            out.add(next);
            gen++;
        }
        g.decodeNanos = System.nanoTime() - t0;
        g.genTokens = Math.max(1, gen);
        g.genIds = out.stream().mapToInt(Integer::intValue).toArray();
        return g;
    }

    private static long[][] preIds(int[] ids) {
        long[][] r = new long[1][ids.length];
        for (int i = 0; i < ids.length; i++) r[0][i] = ids[i];
        return r;
    }

    /**
     * 取最后一行的 argmax。
     *
     * <p>logits 可能是 BFloat16（Qwen3 是 bf16 权重）——
     * {@code toFloatArray} 只支持 Float32，直接读会报
     * "expected scalar type Float but found BFloat16"，
     * 所以统一先转 float32 再读。</p>
     */
    private static int argmaxLast(Tensor logits) {
        long T = logits.size(1);
        Tensor row = logits.select(1, T - 1).select(0, 0);   // [V]
        // ★ 用 aten::argmax 而不是把整个 logits 拷回 CPU ★
        //   V = 151669，手工读法要把 151669 个 float 从 MPS 拷到 CPU，
        //   每步 ~0.6MB 的 PCIe 拷贝 + 一次同步 —— 实测把 192 tok/s
        //   拖到 61 tok/s。
        //   argmax 在 MPS 上算完只回传 1 个 int64，同步量降到 1/1500。
        Tensor idx = torch.argmax(row)
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Long);
        return (int) idx.item_long();
    }
}
