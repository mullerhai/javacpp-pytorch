/*
 * TensorFold 1:1 企业级复刻 —— MPS 原生推理基准。
 *
 * <p>验证的是<b>真实</b>的 MPS GPU 推理：</p>
 * <ul>
 *   <li><b>本地解码</b>：KV 缓存 + 每步单 token 前向，测 prefill/decode 吞吐与 TTFT；</li>
 *   <li><b>投机解码</b>：草稿树一次验证多个 token，测加速比与接受率；</li>
 *   <li><b>前缀复用</b>：相同 prompt 的 KV 复用，测命中收益；</li>
 *   <li><b>连续批处理</b>：多条序列共享一次 forward。</li>
 * </ul>
 *
 * <p>所有指标对齐 TensorFold 官方定义（{@code delivery_tps} / {@code ttft_seconds} /
 * {@code server_decode_tps} / {@code prefill_seconds}）。</p>
 */
package org.bytedeco.pytorch.tensorfold.bench;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.modeling.Qwen2ForCausalLM;
import org.bytedeco.pytorch.tensorfold.engine.TensorFoldMpsKernel;
import org.bytedeco.pytorch.tensorfold.spec.TensorFoldDraftTree;
import org.bytedeco.pytorch.tensorfold.spec.TensorFoldFlashNext;

import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * TensorFold MPS 原生推理基准。
 */
public final class TensorFoldMpsBench {

    public static void main(String[] args) throws Exception {
        String modelPath = args.length > 0
                ? args[0]
                : "/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen__Qwen2.5-0.5B-Instruct";
        int promptLen = args.length > 1 ? Integer.parseInt(args[1]) : 128;
        int newTokens = args.length > 2 ? Integer.parseInt(args[2]) : 32;
        int repeat = args.length > 3 ? Integer.parseInt(args[3]) : 3;
        // dtype：bf16 / fp16 / fp32（MPS 上 bf16 是最快路径）
        String dtype = args.length > 4 ? args[4] : "bf16";

        System.out.println("================================================================");
        System.out.println("  TensorFold MPS 原生推理基准");
        System.out.println("================================================================");
        System.out.println("  模型路径   : " + modelPath);
        System.out.println("  prompt 长度 : " + promptLen + "，输出 : " + newTokens
                + "，重复 : " + repeat);
        System.out.println("  设备       : MPS（Apple Silicon Metal），dtype = " + dtype);
        System.out.println();

        long t0 = System.nanoTime();
        AutoModelForCausalLM.LoadOptions opts = new AutoModelForCausalLM.LoadOptions()
                .device("mps")
                .dtype(dtype);
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromLocal(
                Paths.get(modelPath), opts);
        long loadMs = (System.nanoTime() - t0) / 1_000_000L;
        System.out.println("[1] 模型加载完成，耗时 " + loadMs + " ms");
        System.out.println("    加载报告 : " + bundle.loadReport());

        Module model = bundle.model();
        try (TensorFoldMpsKernel kernel = new TensorFoldMpsKernel(model)) {
            System.out.println("[2] 权重已全部搬到 MPS");
            verifyDevice(model, "模型");

            Random rnd = new Random(1234);
            int[] prompt = new int[promptLen];
            for (int i = 0; i < promptLen; i++) prompt[i] = 1000 + rnd.nextInt(50000);

            // ---------- 3. 本地解码（KV 缓存） ----------
            System.out.println();
            System.out.println("--- 本地解码（KV 缓存 + 每步单 token MPS 前向）---");
            TensorFoldBenchSample bench = new TensorFoldBenchSample();
            double sumPrefillMs = 0, sumDecodeMs = 0, sumTtftMs = 0;
            int layers = 24, heads = 14, headDim = 64;
            // ★ KV 缓存的 dtype 必须和模型权重一致，否则 copy_ 会报 dtype 不匹配
            org.bytedeco.pytorch.global.torch.ScalarType kvDtype =
                    TensorFoldMpsKernel.probeDtype(model);
            System.out.println("    KV 缓存 dtype = " + kvDtype);
            for (int rep = 0; rep < repeat; rep++) {
                TensorFoldBenchSample.Sample s = new TensorFoldBenchSample.Sample();
                s.fixtureId = "local_decode";
                s.repeat = rep;
                s.seed = 1234L;

                long p0 = System.nanoTime();
                // ★ 用 KvState：预分配 + O(1) 追加，历史不会丢
                TensorFoldMpsKernel.KvState state =
                        kernel.newKvState(layers, heads, headDim,
                                promptLen + newTokens + 16, kvDtype);
                TensorFoldMpsKernel.CachedResult pre =
                        TensorFoldMpsKernel.forwardWithState(model, state, prompt);
                long prefillNs = System.nanoTime() - p0;
                sumPrefillMs += prefillNs / 1e6d;

                // 第一个 token
                int first = kernel.argmax(pre.logits);
                long ttftNs = System.nanoTime() - p0;
                sumTtftMs += ttftNs / 1e6d;

                // decode：每步只算 1 个 token，复用 KV
                long d0 = System.nanoTime();
                int[] generated = new int[newTokens];
                generated[0] = first;
                for (int i = 1; i < newTokens; i++) {
                    TensorFoldMpsKernel.CachedResult step =
                            TensorFoldMpsKernel.forwardWithState(model, state,
                                    new int[]{generated[i - 1]});
                    generated[i] = kernel.argmax(step.logits);
                    step.logits.close();
                }
                long decodeNs = System.nanoTime() - d0;
                sumDecodeMs += decodeNs / 1e6d;
                pre.logits.close();
                state.close();

                s.promptTokens = promptLen;
                s.completionTokens = newTokens;
                s.prefillSeconds = prefillNs / 1e9d;
                s.ttftSeconds = ttftNs / 1e9d;
                s.serverDecodeSeconds = decodeNs / 1e9d;
                s.deliverySeconds = (prefillNs + decodeNs) / 1e9d;
                s.endToEndSeconds = s.deliverySeconds;
                s.tokenSha = TensorFoldBenchSample.tokenSha(generated);
                bench.add(s);
                System.out.println(String.format(
                        "  第 %d 轮: prefill=%.2fms  TTFT=%.2fms  decode(%d tok)=%.2fms  → %.1f tok/s",
                        rep + 1, s.prefillSeconds * 1000, s.ttftSeconds * 1000,
                        newTokens, s.serverDecodeSeconds * 1000, s.serverDecodeTps));
            }
            TensorFoldBenchSample.Summary sum = bench.summarize();
            System.out.println();
            System.out.println("  汇总 : " + sum);
            System.out.printf("  性能  : 平均 prefill %.2f ms（%.0f tok/s）｜ 平均 TTFT %.2f ms%n",
                    sumPrefillMs / repeat, promptLen / (sumPrefillMs / repeat / 1000.0d),
                    sumTtftMs / repeat);
            System.out.printf("  性能  : 平均 decode %.2f ms（%.0f tok/s，单 token 步）%n",
                    sumDecodeMs / repeat, newTokens / (sumDecodeMs / repeat / 1000.0d));

            // ---------- 4. 投机解码 ----------
            System.out.println();
            System.out.println("--- 投机解码（草稿树一次验证多 token）---");
            benchSpeculative(model, kernel, prompt, newTokens, rnd, kvDtype);

            // ---------- 5. 前缀复用 ----------
            System.out.println();
            System.out.println("--- 前缀复用（相同 prompt 的 KV 直接复用）---");
            benchPrefixReuse(model, kernel, prompt, repeat, kvDtype);

            // ---------- 6. 连续批处理 ----------
            System.out.println();
            System.out.println("--- 连续批处理（多序列共享一次 forward）---");
            benchContinuousBatching(model, kernel, prompt, 8, newTokens);

            // ---------- 7. MPS 占满测试（批量并行解码） ----------
            System.out.println();
            System.out.println("--- MPS 占满测试（批量并行解码，扫 batch 规模）---");
            benchMpsSaturation(model, kernel, promptLen, newTokens, kvDtype);

            System.out.println();
            System.out.println("[统计] MPS 前向次数 = " + kernel.forwardCount()
                    + "，前向 token 数 = " + kernel.forwardTokens());
        }
        System.out.println();
        System.out.println("================================================================");
        System.out.println("  基准完成");
        System.out.println("================================================================");
    }

    /** 投机解码基准：草稿树 vs 朴素解码。 */
    private static void benchSpeculative(Object model, TensorFoldMpsKernel kernel,
                                         int[] prompt, int newTokens, Random rnd,
                                         org.bytedeco.pytorch.global.torch.ScalarType kvDtype) {
        int depth = 4;
        int layers = 24, heads = 14, headDim = 64;

        // 基线：KV 缓存的单 token 解码
        long baseStart = System.nanoTime();
        TensorFoldMpsKernel.KvState baseState =
                kernel.newKvState(layers, heads, headDim, prompt.length + newTokens + 16, kvDtype);
        TensorFoldMpsKernel.CachedResult base =
                TensorFoldMpsKernel.forwardWithState(model, baseState, prompt);
        int[] baseOut = new int[newTokens];
        baseOut[0] = kernel.argmax(base.logits);
        for (int i = 1; i < newTokens; i++) {
            TensorFoldMpsKernel.CachedResult step = TensorFoldMpsKernel.forwardWithState(
                    model, baseState, new int[]{baseOut[i - 1]});
            baseOut[i] = kernel.argmax(step.logits);
            step.logits.close();
        }
        long baseNs = System.nanoTime() - baseStart;
        baseState.close();

        // 投机解码：每轮一次 forward 验证 depth 个草稿
        long specStart = System.nanoTime();
        int[] specOut = new int[newTokens];
        int produced = 0;
        int acceptedTotal = 0;
        int rounds = 0;

        // 投机路径的 KV 状态：草稿被拒时回退
        TensorFoldMpsKernel.KvState state =
                kernel.newKvState(layers, heads, headDim, prompt.length + newTokens * 2 + 64, kvDtype);
        // 先做 prefill
        TensorFoldMpsKernel.CachedResult pre =
                TensorFoldMpsKernel.forwardWithState(model, state, prompt);
        int pending = kernel.argmax(pre.logits);   // 第一个已确定的 token（尚未进 KV）
        // 上一轮的 top-k，作为草稿源
        int[] topk = kernel.topKLast(pre.logits, depth + 2);
        pre.logits.close();

        while (produced < newTokens && rounds < newTokens * 8) {
            // ★★★ 自草稿（self-drafting）★★★：
            //   用目标模型自己的 top-k 作为草稿源 —— 这是唯一能测出真实接受率的策略。
            //   随机草稿的接受率恒为 0，对评估毫无意义。
            //
            //   草稿结构：draft[0] = pending（当前 token），
            //   draft[1..depth] = 从模型分布里按 top-k 序取的后续 token。
            int[] draft = new int[depth + 1];
            draft[0] = pending;
            int[] h = new int[produced + 1];
            for (int i = 0; i < produced; i++) h[i] = specOut[i];
            h[produced] = pending;
            int[] tmp = new int[depth];
            int k = TensorFoldFlashNext.copyDrafts(h, 3, tmp);
            // copyDrafts 的结果落在 tmp[0..k-1]，
            // 我们需要它们落在 draft[1..k]（draft[0] 留给 pending）
            if (k > 0) {
                System.arraycopy(tmp, 0, draft, 1, Math.min(k, depth));
            }
            // 没抄到的部分用模型 top-k 补齐
            if (topk != null) {
                for (int i = 0; i < depth; i++) {
                    int idx = 1 + i;
                    if (draft[idx] == 0 && idx < topk.length) {
                        draft[idx] = topk[idx];
                    }
                }
            }
            for (int i = 1; i <= depth; i++) {
                if (draft[i] == 0) draft[i] = 1000 + rnd.nextInt(50000);
            }

            // ★ 一次 forward 覆盖 depth+1 个位置 → depth+1 个 picks
            TensorFoldMpsKernel.CachedResult step =
                    TensorFoldMpsKernel.forwardWithState(model, state, draft);
            long[] shape = step.logits.shape();
            int seq = (int) shape[shape.length - 2];
            int[] picks = kernel.argmaxRange(step.logits, 0, seq);
            // 顺便取本轮的 top-k，作为下一轮的草稿源
            topk = kernel.topKLast(step.logits, depth + 2);
            step.logits.close();

            TensorFoldDraftTree.VerifyResult vr = TensorFoldDraftTree.verify(draft, null, picks);
            int accepted = vr.acceptedCount();
            acceptedTotal += accepted;
            for (int i = 0; i < accepted && produced < newTokens; i++) {
                specOut[produced++] = vr.acceptedTokens[i];
            }
            int next = vr.nextToken;
            if (produced < newTokens) {
                specOut[produced++] = next;
            }
            // ★ 回退 KV：喂进去的是 draft[0..depth]，只有 draft[0..accepted] 是对的
            int rollback = depth - accepted;
            if (rollback > 0) state.rollback(rollback);
            pending = next;
            rounds++;
        }
        long specNs = System.nanoTime() - specStart;
        state.close();

        System.out.printf("  基线解码 : %d token 用时 %.2f ms（%.0f tok/s）%n",
                newTokens, baseNs / 1e6d, newTokens / (baseNs / 1e9d));
        System.out.printf("  投机解码 : 产出 %d token 用时 %.2f ms（%.0f tok/s），轮数 %d，平均接受 %.2f/%d%n",
                produced, specNs / 1e6d, produced / (specNs / 1e9d), rounds,
                (double) acceptedTotal / Math.max(1, rounds), depth);
        System.out.printf("  加速比   : %.2fx%n", (double) baseNs / Math.max(1, specNs));
    }

    /**
     * 前缀复用基准 —— <b>公平对比</b>。
     *
     * <p>对比两条路径产出<b>同样多</b> token 的耗时：</p>
     * <ul>
     *   <li>冷路径：每次都从零 prefill 整个 prompt + decode N 个 token；</li>
     *   <li>热路径：prefill 一次，后续请求只补自己新增的那几个 token。</li>
     * </ul>
     */
    private static void benchPrefixReuse(Object model, TensorFoldMpsKernel kernel,
                                         int[] prompt, int repeat,
                                         org.bytedeco.pytorch.global.torch.ScalarType kvDtype) {
        int layers = 24, heads = 14, headDim = 64;
        int n = 8;   // 每次请求新增的 token 数

        // 冷路径：N 次完整的 prefill+decode
        long t0 = System.nanoTime();
        for (int r = 0; r < repeat; r++) {
            TensorFoldMpsKernel.KvState s =
                    kernel.newKvState(layers, heads, headDim, prompt.length + n + 16, kvDtype);
            TensorFoldMpsKernel.CachedResult pre =
                    TensorFoldMpsKernel.forwardWithState(model, s, prompt);
            for (int i = 0; i < n; i++) {
                TensorFoldMpsKernel.CachedResult step =
                        TensorFoldMpsKernel.forwardWithState(model, s, new int[]{42});
                step.logits.close();
            }
            pre.logits.close();
            s.close();
        }
        long coldNs = (System.nanoTime() - t0) / repeat;

        // 热路径：prefill 一次，之后只算新增的 token
        long t1 = System.nanoTime();
        TensorFoldMpsKernel.KvState hot =
                kernel.newKvState(layers, heads, headDim, prompt.length + n * repeat + 16, kvDtype);
        TensorFoldMpsKernel.CachedResult pre =
                TensorFoldMpsKernel.forwardWithState(model, hot, prompt);
        long hotPrefillNs = System.nanoTime() - t1;
        long t2 = System.nanoTime();
        for (int r = 0; r < repeat; r++) {
            for (int i = 0; i < n; i++) {
                TensorFoldMpsKernel.CachedResult step =
                        TensorFoldMpsKernel.forwardWithState(model, hot, new int[]{42});
                step.logits.close();
            }
        }
        long hotDecodeNs = (System.nanoTime() - t2);
        hot.close();

        System.out.printf("  冷路径（每次全量 prefill %d + decode %d）：%.2f ms/次（%.0f tok/s）%n",
                prompt.length, n, coldNs / 1e6d, n / (coldNs / 1e9d));
        System.out.printf("  热路径（prefill 一次 %.2f ms + decode %d×%d）：%.2f ms/次（%.0f tok/s）%n",
                hotPrefillNs / 1e6d, n, repeat, hotDecodeNs / repeat / 1e6d,
                n / (hotDecodeNs / repeat / 1e9d));
        System.out.printf("  前缀复用提速 : %.2fx%n", (double) coldNs / Math.max(1, hotDecodeNs / repeat));
    }

    /** 连续批处理基准。 */
    private static void benchContinuousBatching(Object model, TensorFoldMpsKernel kernel,
                                                int[] prompt, int nSeq, int newTokens) {
        // 拼批：n 条序列一次 forward
        long t0 = System.nanoTime();
        List<int[]> batch = new ArrayList<>();
        for (int i = 0; i < nSeq; i++) {
            int[] ids = Arrays.copyOf(prompt, prompt.length);
            ids[0] = ids[0] + i;   // 轻微区分
            batch.add(ids);
        }
        Tensor logits = kernel.forwardBatch(batch);
        long batchNs = System.nanoTime() - t0;

        // 逐条串行：n 次 forward
        long t1 = System.nanoTime();
        for (int i = 0; i < nSeq; i++) {
            Tensor l = kernel.forward(prompt);
            l.close();
        }
        long serialNs = System.nanoTime() - t1;

        System.out.printf("  %d 条序列拼批 : %.2f ms（%.0f tok/s 合计）%n",
                nSeq, batchNs / 1e6d, (long) nSeq * prompt.length / (batchNs / 1e9d));
        System.out.printf("  %d 条序列串行 : %.2f ms（%.0f tok/s 合计）%n",
                nSeq, serialNs / 1e6d, (long) nSeq * prompt.length / (serialNs / 1e9d));
        System.out.printf("  拼批加速比   : %.2fx%n", (double) serialNs / Math.max(1, batchNs));
        logits.close();
    }

    /**
     * <b>MPS 占满测试</b> —— 扫 batch 规模，找 GPU 吞吐拐点。
     *
     * <p>单序列解码时每步只算 1 个 token，GPU 矩阵乘的并行度极低，
     * MPS 利用率长期在 20% 上下。这里用 B 条序列并行解码，
     * 一次 forward 推进 B 个 token，把 GPU 喂饱。</p>
     */
    private static void benchMpsSaturation(Object model, TensorFoldMpsKernel kernel,
                                          int promptLen, int newTokens,
                                          org.bytedeco.pytorch.global.torch.ScalarType kvDtype) {
        int layers = 24, heads = 14, headDim = 64;
        int[] batchSizes = {1, 2, 4, 8, 16, 32, 64, 128};
        Random rnd = new Random(99);
        System.out.printf("  %-8s %-12s %-12s %-10s %-10s%n",
                "batch", "总tok/s", "单序列tok/s", "步耗时ms", "相对batch1");
        double baseTps = 0.0d;
        for (int b : batchSizes) {
            // 构造 B 条不同 prompt
            int[][] prompts = new int[b][];
            for (int i = 0; i < b; i++) {
                prompts[i] = new int[promptLen];
                for (int j = 0; j < promptLen; j++) {
                    prompts[i][j] = 1000 + rnd.nextInt(50000);
                }
                prompts[i][0] = 1000 + i;   // 让每条序列不同
            }
            try {
                // 预热
                runBatchDecode(model, kernel, prompts, 2, layers, heads, headDim,
                        promptLen + newTokens + 16, kvDtype, false);

                long t0 = System.nanoTime();
                int produced = runBatchDecode(model, kernel, prompts, newTokens, layers, heads,
                        headDim, promptLen + newTokens + 16, kvDtype, true);
                long ns = System.nanoTime() - t0;

                double totalTps = produced / (ns / 1e9d);
                double perSeqTps = totalTps / b;
                double stepMs = ns / 1e6d / newTokens;
                if (b == 1) baseTps = totalTps;
                System.out.printf("  %-8d %-12.1f %-12.1f %-10.2f %-10.2fx%n",
                        b, totalTps, perSeqTps, stepMs, baseTps > 0 ? totalTps / baseTps : 1.0d);
            } catch (Exception e) {
                System.out.printf("  %-8d 失败: %s%n", b, e.getMessage());
                if (System.getProperty("pytorch.debugDevice") != null) {
                    e.printStackTrace(System.out);
                }
            } finally {
                // ★ 释放 MPS 缓存，否则上一轮 batch 的 KV 缓冲会一直占着显存，
                //   扫大 batch 时必然 OOM。
                //   JavaCPP 的 Tensor 是 @ByVal 引用计数对象，靠 GC 回收；
                //   热循环里显式 System.gc() + emptyCache() 能立刻把显存还给 MPS。
                try { System.gc(); } catch (Throwable ignored) {}
                try { torch.emptyCache(); } catch (Throwable ignored) {}
            }
        }
    }

    /**
     * 跑一轮批量解码（B 条序列并行，每步各推进 1 token）。
     *
     * @return 产出的 token 总数
     */
    private static int runBatchDecode(Object model, TensorFoldMpsKernel kernel,
                                      int[][] prompts, int steps, int layers, int heads,
                                      int headDim, int maxLen,
                                      org.bytedeco.pytorch.global.torch.ScalarType kvDtype,
                                      boolean collect) {
        int b = prompts.length;
        TensorFoldMpsKernel.BatchKvState state =
                kernel.newBatchKvState(b, layers, heads, headDim, maxLen, kvDtype);
        try {
            // ★ Prefill：B 条序列一次 forward，KV 直接进状态
            Tensor pre = TensorFoldMpsKernel.prefillBatch(model, state, prompts);
            int[] first = kernel.argmaxBatchLast(pre);
            pre.close();

            int[] cur = new int[b];
            System.arraycopy(first, 0, cur, 0, b);
            int produced = b;
            for (int s = 0; s < steps; s++) {
                Tensor logits = TensorFoldMpsKernel.decodeStep(model, state, cur);
                int[] picks = kernel.argmaxBatchLast(logits);
                logits.close();
                System.arraycopy(picks, 0, cur, 0, b);
                produced += b;
            }
            return produced;
        } finally {
            state.close();
        }
    }

    /** 校验模型的参数确实在 MPS 上。 */    private static void verifyDevice(Module model, String label) {
        try {
            org.bytedeco.pytorch.StringTensorDict params = model.named_parameters();
            if (params == null || params.size() == 0) {
                System.out.println("    " + label + "：无参数可校验");
                return;
            }
            int mpsCount = 0;
            org.bytedeco.pytorch.StringTensorDictItemVector items = params.items();
            for (long i = 0; i < items.size(); i++) {
                org.bytedeco.pytorch.Tensor p = items.get(i).value();
                if (p != null && p.device().is_mps()) mpsCount++;
            }
            System.out.println("    " + label + "：参数 " + params.size() + " 个，其中 MPS 上 "
                    + mpsCount + " 个");
        } catch (Exception e) {
            System.out.println("    " + label + "：设备校验跳过（" + e.getMessage() + "）");
        }
    }
}
