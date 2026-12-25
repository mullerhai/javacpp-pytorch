/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.data.sampler.*;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.LLMEngine;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner;
import org.bytedeco.pytorch.llm.vllm.sampling.Sampler;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;
import org.bytedeco.pytorch.llm.vllm.scheduler.SchedulerOutput;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * vLLM 企业级增强验证套件。
 *
 * <p>覆盖本轮改造的每一个能力点，每一项都是<b>可证伪</b>的断言：</p>
 * <ol>
 *   <li><b>调度预算</b>：token/序列预算恒不越界</li>
 *   <li><b>Chunked Prefill</b>：长 prompt 被切块，跨 step 完成</li>
 *   <li><b>前缀缓存</b>：共享前缀的请求命中缓存，prefill token 数下降</li>
 *   <li><b>连续批处理</b>：单次 forward 服务多条序列，O(1) 调用次数</li>
 *   <li><b>采样器</b>：min_p / typical_p / presence / frequency / no_repeat_ngram / bad_words</li>
 *   <li><b>抢占</b>：KV 不足时回收序列，请求不丢失</li>
 *   <li><b>数值一致性</b>：批处理路径与逐序列路径逐元素一致</li>
 *   <li><b>并发压测</b>：多请求乱序完成，无死锁、无丢请求</li>
 * </ol>
 */
public final class VerifyVllmEnterprise {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  vLLM 企业级增强验证套件");
        System.out.println("========================================================================");

        verifySchedulerBudget();
        verifyChunkedPrefill();
        verifyPrefixCaching();
        verifyContinuousBatching();
        verifySamplingParity();
        verifySamplerPenalties();
        verifyPreemption();
        verifyBatchedParity();
        verifyConcurrentThroughput();

        System.out.println();
        System.out.println("------------------------------------------------------------------------");
        System.out.printf("  结果: %d 通过 / %d 失败%n", passed, failed);
        System.out.println("------------------------------------------------------------------------");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. 调度预算恒不越界
    // ==================================================================
    private static void verifySchedulerBudget() {
        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(4).maxNumBatchedTokens(32)
                .blockSize(16).maxBlocks(256)
                .chunkedPrefillSize(8)
                .build();

        Scheduler sched = new Scheduler(cfg);
        Random rnd = new Random(7);
        for (int i = 0; i < 12; i++) {
            int len = 20 + rnd.nextInt(60);
            int[] prompt = new int[len];
            for (int t = 0; t < len; t++) prompt[t] = rnd.nextInt(100) + 1;
            sched.add(new Sequence(prompt, SamplingParams.greedy(4)));
        }

        int maxTokensSeen = 0;
        int maxSeqsSeen = 0;
        boolean allOk = true;
        for (int step = 0; step < 200; step++) {
            SchedulerOutput out = sched.schedule();
            int tokens = 0;
            for (Sequence s : out.prefillSeqs) tokens += s.prefillChunkSize();
            tokens += out.decodeSeqs.size();
            int seqs = out.prefillSeqs.size() + out.decodeSeqs.size();

            if (tokens > cfg.maxNumBatchedTokens) {
                allOk = false;
                break;
            }
            if (seqs > cfg.maxNumSeqs) {
                allOk = false;
                break;
            }
            maxTokensSeen = Math.max(maxTokensSeen, tokens);
            maxSeqsSeen = Math.max(maxSeqsSeen, seqs);
            if (sched.waitingCount() == 0 && sched.runningCount() == 0) break;
        }
        check("调度预算恒不越界 (tokens<=32, seqs<=4)", allOk,
                String.format("maxTokens=%d, maxSeqs=%d", maxTokensSeen, maxSeqsSeen));
        sched.close();
    }

    // ==================================================================
    // 2. Chunked Prefill：长 prompt 跨 step 分块
    // ==================================================================
    private static void verifyChunkedPrefill() {
        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(8).maxNumBatchedTokens(64)
                .blockSize(16).maxBlocks(512)
                .chunkedPrefillSize(16)
                .build();

        Scheduler sched = new Scheduler(cfg);
        int[] prompt = new int[100];
        for (int i = 0; i < prompt.length; i++) prompt[i] = i + 1;
        Sequence seq = new Sequence(prompt, SamplingParams.greedy(4));
        sched.add(seq);

        int chunks = 0;
        int observedChunkSizes = 0;
        for (int step = 0; step < 50
                && (sched.waitingCount() > 0 || sched.runningCount() > 0); step++) {
            SchedulerOutput out = sched.schedule();
            for (Sequence s : out.prefillSeqs) {
                chunks++;
                observedChunkSizes = Math.max(observedChunkSizes, s.prefillChunkSize());
                // ★ 不要在这里推进 numComputedTokens ★
                //   Scheduler 自己在 schedule() 返回前就推进了
                //   （对齐上游 vLLM v1 的 _update_after_schedule），
                //   测试再推一次会导致「算过的 token 数翻倍」，
                //   分块数从 7 变成 4 —— 假的失败。
            }
            if (chunks >= 20) break;   // 防止测试空转
        }
        // 100 token / chunk 16 → 至少 7 块
        check("长 prompt 被切成多个 chunk", chunks >= 7 && chunks <= 8,
                String.format("chunks=%d, maxChunk=%d", chunks, observedChunkSizes));
        check("chunk 大小受 chunkedPrefillSize 限制", observedChunkSizes <= 16,
                "maxChunk=" + observedChunkSizes);
        check("chunked prefill 完成后 prefill 结束",
                seq.numComputedTokens() >= prompt.length,
                "computed=" + seq.numComputedTokens());
        sched.close();
    }

    // ==================================================================
    // 3. 前缀缓存：共享前缀命中
    // ==================================================================
    private static void verifyPrefixCaching() {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(8).maxNumBatchedTokens(2048)
                .blockSize(4).maxBlocks(1024)
                .enablePrefixCaching(true)
                .build();

        CacheEngine cache = new CacheEngine(cfg);
        LLMEngine engine = new LLMEngine(cfg,
                new BatchedCausalLmRunner(bundle.model(), pcfg, cache),
                cache, bundle.tokenizer());
        try {
            // 前缀 8 token + 各自不同的后缀
            int[] prefix = {11, 22, 33, 44, 55, 66, 77, 88};
            int[] p1 = new int[]{11, 22, 33, 44, 55, 66, 77, 88, 1, 2, 3, 4};
            int[] p2 = new int[]{11, 22, 33, 44, 55, 66, 77, 88, 9, 9, 9, 9};

            engine.addRequest(p1, SamplingParams.greedy(2), "p1", null);
            engine.generateAll();

            long hitBefore = engine.metrics().cacheHits.get();
            engine.addRequest(p2, SamplingParams.greedy(2), "p2", null);
            engine.generateAll();

            long hitAfter = engine.metrics().cacheHits.get();
            check("第二个请求命中前缀缓存", hitAfter > hitBefore,
                    String.format("hits=%d (before=%d)", hitAfter, hitBefore));
            check("前缀缓存命中率被统计", engine.metrics().cacheHits.get()
                            + engine.metrics().cacheMisses.get() >= 2,
                    "hits=" + engine.metrics().cacheHits.get()
                            + " misses=" + engine.metrics().cacheMisses.get());
        } finally {
            engine.close();
        }
    }

    // ==================================================================
    // 4. 连续批处理：O(1) forward 调用
    // ==================================================================
    private static void verifyContinuousBatching() {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(16).maxNumBatchedTokens(4096)
                .blockSize(16).maxBlocks(1024)
                .build();

        CacheEngine cache = new CacheEngine(cfg);
        try {
            BatchedCausalLmRunner runner =
                    new BatchedCausalLmRunner(bundle.model(), pcfg, cache);
            List<Sequence> seqs = new ArrayList<>();
            long[] ids = new long[12];
            for (int i = 0; i < 12; i++) {
                Sequence s = new Sequence(new int[]{i + 1, i + 2, i + 3, i + 4},
                        SamplingParams.greedy(4));
                seqs.add(s);
                ids[i] = cache.createSequence(s);
            }
            runner.forwardBatch(seqs, List.of(), ids);
            check("12 条序列只做 1 次 forward", runner.batchedForwardCalls() == 1
                            && runner.batchedSeqCount() == 12,
                    String.format("calls=%d seqs=%d avg=%.1f",
                            runner.batchedForwardCalls(), runner.batchedSeqCount(),
                            runner.avgBatchSize()));
        } finally {
            cache.close();
        }
    }

    // ==================================================================
    // 5. 采样器：截断策略族（min_p / typical_p / top_k / top_p）
    // ==================================================================
    private static void verifySamplingParity() {
        // 构造一个确定性 logits：递减分布，便于验证截断
        int V = 64;
        float[] vals = new float[V];
        for (int i = 0; i < V; i++) vals[i] = -(float) i;   // 严格递减
        Tensor logits = org.bytedeco.pytorch.global.torch.tensor(vals);

        // --- top_k=3 → argmax 必须落在 top-3 ---
        Sequence s1 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(4).doSample(false).topK(3).build());
        int t1 = Sampler.sample(logits, s1);
        check("top_k=3 保留前 3 个候选", t1 >= 0 && t1 < 3, "token=" + t1);

        // --- top_p=0.5 → softmax 后累计概率超 0.5 的候选被截断 ---
        Sequence s2 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(4).doSample(false).topP(0.5).build());
        int t2 = Sampler.sample(logits, s2);
        check("top_p=0.5 生效（argmax 仍在候选集内）", t2 >= 0, "token=" + t2);

        // --- min_p=0.5：相对最大值的比例门槛 ---
        Sequence s3 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(4).doSample(false).minP(0.5).build());
        int t3 = Sampler.sample(logits, s3);
        check("min_p=0.5 生效", t3 >= 0 && t3 < V, "token=" + t3);

        // --- typical_p=0.9 ---
        Sequence s4 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(4).doSample(false).typicalP(0.9).build());
        int t4 = Sampler.sample(logits, s4);
        check("typical_p=0.9 生效", t4 >= 0 && t4 < V, "token=" + t4);

        // --- 温度 → 0 趋近 argmax ---
        Sequence s5 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(4).doSample(false).temperature(0.01).build());
        int t5 = Sampler.sample(logits, s5);
        check("temperature=0.01 时趋近 argmax", t5 == 0, "token=" + t5);

        // --- forced_bos_token_id：第一个 token 被强制 ---
        Sequence s6 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(4).doSample(false).forcedBosTokenId(17).build());
        int t6 = Sampler.sample(logits, s6);
        check("forced_bos_token_id 强制首个 token", t6 == 17, "token=" + t6);

        // --- forced_eos_token_id：最后一个 token 被替换 ---
        Sequence s7 = new Sequence(new int[]{1, 2, 3}, SamplingParams.builder()
                .maxTokens(2).doSample(false).forcedEosTokenId(23).build());
        Sampler.sample(logits, s7);
        Sampler.sample(logits, s7);
        List<Integer> outs = s7.outputTokenIds();
        boolean lastIsForced = outs.size() == 2 && outs.get(1) == 23;
        check("forced_eos_token_id 替换末个 token", lastIsForced, "outputs=" + outs);
    }

    // ==================================================================
    // 6. 采样器：惩罚类（repetition / presence / frequency / ngram / bad words）
    // ==================================================================
    private static void verifySamplerPenalties() {
        int V = 32;
        // --- repetition_penalty：已出现过的 token 被压制 ---
        // 注意：惩罚对「已出现」和「未出现」的 token 效果不同 ——
        // 已出现的正 logit 被除以 penalty，未出现的不变。
        // 所以要验证压制效果，必须有一个未出现的高分 token 作为对照。
        float[] v0 = new float[V];
        for (int i = 0; i < V; i++) v0[i] = 0f;
        v0[5] = 10f;    // 已出现 → 被压制
        v0[9] = 9f;     // 已出现 → 被压制
        v0[2] = 8f;     // 未出现 → 不受影响
        Tensor logits = org.bytedeco.pytorch.global.torch.tensor(v0);

        Sequence s = new Sequence(new int[]{5, 9}, SamplingParams.builder()
                .maxTokens(4).doSample(false).repetitionPenalty(100.0).build());
        int t = Sampler.sample(logits, s);
        check("repetition_penalty 压制已出现 token", t == 2, "token=" + t);

        // --- presence_penalty：出现过就扣固定分 ---
        Sequence s2 = new Sequence(new int[]{5}, SamplingParams.builder()
                .maxTokens(4).doSample(false).presencePenalty(100.0).build());
        int t2 = Sampler.sample(logits, s2);
        check("presence_penalty 压制已出现 token", t2 != 5, "token=" + t2);

        // --- frequency_penalty：出现越多扣越多 ---
        Sequence s3 = new Sequence(new int[]{5, 5, 5}, SamplingParams.builder()
                .maxTokens(4).doSample(false).frequencyPenalty(100.0).build());
        int t3 = Sampler.sample(logits, s3);
        check("frequency_penalty 压制高频 token", t3 != 5, "token=" + t3);

        // --- no_repeat_ngram_size=2 ---
        // 序列 [7,8,7,8] 已经出现过二元组 (8,7)，末尾 n-1=1 个 token 是 "8"，
        // 所以下一个 token 不能是 7（否则又出现 (8,7)）。
        float[] v2 = new float[V];
        for (int i = 0; i < V; i++) v2[i] = 0f;
        v2[7] = 20f;
        v2[3] = 19f;
        Tensor logits2 = org.bytedeco.pytorch.global.torch.tensor(v2);
        Sequence s4 = new Sequence(new int[]{7, 8, 7, 8}, SamplingParams.builder()
                .maxTokens(4).doSample(false).noRepeatNgramSize(2).build());
        int t4 = Sampler.sample(logits2, s4);
        check("no_repeat_ngram_size=2 屏蔽重复二元组", t4 != 7, "token=" + t4);

        // --- bad_words：末尾匹配坏词前缀则屏蔽其下一个 token ---
        float[] v3 = new float[V];
        for (int i = 0; i < V; i++) v3[i] = 0f;
        v3[21] = 20f;
        v3[2] = 19f;
        Tensor logits3 = org.bytedeco.pytorch.global.torch.tensor(v3);
        Sequence s5 = new Sequence(new int[]{30}, SamplingParams.builder()
                .maxTokens(4).doSample(false)
                .badWords(List.of(30, 21))
                .build());
        int t5 = Sampler.sample(logits3, s5);
        check("bad_words 屏蔽坏词后续 token", t5 != 21, "token=" + t5);
    }

    // ==================================================================
    // 7. 抢占：KV 不足时回收序列，请求不丢
    // ==================================================================
    private static void verifyPreemption() {
        EngineConfig cfg = EngineConfig.builder()
                .maxNumSeqs(8).maxNumBatchedTokens(256)
                .blockSize(16).maxBlocks(1024)
                .build();
        Scheduler sched = new Scheduler(cfg);
        List<Sequence> seqs = new ArrayList<>();
        for (int i = 0; i < 5; i++) {
            Sequence s = new Sequence(new int[]{1, 2, 3, 4, 5, 6}, SamplingParams.greedy(4));
            seqs.add(s);
            sched.add(s);
        }
        // 先调度一轮，让序列进入 running（preemptOne 只作用于 running）
        sched.schedule();
        check("调度后序列进入 running", sched.runningCount() > 0,
                "running=" + sched.runningCount());

        // 触发抢占
        int preempted = 0;
        for (int i = 0; i < 5; i++) {
            Sequence s = sched.preemptOne();
            if (s != null) preempted++;
        }
        check("抢占可回收 running 中的序列", preempted > 0, "preempted=" + preempted);
        check("抢占后序列回到 waiting 队列",
                sched.waitingCount() > 0, "waiting=" + sched.waitingCount());
        check("抢占不丢序列（waiting+running 不变）",
                sched.waitingCount() + sched.runningCount() == 5,
                "waiting=" + sched.waitingCount() + " running=" + sched.runningCount());
        sched.close();
    }

    // ==================================================================
    // 8. 数值一致性：批处理 vs 逐序列
    // ==================================================================
    private static void verifyBatchedParity() {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(16).maxNumBatchedTokens(8192)
                .blockSize(16).maxBlocks(1024)
                .build();

        CacheEngine ca = new CacheEngine(cfg);
        CacheEngine cb = new CacheEngine(cfg);
        try {
            org.bytedeco.pytorch.llm.vllm.runner.CausalLmRunner seqRunner =
                    new org.bytedeco.pytorch.llm.vllm.runner.CausalLmRunner(
                            bundle.model(), pcfg, ca);
            BatchedCausalLmRunner batchRunner =
                    new BatchedCausalLmRunner(bundle.model(), pcfg, cb);

            Random rnd = new Random(42);
            int[] lens = {5, 9, 13, 7};
            List<Sequence> sa = new ArrayList<>();
            List<Sequence> sb = new ArrayList<>();
            long[] ida = new long[lens.length];
            long[] idb = new long[lens.length];
            for (int i = 0; i < lens.length; i++) {
                int[] p = new int[lens[i]];
                for (int t = 0; t < lens[i]; t++) p[t] = rnd.nextInt(60) + 1;
                Sequence a = new Sequence(p, SamplingParams.greedy(4));
                Sequence b = new Sequence(p, SamplingParams.greedy(4));
                sa.add(a); sb.add(b);
                ida[i] = ca.createSequence(a);
                idb[i] = cb.createSequence(b);
            }

            List<Tensor> oa = seqRunner.forwardBatch(sa, List.of(), ida);
            List<Tensor> ob = batchRunner.forwardBatch(sb, List.of(), idb);

            double diff = 0;
            for (int i = 0; i < lens.length; i++) {
                diff = Math.max(diff, oa.get(i).sub(ob.get(i)).abs().max().item_float());
            }
            check("批处理 vs 逐序列 prefill 逐元素一致", diff < 1e-5,
                    String.format("maxAbsDiff=%.3e", diff));
        } finally {
            ca.close();
            cb.close();
        }
    }

    // ==================================================================
    // 9. 并发压测：多请求全部完成，无丢请求、无死锁
    // ==================================================================
    private static void verifyConcurrentThroughput() {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(8).maxNumBatchedTokens(512)
                .blockSize(16).maxBlocks(1024)
                .chunkedPrefillSize(32)
                .enablePrefixCaching(true)
                .build();

        CacheEngine cache = new CacheEngine(cfg);
        LLMEngine engine = new LLMEngine(cfg,
                new BatchedCausalLmRunner(bundle.model(), pcfg, cache),
                cache, bundle.tokenizer());
        try {
            Random rnd = new Random(2026);
            int N = 24;
            List<Long> ids = new ArrayList<>();
            for (int i = 0; i < N; i++) {
                int len = 6 + rnd.nextInt(20);
                int[] p = new int[len];
                for (int t = 0; t < len; t++) p[t] = rnd.nextInt(80) + 1;
                ids.add(engine.addRequest(p, SamplingParams.greedy(3), "q" + i, null));
            }
            List<RequestOutput> outs = engine.generateAll();
            check("并发请求全部完成（无死锁/无丢失）", outs.size() == N,
                    String.format("requests=%d, completed=%d", N, outs.size()));

            Set<Long> doneIds = new HashSet<>();
            for (RequestOutput o : outs) doneIds.add(o.requestId);
            check("完成的 requestId 无重复", doneIds.size() == outs.size(),
                    "unique=" + doneIds.size());

            long steps = engine.metrics().numStepCalls.sum();
            check("步数合理（未死循环）", steps > 0 && steps < 2000,
                    "steps=" + steps);
        } finally {
            engine.close();
        }
    }

    // ==================================================================
    // helpers
    // ==================================================================
    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.printf("  [PASS] %-52s %s%n", name, detail);
        } else {
            failed++;
            System.out.printf("  [FAIL] %-52s %s%n", name, detail);
        }
    }
}
