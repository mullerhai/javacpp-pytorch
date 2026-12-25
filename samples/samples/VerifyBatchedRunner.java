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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner;
import org.bytedeco.pytorch.llm.vllm.runner.CausalLmRunner;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * 验证「真批处理执行器」与「逐序列执行器」数值完全一致。
 *
 * <p>这是批处理改造的<b>正确性前提</b>：批处理必须与逐序列路径逐元素一致，
 * 否则就是「跑得更快但结果错了」——比慢更糟。</p>
 */
public final class VerifyBatchedRunner {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  批处理执行器 vs 逐序列执行器 数值一致性验证");
        System.out.println("========================================================================");

        verifyEqualLengthPrefill();
        verifyVariableLengthPrefill();
        verifyDecodeConsistency();
        verifyBatchSizeScaling();

        System.out.println();
        System.out.println("------------------------------------------------------------------------");
        System.out.printf("  结果: %d 通过 / %d 失败%n", passed, failed);
        System.out.println("------------------------------------------------------------------------");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. 等长 prefill
    // ==================================================================
    private static void verifyEqualLengthPrefill() {
        int[] promptLens = {8, 8, 8};
        double diff = compare(promptLens, false);
        check("等长 prefill（3 条序列）", diff < 1e-5,
                String.format("maxAbsDiff=%.3e", diff));
    }

    // ==================================================================
    // 2. 变长 prefill（chunked prefill 的前提）
    // ==================================================================
    private static void verifyVariableLengthPrefill() {
        int[] promptLens = {4, 11, 7};
        double diff = compare(promptLens, false);
        check("变长 prefill（4/11/7 token）", diff < 1e-5,
                String.format("maxAbsDiff=%.3e", diff));
    }

    // ==================================================================
    // 3. decode 一致性（带 past）
    // ==================================================================
    private static void verifyDecodeConsistency() {
        int[] promptLens = {6, 9, 5};
        double diff = compare(promptLens, true);
        check("decode 阶段（带 past，变长历史）", diff < 1e-5,
                String.format("maxAbsDiff=%.3e", diff));
    }

    // ==================================================================
    // 4. batch 规模扩展（批处理调用次数恒为 1）
    // ==================================================================
    private static void verifyBatchSizeScaling() {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig cfg = bundle.config();
        EngineConfig ec = EngineConfig.fromPretrainedConfig(cfg)
                .maxNumSeqs(16).maxNumBatchedTokens(4096)
                .blockSize(16).maxBlocks(512).build();

        CacheEngine cache = new CacheEngine(ec);
        try {
            BatchedCausalLmRunner runner =
                    new BatchedCausalLmRunner(bundle.model(), cfg, cache);

            List<Sequence> seqs = new ArrayList<>();
            List<Long> ids = new ArrayList<>();
            for (int i = 0; i < 8; i++) {
                Sequence s = new Sequence(new int[]{1, 2, 3, 4, 5}, SamplingParams.greedy(4));
                seqs.add(s);
                ids.add(cache.createSequence(s));
            }
            long[] cacheIds = new long[ids.size()];
            for (int i = 0; i < ids.size(); i++) cacheIds[i] = ids.get(i);

            runner.forwardBatch(seqs, List.of(), cacheIds);
            check("8 条序列只做 1 次 forward", runner.batchedForwardCalls() == 1,
                    "forwardCalls=" + runner.batchedForwardCalls()
                            + " seqCount=" + runner.batchedSeqCount()
                            + " avgBatch=" + String.format("%.1f", runner.avgBatchSize()));
        } finally {
            cache.close();
        }
    }

    // ==================================================================
    // 对比工具
    // ==================================================================

    /**
     * 跑两条路径并比较 logits。
     *
     * @param promptLens 各序列的 prompt 长度
     * @param doDecode   是否推进到 decode 阶段（构造 past）
     */
    private static double compare(int[] promptLens, boolean doDecode) {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig cfg = bundle.config();
        EngineConfig ec = EngineConfig.fromPretrainedConfig(cfg)
                .maxNumSeqs(16).maxNumBatchedTokens(8192)
                .blockSize(16).maxBlocks(1024).build();

        CacheEngine cacheA = new CacheEngine(ec);
        CacheEngine cacheB = new CacheEngine(ec);
        try {
            CausalLmRunner seqRunner = new CausalLmRunner(bundle.model(), cfg, cacheA);
            BatchedCausalLmRunner batchRunner =
                    new BatchedCausalLmRunner(bundle.model(), cfg, cacheB);

            Random rnd = new Random(2024);
            int B = promptLens.length;

            // 构造序列（内容相同，两条路径必须一致）
            List<Sequence> seqsA = new ArrayList<>();
            List<Sequence> seqsB = new ArrayList<>();
            long[] idsA = new long[B];
            long[] idsB = new long[B];
            for (int i = 0; i < B; i++) {
                int[] prompt = new int[promptLens[i]];
                for (int t = 0; t < prompt.length; t++) prompt[t] = rnd.nextInt(50) + 1;
                Sequence a = new Sequence(prompt, SamplingParams.greedy(4));
                Sequence b = new Sequence(prompt, SamplingParams.greedy(4));
                seqsA.add(a);
                seqsB.add(b);
                idsA[i] = cacheA.createSequence(a);
                idsB[i] = cacheB.createSequence(b);
            }

            // ---- 阶段 1: prefill ----
            List<Tensor> outA = seqRunner.forwardBatch(seqsA, List.of(), idsA);
            List<Tensor> outB = batchRunner.forwardBatch(seqsB, List.of(), idsB);

            double diff = 0;
            for (int i = 0; i < B; i++) {
                diff = Math.max(diff, maxAbsDiff(outA.get(i), outB.get(i)));
            }

            if (!doDecode) return diff;

            // ---- 阶段 2: 推进到 decode ----
            // 关键：两条路径必须喂<b>完全相同</b>的 token。
            // 否则两条路径的 logits 相差 ~1e-7 时，argmax 可能选中不同 token，
            // 后续输入就分叉了 —— 测出来的是「输入不同」而非「实现不同」。
            // 这里统一用路径 A 的采样结果喂给两条路径。
            for (int i = 0; i < B; i++) {
                int tok = argmax(outA.get(i));
                seqsA.get(i).appendToken(tok);
                seqsB.get(i).appendToken(tok);
            }
            // 让 prompt 全部 prefill 完（decode 需要 numComputedTokens == promptLen）
            for (int i = 0; i < B; i++) {
                seqsA.get(i).setNumComputedTokens(promptLens[i]);
                seqsB.get(i).setNumComputedTokens(promptLens[i]);
            }

            List<Tensor> decA = seqRunner.forwardBatch(List.of(), seqsA, idsA);
            List<Tensor> decB = batchRunner.forwardBatch(List.of(), seqsB, idsB);
            for (int i = 0; i < B; i++) {
                diff = Math.max(diff, maxAbsDiff(decA.get(i), decB.get(i)));
            }
            return diff;
        } finally {
            cacheA.close();
            cacheB.close();
        }
    }

    private static int argmax(Tensor t) {
        return (int) org.bytedeco.pytorch.global.torch.argmax(t).item_long();
    }

    private static double maxAbsDiff(Tensor a, Tensor b) {
        if (a == null || b == null) return Double.NaN;
        return a.sub(b).abs().max().item_float();
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.printf("  ✓ %-46s %s%n", name, detail);
        } else {
            failed++;
            System.out.printf("  ✗ %-46s %s%n", name, detail);
        }
    }
}
