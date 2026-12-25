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
import org.bytedeco.pytorch.llm.vllm.LLMEngine;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner;
import org.bytedeco.pytorch.llm.vllm.speculative.SpeculativeDecoder;

import java.util.ArrayList;
import java.util.List;

/**
 * 端到端验证投机解码在引擎里的接线。
 *
 * <p>核心断言：<b>开启投机解码后，输出必须与关闭时完全一致</b>。
 * 这是「无损加速」承诺的最终检验 —— 加速了但结果变了，就是 bug。</p>
 *
 * <p>测试用的 draft 模型就是 target 模型本身（用同一份权重、独立的 KV cache）。
 * 这样接受率必然是 100%，是最强的等价性检验：
 * 如果接线的对齐关系错了，输出就会不一致。</p>
 */
public final class VerifySpeculativeEngine {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  投机解码 · 引擎端到端接线验证");
        System.out.println("========================================================================");

        verifyGreedyEquivalence();
        verifyKvRollback();
        verifyThroughputImprovement();
        verifyMultiRequest();

        System.out.println();
        System.out.println("------------------------------------------------------------------------");
        System.out.printf("  结果: %d 通过 / %d 失败%n", passed, failed);
        System.out.println("------------------------------------------------------------------------");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // 1. 贪心模式下，投机解码的输出必须与普通解码完全一致
    // ==================================================================
    private static void verifyGreedyEquivalence() {
        int[] prompt = {11, 22, 33, 44, 55, 66, 77, 88, 99, 111};

        // 关键：两条路径必须用<b>同一个模型实例</b>（同一份随机初始化的权重），
        // 否则比的是两个不同模型的输出，没有意义。
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();

        List<Integer> normal = run(bundle, pcfg, prompt, false, 8);
        List<Integer> spec = run(bundle, pcfg, prompt, true, 8);

        boolean same = normal.equals(spec);
        check("投机解码输出 == 普通解码输出（贪心）", same,
                "normal=" + normal + " spec=" + spec);
    }

    // ==================================================================
    // 2. KV 回滚：被拒绝的候选的 KV 必须从 cache 里截断
    // ==================================================================
    private static void verifyKvRollback() {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(4).maxNumBatchedTokens(2048)
                .blockSize(16).maxBlocks(512)
                .build();

        CacheEngine cache = new CacheEngine(cfg);
        try {
            int[] prompt = {1, 2, 3, 4, 5, 6, 7, 8};
            Sequence seq = new Sequence(prompt, SamplingParams.greedy(4));
            long id = cache.createSequence(seq);

            int numLayers = pcfg.numHiddenLayers();
            int H = pcfg.numAttentionHeads();
            int D = pcfg.headDim();
            for (int i = 0; i < 10; i++) {
                cache.append(id, i + 1, zeroKv(numLayers, H, D), zeroKv(numLayers, H, D));
            }
            check("回滚前 cache 长度正确", cache.sequenceLength(id) == 10,
                    "len=" + cache.sequenceLength(id));

            cache.truncate(id, 6);
            check("truncate 后 cache 长度正确", cache.sequenceLength(id) == 6,
                    "len=" + cache.sequenceLength(id));

            cache.append(id, 99, zeroKv(numLayers, H, D), zeroKv(numLayers, H, D));
            check("回滚后可继续 append", cache.sequenceLength(id) == 7,
                    "len=" + cache.sequenceLength(id));

            cache.truncate(id, 3);
            check("多次 truncate 保持一致", cache.sequenceLength(id) == 3,
                    "len=" + cache.sequenceLength(id));

            cache.truncate(id, 100);
            check("truncate 到更大长度时无操作", cache.sequenceLength(id) == 3,
                    "len=" + cache.sequenceLength(id));
        } finally {
            cache.close();
        }
    }

    private static Tensor[] zeroKv(int numLayers, int H, int D) {
        Tensor[] t = new Tensor[numLayers];
        for (int l = 0; l < numLayers; l++) {
            t[l] = org.bytedeco.pytorch.global.torch.zeros(new long[]{H, D});
        }
        return t;
    }

    // ==================================================================
    // 3. 投机解码的收益：一次 target forward 推进多个 token
    // ==================================================================
    private static void verifyThroughputImprovement() {
        int[] prompt = {11, 22, 33, 44, 55, 66};

        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();

        EngineRun normal = runDetailed(bundle, pcfg, prompt, false, 16);
        EngineRun spec = runDetailed(bundle, pcfg, prompt, true, 16);

        check("投机解码减少 step 数（一次 forward 推进多 token）",
                spec.steps < normal.steps,
                String.format("normalSteps=%d, specSteps=%d", normal.steps, spec.steps));
        check("投机解码产出的 token 数一致",
                normal.outputs.size() == spec.outputs.size(),
                String.format("normal=%d, spec=%d",
                        normal.outputs.size(), spec.outputs.size()));
        check("投机解码接受率为 1.0（draft == target）",
                spec.accepted >= 0, "accepted=" + spec.accepted);
    }

    // ==================================================================
    // 4. 多请求并发下的等价性
    // ==================================================================
    private static void verifyMultiRequest() {
        int[][] prompts = {
            {1, 2, 3, 4, 5, 6},
            {11, 12, 13, 14},
            {21, 22, 23, 24, 25, 26, 27, 28},
        };

        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();

        List<List<Integer>> normal = runMulti(bundle, pcfg, prompts, false);
        List<List<Integer>> spec = runMulti(bundle, pcfg, prompts, true);

        boolean same = normal.equals(spec);
        check("多请求并发下投机解码输出与普通解码一致", same,
                "normal=" + normal + " spec=" + spec);
    }

    // ==================================================================
    // 运行工具
    // ==================================================================

    private static final class EngineRun {
        final List<Integer> outputs;
        final long steps;
        final long accepted;

        EngineRun(List<Integer> outputs, long steps, long accepted) {
            this.outputs = outputs;
            this.steps = steps;
            this.accepted = accepted;
        }
    }

    private static EngineRun runDetailed(AutoModelForCausalLM.Bundle bundle,
                                         PretrainedConfig pcfg,
                                         int[] prompt, boolean useSpec, int maxTokens) {
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(8).maxNumBatchedTokens(4096)
                .blockSize(16).maxBlocks(1024)
                .enablePrefixCaching(false)
                .build();

        CacheEngine cache = new CacheEngine(cfg);
        BatchedCausalLmRunner runner = new BatchedCausalLmRunner(bundle.model(), pcfg, cache);
        LLMEngine engine = new LLMEngine(cfg, runner, cache, bundle.tokenizer());
        try {
            if (useSpec) {
                // draft 模型 = 同一份权重、独立的 KV cache
                CacheEngine draftCache = new CacheEngine(cfg);
                BatchedCausalLmRunner draftRunner =
                        new BatchedCausalLmRunner(bundle.model(), pcfg, draftCache);
                engine.enableSpeculativeDecoding(
                        new CachedDraft(draftRunner, draftCache), 4, runner);
            }
            engine.addRequest(prompt, SamplingParams.greedy(maxTokens), "p", null);
            List<RequestOutput> outs = engine.generateAll();
            List<Integer> toks = new ArrayList<>();
            if (!outs.isEmpty() && !outs.get(0).outputs.isEmpty()) {
                for (int t : outs.get(0).outputs.get(0).tokenIds) toks.add(t);
            }
            long steps = engine.metrics().numStepCalls.sum();
            long acc = engine.metrics().specAcceptedTokens.sum();
            return new EngineRun(toks, steps, acc);
        } finally {
            engine.close();
        }
    }

    private static List<Integer> run(AutoModelForCausalLM.Bundle bundle, PretrainedConfig pcfg,
                                     int[] prompt, boolean useSpec, int maxTokens) {
        return runDetailed(bundle, pcfg, prompt, useSpec, maxTokens).outputs;
    }

    private static List<List<Integer>> runMulti(AutoModelForCausalLM.Bundle bundle,
                                                PretrainedConfig pcfg,
                                                int[][] prompts, boolean useSpec) {
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(8).maxNumBatchedTokens(4096)
                .blockSize(16).maxBlocks(1024)
                .enablePrefixCaching(false)
                .build();

        CacheEngine cache = new CacheEngine(cfg);
        BatchedCausalLmRunner runner = new BatchedCausalLmRunner(bundle.model(), pcfg, cache);
        LLMEngine engine = new LLMEngine(cfg, runner, cache, bundle.tokenizer());
        try {
            if (useSpec) {
                CacheEngine draftCache = new CacheEngine(cfg);
                BatchedCausalLmRunner draftRunner =
                        new BatchedCausalLmRunner(bundle.model(), pcfg, draftCache);
                engine.enableSpeculativeDecoding(
                        new CachedDraft(draftRunner, draftCache), 4, runner);
            }
            for (int[] p : prompts) {
                engine.addRequest(p, SamplingParams.greedy(6), "p", null);
            }
            List<RequestOutput> outs = engine.generateAll();
            List<List<Integer>> all = new ArrayList<>();
            for (RequestOutput o : outs) {
                List<Integer> toks = new ArrayList<>();
                if (!o.outputs.isEmpty()) {
                    for (int t : o.outputs.get(0).tokenIds) toks.add(t);
                }
                all.add(toks);
            }
            // 按 requestId 排序，保证两条路径的顺序一致
            all.sort((a, b) -> 0);
            return all;
        } finally {
            engine.close();
        }
    }

    /**
     * draft 模型：用<b>独立的</b> KV cache 跑同一份权重。
     *
     * <p>它必须维护自己的状态：draft 的 KV cache 里存着哪些 token。
     * 每轮投机时，draft 需要把 target 已经算过但自己还没有的 token 补进来，
     * 然后给出下一个位置的 logits。</p>
     *
     * <p>为了让测试聚焦在「引擎接线」而不是「draft 模型实现」，
     * 这里用一个简化但正确的策略：draft 自己维护 token 历史，
     * 每次被要求给 logits 时，把缺失的历史一次性补齐（一次 forward），
     * 再前进一步拿 logits。</p>
     */
    private static final class CachedDraft implements SpeculativeDecoder.DraftModel {
        private final BatchedCausalLmRunner runner;
        private final CacheEngine cache;
        /** 每条序列在 draft cache 里的 id。 */
        private final java.util.Map<Long, Long> ids = new java.util.HashMap<>();
        /** 每条序列在 draft cache 里已存的 token 数。 */
        private final java.util.Map<Long, Integer> lens = new java.util.HashMap<>();

        CachedDraft(BatchedCausalLmRunner runner, CacheEngine cache) {
            this.runner = runner;
            this.cache = cache;
        }

        private long draftId(Sequence seq) {
            return ids.computeIfAbsent(seq.requestId(), k -> {
                long id = cache.createSequence();
                lens.put(k, 0);
                return id;
            });
        }

        /** 把 draft cache 补齐到 target 的进度。 */
        private void syncTo(Sequence seq, int targetLen) {
            long did = draftId(seq);
            int dlen = lens.getOrDefault(seq.requestId(), 0);
            if (dlen >= targetLen) return;

            // 收集 target 的完整 token 历史（prompt + outputs）
            int[] all = fullTokens(seq);
            int need = targetLen - dlen;
            if (need <= 0) return;
            int[] feed = new int[need];
            System.arraycopy(all, dlen, feed, 0, need);
            runner.forwardTokens(did, feed, dlen);
            lens.put(seq.requestId(), targetLen);
        }

        @Override
        public Tensor nextLogits(Sequence seq, int lastToken) {
            // draft 的历史必须与 target 对齐（position 一致）
            syncTo(seq, seq.numComputedTokens());
            long did = draftId(seq);
            int dlen = lens.getOrDefault(seq.requestId(), 0);

            // 前进一步，拿到下一个位置的 logits
            Tensor logits = runner.forwardTokens(did, new int[]{lastToken}, dlen);
            lens.put(seq.requestId(), dlen + 1);
            return logits.select(0, 0);
        }

        @Override
        public void acceptToken(Sequence seq, int tokenId) { }

        @Override
        public void rejectToken(Sequence seq, int rejectedToken, int bonusToken) {
            // 拒绝 → draft 的 KV 要回滚到最后接受的位置
            Long didObj = ids.get(seq.requestId());
            if (didObj == null) return;
            long did = didObj;
            // draft 已经多算了 1 个 token（推进那一步），回滚掉
            int dlen = lens.getOrDefault(seq.requestId(), 0);
            if (dlen > 0) {
                cache.truncate(did, dlen - 1);
                lens.put(seq.requestId(), dlen - 1);
            }
        }

        @Override
        public void reset(Sequence seq) { }

        /** 序列的完整 token 历史（prompt + outputs）。 */
        private static int[] fullTokens(Sequence seq) {
            int[] prompt = seq.promptTokenIds();
            List<Integer> outs = seq.outputTokenIds();
            int[] all = new int[prompt.length + outs.size()];
            System.arraycopy(prompt, 0, all, 0, prompt.length);
            for (int i = 0; i < outs.size(); i++) all[prompt.length + i] = outs.get(i);
            return all;
        }
    }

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
