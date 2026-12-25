package org.bytedeco.pytorch.samples;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.LLMEngine;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.llm.vllm.runner.BatchedCausalLmRunner;
import org.bytedeco.pytorch.llm.vllm.speculative.SpeculativeDecoder;

public final class DbgSpec {
    public static void main(String[] args) {
        AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.tiny("llama");
        PretrainedConfig pcfg = bundle.config();
        EngineConfig cfg = EngineConfig.fromPretrainedConfig(pcfg)
                .maxNumSeqs(8).maxNumBatchedTokens(4096)
                .blockSize(16).maxBlocks(1024)
                .enablePrefixCaching(false).build();

        CacheEngine cache = new CacheEngine(cfg);
        BatchedCausalLmRunner runner = new BatchedCausalLmRunner(bundle.model(), pcfg, cache);
        LLMEngine engine = new LLMEngine(cfg, runner, cache, bundle.tokenizer());
        CacheEngine dcache = new CacheEngine(cfg);
        BatchedCausalLmRunner drunner = new BatchedCausalLmRunner(bundle.model(), pcfg, dcache);
        engine.enableSpeculativeDecoding(new D(drunner, dcache), 4, runner);

        engine.addRequest(new int[]{11,22,33,44,55,66}, SamplingParams.greedy(4), "p", null);
        for (int i = 0; i < 30; i++) {
            System.out.println("step " + i + " pending=" + engine.hasPending()
                + " out=" + engine.metrics().numTokens.sum()
                + " steps=" + engine.metrics().numStepCalls.sum()
                + " specRounds=" + engine.metrics().specRounds.sum()
                + " specAcc=" + engine.metrics().specAcceptedTokens.sum()
                + " specErr=" + engine.metrics().specErrors.sum());
            if (!engine.hasPending()) break;
            engine.step();
        }
        engine.close();
        System.out.println("DONE");
    }

    static final class D implements SpeculativeDecoder.DraftModel {
        final BatchedCausalLmRunner runner;
        final CacheEngine cache;
        final java.util.Map<Long, Long> ids = new java.util.HashMap<>();
        final java.util.Map<Long, Integer> lens = new java.util.HashMap<>();

        D(BatchedCausalLmRunner runner, CacheEngine cache) {
            this.runner = runner; this.cache = cache;
        }
        long draftId(Sequence seq) {
            return ids.computeIfAbsent(seq.requestId(), k -> {
                long id = cache.createSequence(); lens.put(k, 0); return id;
            });
        }
        void syncTo(Sequence seq, int targetLen) {
            long did = draftId(seq);
            int dlen = lens.getOrDefault(seq.requestId(), 0);
            System.out.println("   syncTo targetLen=" + targetLen + " dlen=" + dlen
                + " seqOut=" + seq.numOutputTokens() + " computed=" + seq.numComputedTokens());
            if (dlen >= targetLen) return;
            int[] all = fullTokens(seq);
            int need = targetLen - dlen;
            System.out.println("   sync all.len=" + all.length + " need=" + need);
            if (need > all.length) { System.out.println("   !!! NEED > ALL"); return; }
            int[] feed = new int[need];
            System.arraycopy(all, dlen, feed, 0, need);
            runner.forwardTokens(did, feed, dlen);
            lens.put(seq.requestId(), targetLen);
        }
        static int[] fullTokens(Sequence seq) {
            int[] prompt = seq.promptTokenIds();
            java.util.List<Integer> outs = seq.outputTokenIds();
            int[] all = new int[prompt.length + outs.size()];
            System.arraycopy(prompt, 0, all, 0, prompt.length);
            for (int i = 0; i < outs.size(); i++) all[prompt.length + i] = outs.get(i);
            return all;
        }
        public Tensor nextLogits(Sequence seq, int lastToken) {
            syncTo(seq, seq.numComputedTokens());
            long did = draftId(seq);
            int dlen = lens.getOrDefault(seq.requestId(), 0);
            System.out.println("   nextLogits lastToken=" + lastToken + " dlen=" + dlen);
            Tensor lg = runner.forwardTokens(did, new int[]{lastToken}, dlen);
            lens.put(seq.requestId(), dlen + 1);
            return lg.select(0, 0);
        }
        public void acceptToken(Sequence seq, int tokenId) { }
        public void rejectToken(Sequence seq, int r, int b) {
            Long d = ids.get(seq.requestId());
            if (d == null) return;
            int dlen = lens.getOrDefault(seq.requestId(), 0);
            if (dlen > 0) { cache.truncate(d, dlen - 1); lens.put(seq.requestId(), dlen - 1); }
        }
        public void reset(Sequence seq) { }
    }
}
