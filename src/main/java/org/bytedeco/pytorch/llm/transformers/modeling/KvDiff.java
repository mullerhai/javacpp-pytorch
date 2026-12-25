package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.omni.Qwen25VLContinuousBatcher;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;
import org.bytedeco.pytorch.llm.vllm.Sequence;
import org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler;

import java.nio.file.Path;
import java.util.List;

/** Diffs the KV cache produced by the reference path vs the batch path. */
public final class KvDiff {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        Qwen2_5_VLProcessor proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        String chat = "user\n中国的首都是哪里？\nassistant\n";
        int[] ids = tok.encodeToIds(chat, false);

        // ---- reference: cacheLen becomes 9 after one decode ----
        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 2048, 128);
        var s = engine.createSession(ids, List.of());
        int first = engine.decodeNext(s);
        System.out.println("ref first token = " + first + "  cacheLen=" + s.cachedTokens());
        Tensor[] refK = new Tensor[36];
        for (int l = 0; l < 36; l++) {
            refK[l] = engine.kvCache().gather(s.seqId(), l)[0];
        }

        // ---- batch: one prefill step puts 9 tokens in the cache ----
        EngineConfig cfg = EngineConfig.builder().maxNumSeqs(4).maxNumBatchedTokens(8192)
                .numLayers(36).numHeads(16).headDim(128).build();
        Scheduler scheduler = new Scheduler(cfg, Scheduler.Policy.FCFS);
        Tensor[] batchK;
        try (Qwen25VLContinuousBatcher batcher =
                     new Qwen25VLContinuousBatcher(model, proc, dev, 36, 16, 128, 16, 2048, scheduler)) {
            Sequence seq = new Sequence(ids, SamplingParams.greedy(8));
            batcher.submit(seq, List.of());
            batcher.step();
            System.out.println("batch first token = " + seq.outputTokenIds()
                    + "  cacheLen=" + batcher.kvCache().sequenceLength(seq.cacheSeqId()));
            batchK = new Tensor[36];
            for (int l = 0; l < 36; l++) {
                batchK[l] = batcher.kvCache().gather(seq.cacheSeqId(), l)[0];
            }
        }

        // ---- diff ----
        System.out.println();
        System.out.println("ref  K[0] shape = " + refK[0].size(0) + "x" + refK[0].size(1) + "x" + refK[0].size(2));
        System.out.println("batch K[0] shape = " + batchK[0].size(0) + "x" + batchK[0].size(1) + "x" + batchK[0].size(2));
        for (int l : new int[]{0, 1, 17, 35}) {
            float[] a = T.toFloatArray(refK[l].to(org.bytedeco.pytorch.global.torch.ScalarType.Float).cpu());
            float[] b = T.toFloatArray(batchK[l].to(org.bytedeco.pytorch.global.torch.ScalarType.Float).cpu());
            double maxDiff = 0;
            int n = Math.min(a.length, b.length);
            for (int i = 0; i < n; i++) maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
            System.out.printf("layer %2d: refLen=%d batchLen=%d maxAbsDiff=%.6f%n",
                    l, a.length, b.length, maxDiff);
        }
        engine.close();
    }
}
