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

/**
 * Localises the divergence between the batch path and the reference path.
 *
 * <p>Two hypotheses are tested:</p>
 * <ol>
 *   <li>the batch's <b>forward wiring</b> is wrong — feeding the batch's own
 *       cache through the <i>reference</i> forward would then disagree with
 *       the batch's own forward;</li>
 *   <li>the batch's <b>cache contents</b> differ from the reference's
 *       (because the batch prefills all 9 tokens in one forward while the
 *       reference prefills 8 and decodes the 9th separately).</li>
 * </ol>
 */
public final class BatchLocalize {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        Qwen2_5_VLProcessor proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        String chat = "user\n中国的首都是哪里？\nassistant\n";
        int[] ids = tok.encodeToIds(chat, false);

        // ================= the reference =================
        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 2048, 128);
        var s = engine.createSession(ids, List.of());
        int first = engine.decodeNext(s);
        System.out.println("ref  token0 = " + first + "  cacheLen=" + s.cachedTokens());
        int refToken1 = engine.decodeNext(s);
        System.out.println("ref  token1 = " + refToken1 + "  cacheLen=" + s.cachedTokens());

        // ================= the batch =================
        EngineConfig cfg = EngineConfig.builder().maxNumSeqs(4).maxNumBatchedTokens(8192)
                .numLayers(36).numHeads(16).headDim(128).build();
        Scheduler scheduler = new Scheduler(cfg, Scheduler.Policy.FCFS);
        try (Qwen25VLContinuousBatcher batcher =
                     new Qwen25VLContinuousBatcher(model, proc, dev, 36, 16, 128, 16, 2048, scheduler)) {
            Sequence seq = new Sequence(ids, SamplingParams.greedy(8));
            batcher.submit(seq, List.of());
            batcher.step();
            System.out.println("batch token0 = " + seq.outputTokenIds()
                    + "  cacheLen=" + batcher.kvCache().sequenceLength(seq.cacheSeqId()));

            // ---- hypothesis 1: is the batch's FORWARD wiring wrong? ----
            // Feed the batch's own cache through the REFERENCE forward.
            long cacheLen = batcher.kvCache().sequenceLength(seq.cacheSeqId());
            Tensor[] pastKs = new Tensor[36];
            Tensor[] pastVs = new Tensor[36];
            for (int l = 0; l < 36; l++) {
                Tensor[] kv = batcher.kvCache().gather(seq.cacheSeqId(), l);
                pastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
                pastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
            }
            int feed = first;
            Tensor one = T.to(T.tensor(new int[]{feed}), dev);
            Object[] refFwd = model.forwardWithVisionCached(one, null, null, null,
                    pastKs, pastVs, cacheLen);
            Tensor refLogits = (Tensor) refFwd[0];
            int viaRef = (int) org.bytedeco.pytorch.global.torch
                    .argmax(refLogits.select(1, 0).squeeze(0)).item_long();
            System.out.println("batch cache + REFERENCE forward -> token = " + viaRef
                    + "   (batch's own forward gave " + batcher.kvCache().sequenceLength(seq.cacheSeqId())
                    + " cached tokens; next batch step pending)");

            // ---- the batch's own next step ----
            batcher.step();
            System.out.println("batch token1 = " + seq.outputTokenIds());

            // ---- hypothesis 2: the reference cache + the BATCH forward ----
            long refCacheLen = s.cachedTokens();
            Tensor[] refPastKs = new Tensor[36];
            Tensor[] refPastVs = new Tensor[36];
            for (int l = 0; l < 36; l++) {
                Tensor[] kv = engine.kvCache().gather(s.seqId(), l);
                refPastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
                refPastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
            }
            Tensor oneB = T.to(org.bytedeco.pytorch.global.torch.tensor(new long[][]{{feed}}), dev);
            Object[] bFwd = model.forwardBatchWithVision(oneB, null, null,
                    new long[]{refCacheLen}, refPastKs, refPastVs,
                    new long[]{refCacheLen}, new int[]{0});
            Tensor bLogits = (Tensor) bFwd[0];
            int viaBatch = (int) org.bytedeco.pytorch.global.torch
                    .argmax(bLogits.select(0, 0)).item_long();
            System.out.println("ref cache + BATCH forward -> token = " + viaBatch);
        }
        engine.close();
    }
}
