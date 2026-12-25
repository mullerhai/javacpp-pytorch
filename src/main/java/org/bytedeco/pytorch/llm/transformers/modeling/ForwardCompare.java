package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.tokenizers.FastTokenizer;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;
import java.util.List;

/**
 * Compares the reference (single-sequence) forward with the batch forward on
 * IDENTICAL inputs, to localise a divergence.
 */
public final class ForwardCompare {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        FastTokenizer tok = FastTokenizer.fromDirectory(dir);
        Qwen2_5_VLProcessor proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        String chat = "user\n中国的首都是哪里？\nassistant\n";
        int[] ids = tok.encodeToIds(chat, false);

        // ---- prefill all 9 prompt tokens, keep the KV ----
        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 2048, 128);
        var s = engine.createSession(ids, List.of());
        int first = engine.decodeNext(s);       // feeds prompt[8], samples the first token
        System.out.println("first token = " + first);
        int cacheLen = s.cachedTokens();
        System.out.println("cacheLen = " + cacheLen);

        // The token to feed next.
        int feed = first;

        // ---- (a) the reference path ----
        Tensor[] pastKs = new Tensor[36];
        Tensor[] pastVs = new Tensor[36];
        for (int l = 0; l < 36; l++) {
            Tensor[] kv = engine.kvCache().gather(s.seqId(), l);
            pastKs[l] = kv[0].permute(1, 0, 2).unsqueeze(0);
            pastVs[l] = kv[1].permute(1, 0, 2).unsqueeze(0);
        }
        Tensor one = T.to(T.tensor(new int[]{feed}), dev);
        Object[] refOut = model.forwardWithVisionCached(one, null, null, null, pastKs, pastVs, cacheLen);
        Tensor refLogits = (Tensor) refOut[0];
        System.out.println("ref logits shape = " + refLogits.size(0) + "x" + refLogits.size(1) + "x" + refLogits.size(2));
        printTop("REF ", refLogits.select(1, 0).squeeze(0));

        // ---- (b) the batch path, same inputs ----
        Tensor oneB = T.to(org.bytedeco.pytorch.global.torch.tensor(new long[][]{{feed}}), dev);
        long[] rowOffsets = new long[]{cacheLen};
        long[] pastLens = new long[]{cacheLen};
        int[] rowLastPos = new int[]{0};
        Object[] bOut = model.forwardBatchWithVision(oneB, null, null, rowOffsets,
                pastKs, pastVs, pastLens, rowLastPos);
        Tensor bLogits = (Tensor) bOut[0];
        System.out.println("batch logits shape = " + bLogits.size(0) + "x" + bLogits.size(1));
        printTop("BATCH", bLogits.select(0, 0));

        // ---- (c) the batch path but WITHOUT the variable-length mask ----
        Object[] cOut = model.forwardBatchWithVision(oneB, null, null, rowOffsets,
                pastKs, pastVs, null, rowLastPos);
        Tensor cLogits = (Tensor) cOut[0];
        printTop("BATCH-nomask", cLogits.select(0, 0));

        engine.close();
    }

    private static void printTop(String tag, Tensor logits) {
        Tensor v = logits.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        org.bytedeco.pytorch.T_TensorTensor_T top =
                org.bytedeco.pytorch.global.torch.topk(v, 5);
        // torch.topk returns (values, indices).
        float[] val = T.toFloatArray(top.get0().select(0, 0).cpu());
        long[] idx = T.toLongArray(top.get1().select(0, 0).cpu().to(
                org.bytedeco.pytorch.global.torch.ScalarType.Long));
        StringBuilder sb = new StringBuilder(tag + " top5: ");
        for (int i = 0; i < idx.length; i++) {
            sb.append(idx[i]).append("(").append(String.format("%.3f", val[i])).append(") ");
        }
        System.out.println(sb);
    }
}
