package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.omni.Qwen25VLCachedEngine;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Verify that the KV-cache path produces the SAME output as the uncached path,
 * and measure the speedup.
 */
public class Qwen25VLCacheVerify {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
        var proc = Qwen2_5_VLProcessor.qwen2_5_vl();

        // ---- the engine with a paged KV cache ----
        // 36 layers, 16 Q heads (2 KV heads, GQA 8:1), headDim 128, block 16
        var engine = new Qwen25VLCachedEngine(model, proc, dev, 36, 16, 128, 16, 8192, 128);

        int[] textIds = tok.encodeToIds("中国的首都是哪里？", false);
        System.out.println("prompt tokens=" + textIds.length);

        // ================= path A: uncached greedy decode =================
        StringBuilder a = new StringBuilder();
        int[] curA = textIds;
        long t0 = System.currentTimeMillis();
        for (int step = 0; step < 10; step++) {
            Tensor lg = model.forward(T.to(T.tensor(curA), dev));
            Tensor last = lg.select(1, curA.length - 1).squeeze(0);
            int next = (int) last.argmax().item_long();
            a.append(tok.decode(new int[]{next}));
            int[] nxt = new int[curA.length + 1];
            System.arraycopy(curA, 0, nxt, 0, curA.length);
            nxt[curA.length] = next;
            curA = nxt;
        }
        long msA = System.currentTimeMillis() - t0;
        System.out.println("A (no cache)  : [" + a + "]  ms=" + msA);

        // ================= path B: KV-cache greedy decode =================
        StringBuilder b = new StringBuilder();
        long t1 = System.currentTimeMillis();
        var session = engine.createSession(textIds, List.of());
        long msPrefill = System.currentTimeMillis() - t1;

        // The prefill produced the logits for the last prompt token → sample.
        // createSession doesn't return the logits, so re-run a 1-token decode
        // to get the sampling step going.
        long t2 = System.currentTimeMillis();
        int next = engine.decodeNext(session);
        b.append(tok.decode(new int[]{next}));
        for (int step = 1; step < 10; step++) {
            next = engine.decodeNext(session);
            b.append(tok.decode(new int[]{next}));
        }
        long msB = System.currentTimeMillis() - t2;
        System.out.println("B (kv cache)  : [" + b + "]  prefill ms=" + msPrefill
                + " decode ms=" + msB);

        // ================= prefix cache check =================
        // Re-create the same session → the prefix should hit.
        long t3 = System.currentTimeMillis();
        var session2 = engine.createSession(textIds, List.of());
        long msPrefix = System.currentTimeMillis() - t3;
        System.out.println("prefix reuse: ms=" + msPrefix
                + " prefixHits=" + engine.prefixCacheHits()
                + " (cachedTokens=" + session2.cachedTokens() + ")");

        // ================= vision cache check =================
        int H = 224, W = 224;
        var img = Qwen25VLMultimodalTest.toTensor(
                new java.awt.image.BufferedImage(W, H, java.awt.image.BufferedImage.TYPE_INT_RGB));
        long t4 = System.currentTimeMillis();
        engine.encodeImages(List.of(img));
        long msVis1 = System.currentTimeMillis() - t4;
        long t5 = System.currentTimeMillis();
        engine.encodeImages(List.of(img));
        long msVis2 = System.currentTimeMillis() - t5;
        System.out.println("vision: first ms=" + msVis1 + " second ms=" + msVis2
                + " hits=" + engine.visionCacheHits() + " misses=" + engine.visionCacheMisses());

        System.out.println("MATCH = " + a.toString().trim().equals(b.toString().trim()));
    }
}
