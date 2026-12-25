package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Isolate: does adding the image change the logits? */
public class Qwen25VLDiff {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
        var proc = org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor.qwen2_5_vl();

        int H = 224, W = 224;
        var img = Qwen25VLMultimodalTest.toTensor(
                new java.awt.image.BufferedImage(W, H, java.awt.image.BufferedImage.TYPE_INT_RGB));
        var engine = new org.bytedeco.pytorch.llm.omni.Qwen25VLMultimodalEngine(model, proc, dev, 16);
        var feats = engine.encodeImages(java.util.List.of(img));
        Tensor vision = feats.get(0);

        int[] textIds = tok.encodeToIds("中国的首都是哪里？", false);
        int nVis = proc.imageProcessor().numVisualTokens(H, W);
        int[] ids = new int[textIds.length + nVis + 2];
        System.arraycopy(textIds, 0, ids, 0, textIds.length);
        ids[textIds.length] = 151652;
        for (int i = 0; i < nVis; i++) ids[textIds.length + 1 + i] = 151655;
        ids[ids.length - 1] = 151653;

        int[] gridArr = proc.imageProcessor().gridFor(H, W);
        Tensor gridT = T.to(T.tensor(new long[]{gridArr[0], gridArr[1], gridArr[2]}).reshape(new long[]{1, 3}), dev);
        Tensor idsT = T.to(T.tensor(ids), dev);

        // (a) plain text-only forward on the SAME sequence (placeholders -> text embeddings)
        Tensor lgText = model.forward(idsT);
        // (b) multimodal forward with the vision features
        Tensor lgVision = model.forwardWithVision(idsT, vision, gridT, null);

        System.out.println("text   argmax=" + (int) lgText.select(1, ids.length-1).squeeze(0).argmax().item_long()
                + " maxlogit=" + lgText.max().item_float());
        System.out.println("vision argmax=" + (int) lgVision.select(1, ids.length-1).squeeze(0).argmax().item_long()
                + " maxlogit=" + lgVision.max().item_float());

        // The last-position logits (the one that matters for generation)
        Tensor lt = lgText.select(1, ids.length-1).squeeze(0);
        Tensor lv = lgVision.select(1, ids.length-1).squeeze(0);
        System.out.println("text   last-top5: ");
        var tt = lt.topk(5);
        long[] tvi = T.toLongArray(tt.get1().cpu());
        for (long t : tvi) System.out.println("   " + t + " " + lt.select(0,t).item_float() + " '" + tok.decode(new int[]{(int)t}) + "'");
        System.out.println("vision last-top5: ");
        var tv = lv.topk(5);
        long[] vvi = T.toLongArray(tv.get1().cpu());
        for (long t : vvi) System.out.println("   " + t + " " + lv.select(0,t).item_float() + " '" + tok.decode(new int[]{(int)t}) + "'");

        // Does the scatter actually change the embedding?
        Tensor emb = model.languageModel().embed_tokens.forward(idsT);
        System.out.println("embed[textpos] norm=" + emb.select(1,0).squeeze(0).norm().item_float());
        System.out.println("embed[visionpos] norm=" + emb.select(1,textIds.length+1).squeeze(0).norm().item_float());
    }
}
