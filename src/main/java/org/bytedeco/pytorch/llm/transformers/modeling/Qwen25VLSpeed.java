package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;
import java.util.List;

/** Measure per-step forward cost to locate the bottleneck. */
public class Qwen25VLSpeed {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var proc = org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor.qwen2_5_vl();

        int H = 224, W = 224;
        var img = Qwen25VLMultimodalTest.toTensor(
                new java.awt.image.BufferedImage(W, H, java.awt.image.BufferedImage.TYPE_INT_RGB));
        var engine = new org.bytedeco.pytorch.llm.omni.Qwen25VLMultimodalEngine(model, proc, dev, 16);
        Tensor visionAll = engine.encodeImages(List.of(img)).get(0);
        Tensor vision = visionAll;
        int[] gridArr = proc.imageProcessor().gridFor(H, W);
        Tensor gridT = T.to(T.tensor(new long[]{gridArr[0], gridArr[1], gridArr[2]}).reshape(new long[]{1, 3}), dev);

        for (int len : new int[]{16, 32, 64, 128}) {
            vision = visionAll;
            // Put the vision placeholders at the front so the scatter matches.
            int[] ids = new int[len];
            for (int i = 0; i < len; i++) ids[i] = 1000 + i;
            int nPlace = Math.min(64, len);
            for (int i = 0; i < nPlace; i++) ids[i] = 151655;
            // Only use a vision tensor whose row count matches the placeholders.
            vision = vision.slice(0, new org.bytedeco.pytorch.LongOptional(0),
                    new org.bytedeco.pytorch.LongOptional(nPlace), 1);
            // Only use a vision tensor whose row count matches the placeholders.
            vision = vision.slice(0, new org.bytedeco.pytorch.LongOptional(0),
                    new org.bytedeco.pytorch.LongOptional(nPlace), 1);
            Tensor idsT = T.to(T.tensor(ids), dev);

            // warmup
            model.forwardWithVision(idsT, vision, gridT, null);

            long t0 = System.currentTimeMillis();
            int reps = 5;
            for (int r = 0; r < reps; r++) model.forwardWithVision(idsT, vision, gridT, null);
            long ms = (System.currentTimeMillis() - t0) / reps;
            System.out.println("len=" + len + " forward ms=" + ms);
        }

        // Compare: text-only forward at the same lengths (no vision scatter)
        for (int len : new int[]{16, 64, 128}) {
            int[] ids = new int[len];
            for (int i = 0; i < len; i++) ids[i] = 1000 + i;
            Tensor idsT = T.to(T.tensor(ids), dev);
            model.forward(idsT);
            long t0 = System.currentTimeMillis();
            int reps = 5;
            for (int r = 0; r < reps; r++) model.forward(idsT);
            System.out.println("len=" + len + " TEXT-ONLY forward ms=" + (System.currentTimeMillis() - t0) / reps);
        }
    }
}
