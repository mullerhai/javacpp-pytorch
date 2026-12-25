package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Trace the scatter: what rows do the vision features land on? */
public class Qwen25VLScatterTrace {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var proc = org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor.qwen2_5_vl();

        int H = 224, W = 224;
        var img = Qwen25VLMultimodalTest.toTensor(
                new java.awt.image.BufferedImage(W, H, java.awt.image.BufferedImage.TYPE_INT_RGB));
        var engine = new org.bytedeco.pytorch.llm.omni.Qwen25VLMultimodalEngine(model, proc, dev, 16);
        Tensor vision = engine.encodeImages(java.util.List.of(img)).get(0);
        System.out.println("vision rows=" + vision.size(0) + " cols=" + vision.size(1)
                + " dtype=" + vision.scalar_type() + " dev=" + vision.device().type());
        System.out.println("vision row0 norm=" + vision.select(0,0).norm().item_float());
        System.out.println("vision row1 norm=" + vision.select(0,1).norm().item_float());

        // Same but through the processor path, to compare.
        var pp = proc.prepare(new java.util.ArrayList<>(), java.util.List.of(img));
        System.out.println("processor pixelValues=" + java.util.Arrays.toString(pp.pixelValues().shape())
                + " grid=" + java.util.Arrays.toString(pp.gridTHW()[0])
                + " visualTokenCount=" + pp.visualTokenCount());

        // What does the ViT produce directly?
        Tensor pv = T.to(pp.pixelValues(), dev);
        int[] gr = pp.gridTHW()[0];
        Tensor gridT = T.to(T.tensor(new long[]{gr[0], gr[1], gr[2]}).reshape(new long[]{1,3}), dev);
        Tensor raw = model.visual().forward(pv, gridT);
        System.out.println("raw ViT out=" + java.util.Arrays.toString(raw.shape())
                + " row0 norm=" + raw.select(0,0).norm().item_float());
        System.out.println("engine vision == raw? row0 norm " + vision.select(0,0).norm().item_float());
    }
}
