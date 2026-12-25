package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Time the pieces of the vision path to find the slow spot. */
public class Qwen25VLVisionTiming {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);

        var proc = org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor.qwen2_5_vl();

        // Small image first (112x112 -> 8x8 patches -> 16 visual tokens).
        for (int size : new int[]{112, 224}) {
            var img = Qwen25VLMultimodalTest.toTensor(
                    new java.awt.image.BufferedImage(size, size, java.awt.image.BufferedImage.TYPE_INT_RGB));
            long t0 = System.currentTimeMillis();
            var p = proc.imageProcessor().process(img);
            long t1 = System.currentTimeMillis();
            System.out.println("size=" + size + " preprocess ms=" + (t1 - t0)
                    + " pixelValues=" + java.util.Arrays.toString(p.pixelValues().shape())
                    + " grid=" + java.util.Arrays.toString(p.grid()));

            Tensor pv = T.to(p.pixelValues(), dev);
            int[][] g = {p.grid()};
            long[] flat = new long[g.length * 3];
            for (int i = 0; i < g.length; i++) { flat[i*3]=g[i][0]; flat[i*3+1]=g[i][1]; flat[i*3+2]=g[i][2]; }
            Tensor grid = T.to(T.tensor(flat).reshape(new long[]{g.length, 3}), dev);

            long t2 = System.currentTimeMillis();
            Tensor v = model.visual().forward(pv, grid);
            long t3 = System.currentTimeMillis();
            System.out.println("  ViT forward ms=" + (t3 - t2)
                    + " out=" + java.util.Arrays.toString(v.shape()));
        }
    }
}
