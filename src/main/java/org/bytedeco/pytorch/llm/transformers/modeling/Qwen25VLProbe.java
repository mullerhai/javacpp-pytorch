package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** End-to-end probe: load the real Qwen2.5-VL checkpoint onto the accelerator. */
public class Qwen25VLProbe {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");

        System.out.println("cuda_avail=" + org.bytedeco.pytorch.global.torch.cuda_is_available()
                + " has_mps=" + org.bytedeco.pytorch.global.torch.hasMPS());
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        System.out.println("device=" + dev);

        long t0 = System.currentTimeMillis();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        System.out.println("load ms=" + (System.currentTimeMillis() - t0));

        // Text-only forward on a tiny prompt, on the accelerator.
        Tensor ids = org.bytedeco.pytorch.llm.transformers.utils.T.to(T.tensor(new int[]{1, 2, 3, 4}), dev);
        long t1 = System.currentTimeMillis();
        Tensor logits = model.forward(ids);
        System.out.println("forward ms=" + (System.currentTimeMillis() - t1));
        System.out.println("logits shape=" + java.util.Arrays.toString(logits.shape())
                + " device=" + logits.device());
        float[] v = T.toFloatArray(logits.reshape(new long[]{-1}).to(org.bytedeco.pytorch.global.torch.ScalarType.Float));
        System.out.println("logit[0..4]=" + java.util.Arrays.toString(java.util.Arrays.copyOf(v, 5)));
    }
}
