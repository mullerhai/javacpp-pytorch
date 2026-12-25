package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Compare the Java greedy decode against the raw token ids. */
public class Qwen25VLTokenProbe {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);

        int[] ids = tok.encodeToIds("中国的首都是哪里？", false);
        System.out.println("ids=" + java.util.Arrays.toString(ids));
        System.out.println("decode(ids)='" + tok.decode(ids) + "'");

        Tensor logits = model.forward(T.to(T.tensor(ids), dev));
        Tensor last = logits.select(1, ids.length - 1).squeeze(0);  // [V]
        int next = (int) last.argmax().item_long();
        System.out.println("next token id=" + next
                + " decode='" + tok.decode(new int[]{next}) + "'"
                + " logit=" + last.select(0, next).item_float());

        // Top-5
        var top = last.topk(5);
        long[] tv = T.toLongArray(top.get1().cpu());
        for (long t : tv) {
            System.out.println("  top token " + t + " logit=" + last.select(0, t).item_float()
                    + " '" + tok.decode(new int[]{(int) t}) + "'");
        }
    }
}
