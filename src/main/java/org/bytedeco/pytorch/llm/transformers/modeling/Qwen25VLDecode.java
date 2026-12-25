package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Validate the Qwen2.5-VL forward against expected behaviour (greedy decode). */
public class Qwen25VLDecode {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);

        // A real Chinese prompt, tokenized with the model's own tokenizer.
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
        String prompt = "中国的首都是哪里？";
        int[] ids = tok.encodeToIds(prompt, false);
        System.out.println("prompt='" + prompt + "' tokens=" + ids.length
                + " first=" + java.util.Arrays.toString(java.util.Arrays.copyOf(ids, Math.min(8, ids.length))));

        // Greedy decode 12 tokens.
        long t0 = System.currentTimeMillis();
        StringBuilder sb = new StringBuilder();
        int[] cur = ids;
        for (int step = 0; step < 12; step++) {
            Tensor logits = model.forward(T.to(T.tensor(cur), dev));
            Tensor last = logits.select(1, cur.length - 1);
            Tensor best = last.argmax();
            int next = (int) best.item_long();
            sb.append(tok.decode(new int[]{next}));
            int[] nxt = new int[cur.length + 1];
            System.arraycopy(cur, 0, nxt, 0, cur.length);
            nxt[cur.length] = next;
            cur = nxt;
        }
        long ms = System.currentTimeMillis() - t0;
        System.out.println("decoded: " + sb);
        System.out.println("decode ms=" + ms + " (" + (12 * 1000 / Math.max(1, ms)) + " tok/s)");
    }
}
