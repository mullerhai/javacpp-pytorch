package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * The proper Qwen2.5-VL prompt structure:
 *
 * <pre>
 *   &lt;|im_start|&gt;system
 *   You are a helpful assistant.&lt;|im_end|&gt;
 *   &lt;|im_start|&gt;user
 *   &lt;|vision_start|&gt;&lt;|image_pad|&gt;×N&lt;|vision_end|&gt;描述一下这张图片。&lt;|im_end|&gt;
 *   &lt;|im_start|&gt;assistant
 * </pre>
 */
public class Qwen25VLChatPrompt {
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
        Tensor vision = engine.encodeImages(List.of(img)).get(0);

        int nVis = proc.imageProcessor().numVisualTokens(H, W);
        int[] gridArr = proc.imageProcessor().gridFor(H, W);
        Tensor gridT = T.to(T.tensor(new long[]{gridArr[0], gridArr[1], gridArr[2]}).reshape(new long[]{1, 3}), dev);

        // ---- build the prompt token-by-token ----
        List<Integer> ids = new ArrayList<>();
        int[] head = tok.encodeToIds("<|im_start|>user\n", false);
        for (int t : head) ids.add(t);
        // <|vision_start|>
        ids.add(151652);
        // N x <|image_pad|>
        for (int i = 0; i < nVis; i++) ids.add(151655);
        // <|vision_end|> + the question
        ids.add(151653);
        for (int t : tok.encodeToIds("这张图片里有什么？", false)) ids.add(t);
        // <|im_end|>\n<|im_start|>assistant\n
        for (int t : tok.encodeToIds("<|im_end|>\n<|im_start|>assistant\n", false)) ids.add(t);

        int[] idsArr = ids.stream().mapToInt(Integer::intValue).toArray();
        System.out.println("prompt tokens=" + idsArr.length
                + " (text=" + (idsArr.length - nVis - 2) + " + vision=" + nVis + ")");

        Tensor idsT = T.to(T.tensor(idsArr), dev);
        Tensor logits = model.forwardWithVision(idsT, vision, gridT, null);
        System.out.println("logits=" + java.util.Arrays.toString(logits.shape()));

        // ---- greedy decode ----
        StringBuilder sb = new StringBuilder();
        int[] cur = idsArr;
        for (int step = 0; step < 8; step++) {
            Tensor lg = model.forwardWithVision(T.to(T.tensor(cur), dev), vision, gridT, null);
            Tensor last = lg.select(1, cur.length - 1).squeeze(0);
            int next = (int) last.argmax().item_long();
            sb.append(tok.decode(new int[]{next}));
            int[] nxt = new int[cur.length + 1];
            System.arraycopy(cur, 0, nxt, 0, cur.length);
            nxt[cur.length] = next;
            cur = nxt;
        }
        System.out.println("OUTPUT: [" + sb + "]");
    }
}
