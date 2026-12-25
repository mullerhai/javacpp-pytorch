package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.omni.Qwen25VLMultimodalEngine;
import org.bytedeco.pytorch.llm.transformers.processing.Qwen2_5_VLProcessor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;

/**
 * End-to-end multimodal test: synthetic image → ViT → merger → mRoPE LM → text.
 *
 * <p>Verifies:
 * <ul>
 *   <li>the visual token count matches the placeholder expansion;</li>
 *   <li>the ViT + merger produce the expected number of feature rows;</li>
 *   <li>the scatter into the embedding sequence lines up;</li>
 *   <li>the model still generates coherent text with a vision prefix.</li>
 * </ul>
 */
public class Qwen25VLMultimodalTest {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);
        Qwen2_5_VLProcessor processor = Qwen2_5_VLProcessor.qwen2_5_vl();
        Qwen25VLMultimodalEngine engine = new Qwen25VLMultimodalEngine(model, processor, dev, 64);

        // ---- a synthetic image: 448x448 with a red square on white ----
        int H = 224, W = 224;
        BufferedImage img = new BufferedImage(W, H, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, W, H);
        g.setColor(Color.RED);
        g.fillRect(W / 4, H / 4, W / 2, H / 2);
        g.setColor(Color.BLUE);
        g.fillOval(W / 10, H / 10, W / 5, H / 5);
        g.dispose();
        Tensor image = toTensor(img);
        System.out.println("image tensor shape=" + java.util.Arrays.toString(image.shape()));

        // ---- processor: how many visual tokens? ----
        var p = processor.imageProcessor();
        int[] smart = p.smartResize(H, W);
        System.out.println("smart_resize=" + smart[0] + "x" + smart[1]
                + " grid=" + java.util.Arrays.toString(p.gridFor(H, W))
                + " visualTokens=" + p.numVisualTokens(H, W));

        // ---- engine: encode the image ----
        long t0 = System.currentTimeMillis();
        List<Tensor> feats = engine.encodeImages(List.of(image));
        long encMs = System.currentTimeMillis() - t0;
        Tensor vision = feats.get(0);
        System.out.println("vision features shape=" + java.util.Arrays.toString(vision.shape())
                + " encode ms=" + encMs);
        System.out.println("EXPECTED visual rows = " + p.numVisualTokens(H, W)
                + "  ACTUAL = " + vision.size(0)
                + "  MATCH=" + (vision.size(0) == p.numVisualTokens(H, W)));

        // ---- cache hit on the second call ----
        long t1 = System.currentTimeMillis();
        engine.encodeImages(List.of(image));
        System.out.println("second encode ms=" + (System.currentTimeMillis() - t1)
                + " hits=" + engine.visionCacheHits() + " misses=" + engine.visionCacheMisses());

        // ---- full multimodal forward: text + image ----
        var tok = org.bytedeco.pytorch.llm.tokenizers.FastTokenizer.fromDirectory(dir);
        String prompt = "这张图片里有什么？";
        int[] textIds = tok.encodeToIds(prompt, false);

        // Build the token sequence: text, then <vision_start> + N placeholders + <vision_end>
        int nVis = p.numVisualTokens(H, W);
        int[] ids = new int[textIds.length + nVis + 2];
        System.arraycopy(textIds, 0, ids, 0, textIds.length);
        ids[textIds.length] = 151652;                       // vision_start
        for (int i = 0; i < nVis; i++) ids[textIds.length + 1 + i] = 151655;  // image_token
        ids[ids.length - 1] = 151653;                       // vision_end

        // Build the grid tensor for the mRoPE position ids.
        int[] gridArr = p.gridFor(H, W);
        long[] gflat = {gridArr[0], gridArr[1], gridArr[2]};
        Tensor gridT = T.to(T.tensor(gflat).reshape(new long[]{1, 3}), dev);

        long t2 = System.currentTimeMillis();
        Tensor logits = model.forwardWithVision(T.to(T.tensor(ids), dev), vision, gridT, null);
        System.out.println("multimodal forward ms=" + (System.currentTimeMillis() - t2)
                + " logits=" + java.util.Arrays.toString(logits.shape()));

        // Decode greedily from the full sequence (no cache — simple path).
        StringBuilder sb = new StringBuilder();
        int[] cur = ids;
        for (int step = 0; step < 6; step++) {
            Tensor lg = model.forwardWithVision(T.to(T.tensor(cur), dev), vision, gridT, null);
            Tensor last = lg.select(1, cur.length - 1).squeeze(0);
            int next = (int) last.argmax().item_long();
            sb.append(tok.decode(new int[]{next}));
            int[] nxt = new int[cur.length + 1];
            System.arraycopy(cur, 0, nxt, 0, cur.length);
            nxt[cur.length] = next;
            cur = nxt;
        }
        System.out.println("IMAGE-GROUNDED OUTPUT: " + sb);
    }

    /** BufferedImage → float tensor [3, H, W] in RGB, 0..1. */
    static Tensor toTensor(BufferedImage img) {
        int W = img.getWidth(), H = img.getHeight();
        float[] data = new float[3 * H * W];
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int rgb = img.getRGB(x, y);
                data[y * W + x] = ((rgb >> 16) & 0xFF) / 255f;
                data[H * W + y * W + x] = ((rgb >> 8) & 0xFF) / 255f;
                data[2 * H * W + y * W + x] = (rgb & 0xFF) / 255f;
            }
        }
        return T.tensor(data).reshape(new long[]{3, H, W});
    }
}
