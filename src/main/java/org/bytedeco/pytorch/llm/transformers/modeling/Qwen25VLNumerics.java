package org.bytedeco.pytorch.llm.transformers.modeling;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/** Diagnose the numeric path of the Qwen2.5-VL forward on MPS. */
public class Qwen25VLNumerics {
    public static void main(String[] args) throws Exception {
        Path dir = Path.of("/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct");
        Device dev = Qwen2_5_VLForConditionalGeneration.bestDevice();
        Qwen2_5_VLForConditionalGeneration model = Qwen2_5_VLForConditionalGeneration.load(dir, dev);

        // Inspect the actual parameter devices and dtypes.
        var params = model.parameters(true);
        System.out.println("num params=" + params.size());
        for (int i = 0; i < Math.min(6, params.size()); i++) {
            Tensor p = params.get(i);
            System.out.println("  param[" + i + "] shape=" + java.util.Arrays.toString(p.shape())
                    + " dtype=" + p.scalar_type() + " device=" + p.device().type()
                    + " min=" + p.min().item_float() + " max=" + p.max().item_float());
        }
        // The embedding matrix specifically.
        Tensor emb = model.languageModel().embed_tokens.weight();
        System.out.println("embed: shape=" + java.util.Arrays.toString(emb.shape())
                + " dtype=" + emb.scalar_type() + " dev=" + emb.device().type()
                + " min=" + emb.min().item_float() + " max=" + emb.max().item_float()
                + " mean=" + emb.mean().item_float());
        Tensor head = model.lm().lmHead().weight();
        System.out.println("lm_head: shape=" + java.util.Arrays.toString(head.shape())
                + " dtype=" + head.scalar_type() + " dev=" + head.device().type()
                + " min=" + head.min().item_float() + " max=" + head.max().item_float());

        // Run the LM body only, no head.
        Tensor ids = T.to(T.tensor(new int[]{1, 2, 3, 4}), dev);
        Tensor hidden = model.languageModel().forwardEmbeddings(
                model.languageModel().embed_tokens.forward(ids));
        System.out.println("hidden: shape=" + java.util.Arrays.toString(hidden.shape())
                + " dtype=" + hidden.scalar_type() + " dev=" + hidden.device().type()
                + " min=" + hidden.min().item_float() + " max=" + hidden.max().item_float()
                + " nan=" + hidden.isnan().any().item_bool());

        Tensor logits = model.lm().lmHead().forward(hidden);
        System.out.println("logits: min=" + logits.min().item_float()
                + " max=" + logits.max().item_float()
                + " nan=" + logits.isnan().any().item_bool());
    }
}
