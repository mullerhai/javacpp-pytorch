package org.bytedeco.pytorch.llm.llamafactory;

import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.FinetuningType;
import org.bytedeco.pytorch.llm.llamafactory.hparams.ModelArgs;
import org.bytedeco.pytorch.llm.llamafactory.model.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.nio.file.Path;

/**
 * Probe: does the LLaMA-Factory {@link ModelLoader} load the <b>real</b>
 * Qwen2.5-VL weights, or does it build a randomly-initialised model?
 *
 * <p>This is the single most important precondition of the end-to-end run:
 * an ASFT test on random weights proves nothing.</p>
 */
public class ProbeRealWeights {

    public static void main(String[] args) throws Exception {
        String path = args.length > 0 ? args[0]
                : "/Users/muller/Downloads/javacpp-mini-torch-master/pytorch/models/Qwen_Qwen2.5-VL-3B-Instruct";

        System.out.println("=== resolving config for " + path + " ===");
        ModelArgs ma = ModelArgs.builder().modelNameOrPath(path).build();
        var cfg = ModelLoader.resolveConfig(ma);
        System.out.println("modelType=" + cfg.modelType()
                + " hidden=" + cfg.hiddenSize()
                + " layers=" + cfg.numHiddenLayers()
                + " heads=" + cfg.numAttentionHeads()
                + " kvHeads=" + cfg.numKeyValueHeads()
                + " vocab=" + cfg.vocabSize()
                + " inter=" + cfg.intermediateSize()
                + " tie=" + cfg.tieWordEmbeddings()
                + " dtype=" + cfg.torchDtype());

        System.out.println();
        System.out.println("=== loading via ModelLoader ===");
        long t0 = System.currentTimeMillis();
        ModelLoader.LoadedModel loaded = ModelLoader.load(ma,
                FinetuningArgs.builder().finetuningType(FinetuningType.LORA).build());
        System.out.println("load ms=" + (System.currentTimeMillis() - t0));
        System.out.println("module class=" + loaded.module().getClass().getName());
        System.out.println("causalLM=" + (loaded.causalLM() == null ? "null" : "present"));

        // Inspect a weight: if the checkpoint was never loaded, the values are
        // random N(0, 1) — clearly different from a trained model.
        var m = loaded.module();
        System.out.println();
        System.out.println("=== parameter stats ===");
        var params = m.parameters();
        System.out.println("param tensor count=" + params.size());
        int shown = 0;
        for (int i = 0; i < params.size() && shown < 5; i++) {
            var w = params.get(i);
            if (w == null || !w.defined() || w.numel() == 0) continue;
            shown++;
            int n = (int) Math.min(64, w.numel());
            float[] a = T.toFloatArray(w.reshape(new long[]{n}));
            double mean = 0, var = 0;
            for (float v : a) mean += v;
            mean /= a.length;
            for (float v : a) var += (v - mean) * (v - mean);
            var /= a.length;
            System.out.println("  param[" + i + "]"
                    + " shape=" + java.util.Arrays.toString(w.shape())
                    + " dtype=" + w.scalar_type()
                    + " mean=" + mean + " std=" + Math.sqrt(var)
                    + " first5=" + java.util.Arrays.toString(java.util.Arrays.copyOf(a, 5)));
        }
    }
}
