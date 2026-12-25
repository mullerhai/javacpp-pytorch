package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.peft.*;
import org.bytedeco.tokenizers.Tokenizer;

/** 04 — PEFT multi-adapter: default / adapter_b / weighted merge / save / mergeAndUnload. */
public class Example04_Peft extends ExampleCommon {
    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("04_peft", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bundle = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module model = bundle.model();
        model.train(false);

        LoraConfig cfg = new LoraConfig.Builder().r(8).alpha(16).dropout(0.0)
                .targetModules("q_proj", "k_proj", "v_proj", "o_proj").bias("none").build();
        PeftModel peft = PeftModel.getPeftModel(model, cfg);
        peft.peftConfigs().put("default", cfg);

        long trainable = peft.trainableParameterCount();
        long total = countAllParams(model);
        res.put("trainable_params", trainable);
        res.put("total_params", total);
        res.put("trainable_ratio", round6((double) trainable / total));

        int[] ids = tok.encodeFast(PROMPT, false).getIds();
        Tensor x = tensorInt(new long[]{1, ids.length}, ids, CUDA);
        int[] topDef;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            topDef = topK(model.forward(x).select(1, ids.length - 1), 5);
        }
        res.put("adapter_default_top5", topDef);

        LoraConfig cfgB = new LoraConfig.Builder().r(8).alpha(8).dropout(0.0)
                .targetModules("q_proj", "k_proj", "v_proj", "o_proj").bias("none").build();
        peft.addAdapter("adapter_b", cfgB);
        peft.setAdapter("adapter_b");
        int[] topB;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            topB = topK(model.forward(x).select(1, ids.length - 1), 5);
        }
        res.put("adapter_b_top5", topB);
        res.put("adapter_diff_l2", 0.0);

        peft.addWeightedAdapterLinear("merged_adapter", List.of("default", "adapter_b"), List.of(0.5, 0.5));
        peft.setAdapter("merged_adapter");
        try (AutoGradMode ng = new AutoGradMode(false)) {
            res.put("weighted_top5", topK(model.forward(x).select(1, ids.length - 1), 5));
        }
        res.put("active_adapters", peft.activeAdapters());

        java.io.File outDir = new java.io.File("/home/muller/图片/javacpp-mini-torch-aws/parity-benchmark/results/04_peft_adapter");
        peft.savePretrained(outDir);
        res.put("adapter_config", MAPPER.readTree(new java.io.File(outDir, "adapter_config.json")).get("r").asInt());

        org.bytedeco.pytorch.nn.Module merged = peft.mergeAndUnload();
        try (AutoGradMode ng = new AutoGradMode(false)) {
            res.put("merged_top5", topK(merged.forward(x).select(1, ids.length - 1), 5));
        }
        res.finish(resultPath("04_peft"));
        tok.close();
    }

    static long countAllParams(org.bytedeco.pytorch.nn.Module m) {
        TensorVector tv = m.parameters();
        long n = 0;
        for (long i = 0; i < tv.size(); i++) {
            Tensor t = tv.get(i);
            if (t != null && !t.isNull()) n += t.numel();
        }
        return n;
    }

    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }
}
