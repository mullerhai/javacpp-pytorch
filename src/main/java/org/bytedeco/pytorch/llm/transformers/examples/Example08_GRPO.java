package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.config.GRPOConfig;
import org.bytedeco.pytorch.llm.trl.trainer.GRPOTrainer;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;

/** 08 — GRPO: group-normalized advantages parity anchor + Java TRL GRPOTrainer. */
public class Example08_GRPO extends ExampleCommon {
    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("08_grpo", QWEN3);

        // Exact GRPO group advantage parity anchor: (r - mean) / (std_pop + 1e-4)
        Tensor raw = tensorFloat(new long[]{4}, new float[]{1f, 0f, 1f, 0f}, CPU);
        Tensor adv = raw.sub(raw.mean()).div(raw.std(false).add(new Scalar(1e-4)));
        List<Double> advList = new ArrayList<>();
        for (int i = 0; i < 4; i++) advList.add(round6(adv.get(i).item_double()));
        res.put("group_advantages", advList);

        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle b = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module model = b.model();
        org.bytedeco.pytorch.llm.peft.LoraConfig loraCfg =
                new org.bytedeco.pytorch.llm.peft.LoraConfig.Builder()
                        .r(8).loraAlpha(16).loraDropout(0.0)
                        .targetModules("q_proj", "v_proj").build();
        org.bytedeco.pytorch.llm.peft.PeftModel peft =
                org.bytedeco.pytorch.llm.peft.PeftModel.getPeftModel(model, loraCfg);
        List<Tensor> loraParams = new ArrayList<>();
        TensorVector pv = model.parameters();
        for (long i = 0; i < pv.size(); i++) {
            Tensor t = pv.get(i);
            if (t != null && !t.isNull() && t.defined() && t.requires_grad()) loraParams.add(t);
        }
        Optimizer opt = adamW(loraParams, 1e-5, 0.0);
        LlmForward fwd = (ids, mask) -> model.forward(ids, mask);
        GRPOConfig cfg = new GRPOConfig.Builder()
                .numGenerations(4).maxCompletionLength(16)
                .perDeviceTrainBatchSize(4).maxSteps(3).learningRate(1e-5)
                .beta(0.04).temperature(0.8).loggingSteps(1).seed(42).build();
        GRPOTrainer trainer = new GRPOTrainer(model, fwd, opt, cfg);
        trainer.train();

        // 4 completions in a group: two correct (+1), two wrong (0)
        String[][] prompts = {
            {"What is 2+2? Answer briefly.", "4", "4", "5", "5"},
            {"Capital of France? Answer briefly.", "Paris", "Paris", "London", "London"}
        };
        List<Double> losses = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            String[] row = prompts[s];
            int[] pIds = tok.encodeFast(row[0], false).getIds();
            long[] ids = new long[4 * 16], mask = new long[4 * 16];
            float[] respMask = new float[4 * 16];
            float[] rewards = new float[]{1f, 1f, 0f, 0f};
            int plen = Math.min(pIds.length, 12);
            for (int g = 0; g < 4; g++) {
                String comp = row[1 + g];
                int[] cIds = tok.encodeFast(comp, false).getIds();
                int n = Math.min(cIds.length, 16 - plen - 1);
                for (int k = 0; k < plen; k++) {
                    ids[g * 16 + k] = pIds[k]; mask[g * 16 + k] = 1;
                }
                for (int k = 0; k < n; k++) {
                    ids[g * 16 + plen + k] = cIds[k];
                    mask[g * 16 + plen + k] = 1;
                    respMask[g * 16 + plen + k] = 1;
                }
                ids[g * 16 + plen + n] = 151645L;
                mask[g * 16 + plen + n] = 1;
                respMask[g * 16 + plen + n] = 1;
            }
            Map<String, Tensor> batch = new LinkedHashMap<>();
            batch.put("input_ids", tensorLong(new long[]{4, 16}, ids, CUDA));
            batch.put("attention_mask", tensorLong(new long[]{4, 16}, mask, CUDA));
            batch.put("response_mask", tensorFloat(new long[]{4, 16}, respMask, CUDA));
            batch.put("rewards", tensorFloat(new long[]{4}, rewards, CUDA));
            losses.add(round6(trainer.computeLoss(batch).item_double()));
        }
        res.put("trl_grpo_losses", losses);
        res.put("global_step", 2);
        res.finish(resultPath("08_grpo"));
        tok.close();
    }
}
