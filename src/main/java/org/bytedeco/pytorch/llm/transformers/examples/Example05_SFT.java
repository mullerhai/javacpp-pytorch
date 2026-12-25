package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.peft.*;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.config.SFTConfig;
import org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer;
import org.bytedeco.tokenizers.Tokenizer;

/** 05 — SFT with Java TRL SFTTrainer + SFTConfig + LoRA adapter. */
public class Example05_SFT extends ExampleCommon {
    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("05_sft", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bundle = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module model = bundle.model();

        LoraConfig lora = new LoraConfig.Builder().r(8).alpha(16).dropout(0.0)
                .targetModules("q_proj", "k_proj", "v_proj", "o_proj").build();
        PeftModel peft = PeftModel.getPeftModel(model, lora);
        long trainable = peft.trainableParameterCount();

        SFTConfig cfg = new SFTConfig.Builder()
                .perDeviceTrainBatchSize(1).maxSteps(3).learningRate(2e-4)
                .loggingSteps(1).maxLength(96).completionOnlyLoss(true)
                .bf16(true).maxGradNorm(1.0).warmupSteps(0)
                .lrSchedulerType("linear").seed(42).build();

        LlmForward fwd = (ids, mask) -> model.forward(ids);
        Optimizer opt = adamW(loraParams(model), 2e-4, 0.0);
        SFTTrainer trainer = new SFTTrainer(model, peft, lora, fwd, lora, null, opt, cfg);
        trainer.setTrainBatchSupplier(() -> null);
        trainer.trainingMode();

        int[] rows = new int[]{0, 1, 2};
        List<Double> losses = new ArrayList<>();
        for (int r : rows) {
            Tensor[] b = Example03_PostTraining.batch(tok, new int[]{r}, 1);
            Map<String, Tensor> batch = new LinkedHashMap<>();
            batch.put("input_ids", b[0]);
            batch.put("labels", b[1]);
            batch.put("attention_mask", b[2]);
            double loss = trainer.trainingStep(batch);
            losses.add(round6(loss));
        }
        res.put("logged_losses", losses);
        res.put("final_loss", losses.get(losses.size() - 1));
        res.put("global_step", trainer.globalStep());
        res.put("num_trainable_params", trainable);
        res.finish(resultPath("05_sft"));
        tok.close();
    }

    static List<Tensor> loraParams(org.bytedeco.pytorch.nn.Module m) {
        List<Tensor> out = new ArrayList<>();
        TensorVector tv = m.parameters();
        for (long i = 0; i < tv.size(); i++) {
            Tensor t = tv.get(i);
            if (t != null && !t.isNull() && t.defined() && t.requires_grad()) out.add(t);
        }
        return out;
    }

    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }
}
