package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.peft.*;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;

/** 06 — LoRA fine-tuning: manual adapter gradient descent + merge parity check. */
public class Example06_LoRA extends ExampleCommon {
    static Tensor lossOf(org.bytedeco.pytorch.nn.Module model, Tensor[] b) {
        Tensor logits = model.forward(b[0], b[2]);
        Tensor sl = logits.slice(1, new LongOptional(0), new LongOptional(logits.size(1) - 1), 1)
                .contiguous().to(ScalarType.Float);
        Tensor lbl = b[1].slice(1, new LongOptional(1), new LongOptional(b[1].size(1)), 1).contiguous();
        return torch.cross_entropy(sl.reshape(-1, sl.size(-1)), lbl.reshape(-1),
                new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions().ignore_index(-100));
    }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("06_lora", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bundle = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module model = bundle.model();
        model.train(true);

        LoraConfig cfg = new LoraConfig.Builder().r(8).alpha(16).dropout(0.0).bias("none")
                .targetModules("q_proj", "k_proj", "v_proj", "o_proj").build();
        PeftModel peft = PeftModel.getPeftModel(model, cfg);
        List<Tensor> params = new ArrayList<>();
        TensorVector all = model.parameters();
        for (long i = 0; i < all.size(); i++) {
            Tensor t = all.get(i);
            if (t != null && !t.isNull() && t.defined()) params.add(t);
        }
        TensorVector pvec = paramVector(params);
        Optimizer opt = adamW(params, 1e-4, 0.0);

        int nBatch = SFT_EXAMPLES.length;
        Tensor[][] batches = new Tensor[nBatch][];
        for (int i = 0; i < nBatch; i++) batches[i] = Example03_PostTraining.batch(tok, new int[]{i}, 1);

        double initLoss;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            initLoss = round6(lossOf(model, batches[0]).item_double());
        }
        res.put("init_loss", initLoss);
        res.put("trainable_params", peft.trainableParameterCount());

        List<Double> losses = new ArrayList<>();
        int step = 0;
        for (int epoch = 0; epoch < 3 && step < 3; epoch++) {
            for (int i = 0; i < nBatch && step < 3; i++) {
                zeroGrad(opt);
                Tensor loss = lossOf(model, batches[i]);
                loss.backward();
                clipGradNorm(pvec, 1.0);
                opt.step();
                losses.add(round6(loss.item_double()));
                step++;
            }
        }
        res.put("train_losses", losses);
        res.put("final_loss", losses.get(losses.size() - 1));

        model.train(false);
        int[] ids = tok.encodeFast(PROMPT, false).getIds();
        Tensor x = tensorInt(new long[]{1, ids.length}, ids, CUDA);
        Tensor loraLogits;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            loraLogits = model.forward(x).select(1, ids.length - 1).to(ScalarType.Float);
        }
        peft.mergeAndUnload();
        Tensor mergedLogits;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            mergedLogits = model.forward(x).select(1, ids.length - 1).to(ScalarType.Float);
        }
        double maxDiff = torch.max(torch.abs(loraLogits.sub(mergedLogits))).item_double();
        res.put("merge_max_abs_diff", round6(maxDiff));
        res.put("lora_top5", topK(loraLogits, 5));
        res.finish(resultPath("06_lora"));
        tok.close();
    }

    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }
}
