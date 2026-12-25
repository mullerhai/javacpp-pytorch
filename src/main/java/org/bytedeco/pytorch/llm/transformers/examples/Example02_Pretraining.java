package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.tokenizers.Tokenizer;

/** 02 — Large-model pretraining: packed causal LM loss + AdamW + cosine LR. */
public class Example02_Pretraining extends ExampleCommon {
    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("02_pretraining", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bundle = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module model = bundle.model();
        model.train(true);
        enableGrad(model, true);

        int[] corpus = tok.encodeFast(PRETRAIN_CORPUS, false).getIds();
        int seqLen = 64;
        int nChunks = (corpus.length - 1) / seqLen;
        int[] chunk = new int[seqLen];
        System.arraycopy(corpus, 0, chunk, 0, seqLen);
        Tensor x0 = tensorInt(new long[]{1, seqLen}, chunk, CUDA);

        List<Tensor> params = trainableParams(model);
        TensorVector pvec = paramVector(params);
        Optimizer opt = adamW(params, 5e-5, 0.01);
        int steps = 3;

        double initLoss;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            Tensor lg = model.forward(x0);
            Tensor last = lg.select(1, lg.size(1) - 1).reshape(-1);
            System.out.println("X0=" + java.util.Arrays.toString(chunk) + " LAST_TOP=" + java.util.Arrays.toString(topK(last, 5))
                    + " VALS=" + java.util.Arrays.toString(topKValues(last, 5)));
        }
        try (AutoGradMode noGrad = new AutoGradMode(false)) {
            Tensor logits = model.forward(x0);
            Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(logits.size(1) - 1), 1)
                    .contiguous().reshape(-1, logits.size(2)).to(ScalarType.Float);
            Tensor shiftLabels = x0.slice(1, new LongOptional(1), new LongOptional(x0.size(1)), 1)
                    .contiguous().reshape(-1);
            initLoss = round6(torch.cross_entropy(shiftLogits, shiftLabels,
                    new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions()).item_double());
        }
        res.put("init_loss", initLoss);

        java.util.List<Double> losses = new ArrayList<>();
        int step = 0;
        for (int epoch = 0; epoch < 3 && step < steps; epoch++) {
            for (int i = 0; i < nChunks && step < steps; i++) {
                System.arraycopy(corpus, i * seqLen, chunk, 0, seqLen);
                Tensor x = tensorInt(new long[]{1, seqLen}, chunk, CUDA);
                zeroGrad(opt);
                Tensor logits = model.forward(x);
                Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(logits.size(1) - 1), 1)
                        .contiguous().reshape(-1, logits.size(2)).to(ScalarType.Float);
                Tensor shiftLabels = x.slice(1, new LongOptional(1), new LongOptional(x.size(1)), 1)
                        .contiguous().reshape(-1);
                Tensor loss = torch.cross_entropy(shiftLogits, shiftLabels,
                        new org.bytedeco.pytorch.nn.options.CrossEntropyLossOptions());
                loss.backward();
                clipGradNorm(pvec, 1.0);
                setLr(opt, cosineLr(5e-5, step, 1, steps));
                opt.step();
                losses.add(round6(loss.item_double()));
                step++;
            }
        }
        res.put("train_losses", losses);
        res.put("final_loss", losses.get(losses.size() - 1));
        res.put("loss_delta", round6((Double) losses.get(losses.size() - 1) - initLoss));
        res.put("optimizer_steps", step);
        res.finish(resultPath("02_pretraining"));
        tok.close();
    }

    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }
}
