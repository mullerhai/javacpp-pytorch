package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.tokenizers.Tokenizer;

/** 03 — Large-model post-training: completion-only masked SFT, AdamW + linear LR. */
public class Example03_PostTraining extends ExampleCommon {
    static final int SEQ = 96;

    static Tensor[] batch(Tokenizer tok, int[] rows, long bs) {
        long n = rows.length;
        long[] ids = new long[(int) (n * SEQ)];
        long[] labels = new long[(int) (n * SEQ)];
        long[] mask = new long[(int) (n * SEQ)];
        Arrays.fill(labels, -100);
        for (int r = 0; r < n; r++) {
            int[] p = tok.encodeFast(SFT_EXAMPLES[rows[r]][0], false).getIds();
            int[] c0 = tok.encodeFast(SFT_EXAMPLES[rows[r]][1], false).getIds();
            long eos = 151645L; // <|im_end|>
            int[] c = Arrays.copyOf(c0, c0.length + 1);
            c[c0.length] = (int) eos;
            int len = Math.min(SEQ, p.length + c.length);
            for (int j = 0; j < p.length && j < len; j++) ids[r * SEQ + j] = p[j];
            for (int j = 0; j < c.length && p.length + j < len; j++) {
                ids[r * SEQ + p.length + j] = c[j];
                labels[r * SEQ + p.length + j] = c[j];
            }
            for (int j = 0; j < len; j++) mask[r * SEQ + j] = 1;
        }
        return new Tensor[]{
            tensorLong(new long[]{bs, SEQ}, ids, CUDA),
            tensorLong(new long[]{bs, SEQ}, labels, CUDA),
            tensorLong(new long[]{bs, SEQ}, mask, CUDA)
        };
    }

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
        Metrics res = new Metrics("03_post_training", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle bundle = loadCausal(QWEN3);
        org.bytedeco.pytorch.nn.Module model = bundle.model();
        model.train(true);
        enableGrad(model, true);

        long bs = 1;
        int nBatch = (SFT_EXAMPLES.length + (int) bs - 1) / (int) bs;
        Tensor[][] batches = new Tensor[nBatch][];
        for (int bi = 0; bi < nBatch; bi++) {
            int[] rows = new int[(int) Math.min(bs, SFT_EXAMPLES.length - bi * bs)];
            for (int j = 0; j < rows.length; j++) rows[j] = bi * (int) bs + j;
            batches[bi] = batch(tok, rows, rows.length);
        }

        List<Tensor> params = trainableParams(model);
        TensorVector pvec = paramVector(params);
        Optimizer opt = adamW(params, 2e-5, 0.0);
        int steps = 3;

        double initLoss;
        try (AutoGradMode ng = new AutoGradMode(false)) {
            initLoss = round6(lossOf(model, batches[0]).item_double());
        }
        res.put("init_loss", initLoss);

        List<Double> losses = new ArrayList<>();
        int step = 0;
        for (int epoch = 0; epoch < 3 && step < steps; epoch++) {
            for (int bi = 0; bi < nBatch && step < steps; bi++) {
                zeroGrad(opt);
                Tensor loss = lossOf(model, batches[bi]);
                loss.backward();
                clipGradNorm(pvec, 1.0);
                setLr(opt, linearLr(2e-5, step, 1, steps));
                opt.step();
                losses.add(round6(loss.item_double()));
                step++;
            }
        }
        res.put("train_losses", losses);
        res.put("final_loss", losses.get(losses.size() - 1));
        res.finish(resultPath("03_post_training"));
        tok.close();
    }

    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }
}
