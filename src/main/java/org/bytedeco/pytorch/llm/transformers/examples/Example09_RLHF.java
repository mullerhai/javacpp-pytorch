package org.bytedeco.pytorch.llm.transformers.examples;

import java.util.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.trl.config.RewardConfig;
import org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.options.LinearOptions;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.optim.Optimizer;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.tokenizers.Tokenizer;

/** 09 — RLHF: reward-model head over causal backbone + Bradley-Terry alignment. */
public class Example09_RLHF extends ExampleCommon {
    static double round6(double v) { return Math.round(v * 1e6) / 1e6; }

    /** Reward head: h = backbone.model(input_ids)[:, -1, :]; score = Linear(h). */
    static final class RewardHead extends Module {
        private final Module backbone;
        private final LinearImpl score;

        RewardHead(Module backbone, long hidden) {
            this.backbone = register_module("backbone", backbone);
            this.score = register_module("score", new LinearImpl(new LinearOptions(hidden, 1).bias(false)));
            this.score.to(CUDA, org.bytedeco.pytorch.global.torch.ScalarType.BFloat16, false);
        }

        public Tensor forward(Tensor inputIds) {
            Tensor h = backbone instanceof org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM q3
                ? q3.model.forward(inputIds).slice(1, new LongOptional(-1), new LongOptional(Long.MAX_VALUE), 1).squeeze(1)
                : backbone.forward(inputIds).slice(1, new LongOptional(-1), new LongOptional(Long.MAX_VALUE), 1).squeeze(1);
            return score.forward(h.to(score.weight().scalar_type())).squeeze(-1).to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        }
    }

    static Tensor encode(Tokenizer tok, String text, Device dev) {
        int[] ids = tok.encodeFast(text, false).getIds();
        int n = Math.min(ids.length, 63);
        long[] arr = new long[n + 1];
        for (int i = 0; i < n; i++) arr[i] = ids[i];
        arr[n] = 151645L;
        return tensorLong(new long[]{1, n + 1}, arr, dev);
    }

    public static void main(String[] args) throws Exception {
        seed(42);
        Metrics res = new Metrics("09_rlhf", QWEN3);
        Tokenizer tok = nativeTokenizer(QWEN3);
        AutoModelForCausalLM.Bundle b = loadCausal(QWEN3);
        Module backbone = b.model();
        TensorVector bp = backbone.parameters();
        for (long i = 0; i < bp.size(); i++) {
            Tensor t = bp.get(i);
            if (t != null && !t.isNull() && t.defined()) t.requires_grad_(false);
        }

        RewardHead reward = new RewardHead(backbone, 1024);
        reward.train(true);
        List<Tensor> params = new ArrayList<>();
        TensorVector pv = reward.parameters();
        for (long i = 0; i < pv.size(); i++) {
            Tensor t = pv.get(i);
            if (t != null && !t.isNull() && t.defined() && t.requires_grad()) params.add(t);
        }
        Optimizer opt = adamW(params, 1e-4, 0.0);

        List<List<Double>> initScores = new ArrayList<>();
        for (int s = 0; s < 2; s++) {
            String[] e = PREFERENCE_PAIRS[s];
            Tensor c = encode(tok, e[0] + e[1], CUDA);
            Tensor r = encode(tok, e[0] + e[2], CUDA);
            initScores.add(Arrays.asList(round6(reward.forward(c).item_double()),
                    round6(reward.forward(r).item_double())));
        }
        res.put("initial_reward_scores", initScores);

        List<Double> losses = new ArrayList<>();
        for (int s = 0; s < 3; s++) {
            String[] e = PREFERENCE_PAIRS[s % PREFERENCE_PAIRS.length];
            Tensor c = encode(tok, e[0] + e[1], CUDA);
            Tensor r = encode(tok, e[0] + e[2], CUDA);
            opt.zero_grad();
            Tensor sc = reward.forward(c);
            Tensor sr = reward.forward(r);
            Tensor loss = torch.logsigmoid(sc.sub(sr)).neg();
            loss.backward();
            clipGradNorm(reward.parameters(), 1.0);
            opt.step();
            losses.add(round6(loss.item_double()));
        }
        res.put("reward_losses", losses);

        RewardConfig rcfg = new RewardConfig.Builder().maxLength(64)
                .perDeviceTrainBatchSize(1).maxSteps(1).learningRate(1e-5)
                .loggingSteps(1).seed(42).build();
        res.put("reward_config_max_length", rcfg.maxLength());
        res.finish(resultPath("09_rlhf"));
        tok.close();
    }
}
