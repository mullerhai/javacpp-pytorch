package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import java.util.*;

/** Mirror of TRL 0.11 PPOTrainer (subset sufficient for single-step parity benches). */
public final class PPOTrainer {

    public static final class Config {
        public double lr = 1e-5;
        public int batchSize = 8;
        public int miniBatchSize = 2;
        public int forwardBatchSize = 8;
        public int ppoEpochs = 4;
        public double gamma = 1.0;
        public double lam = 0.95;
        public double cliprange = 0.2;
        public double cliprangeValue = 0.2;
        public double vfCoef = 0.1;
        public double initKlCoef = 0.2;
        public double target = 6.0;
        public double horizon = 10000.0;
        public double gammaParams = 0.99;
        public double eps = 1e-5;
        public boolean whitenRewards = true;
        public String adaptiveKl = "fixed";
        public boolean logWithMlflow = false;
        public int steps = -1;
        public boolean removeUnusedColumns = true;
        public int gradientAccumulationSteps = 1;
        public long seed = 42;
    }

    public static final class PPOBatch {
        public Tensor inputIds;
        public Tensor attentionMask;
        public Tensor labels;
        public List<String> queries;
        public List<String> responses;
        public Tensor rewards;      // [B] or [B,T]
        public Tensor values;
        public Tensor oldLogProbs;
        public Tensor advantages;
        public Tensor returns;
    }

    public static final class StepStats {
        public double meanReward, meanKl, meanEntropy, meanLoss, meanLossPolicy, meanLossValue;
        public double advantagesMean, returnsMean, returnsVar, vpredMean, vpredVar, valError, varExplained;
        public double klDist = 0.0, klCoef;
        public long queriesLenMean = 0, responsesLenMean = 0;
        public Map<String,Object> toMap() {
            Map<String,Object> m = new LinkedHashMap<>();
            m.put("objective/kl", Common2.r6(meanKl));
            m.put("objective/kl_dist", Common2.r6(klDist));
            m.put("objective/kl_coef", Common2.r6(klCoef));
            m.put("objective/entropy", Common2.r6(meanEntropy));
            m.put("ppo/mean_non_score_reward", Common2.r6(meanReward));
            m.put("ppo/mean_scores", Common2.r6(meanReward));
            m.put("ppo/loss/policy", Common2.r6(meanLossPolicy));
            m.put("ppo/loss/value", Common2.r6(meanLossValue));
            m.put("ppo/loss/total", Common2.r6(meanLoss));
            m.put("ppo/policy/entropy", Common2.r6(meanEntropy));
            m.put("ppo/policy/approxkl", Common2.r6(meanKl));
            m.put("ppo/policy/policykl", Common2.r6(meanKl));
            m.put("ppo/policy/clipfrac", 0.0);
            m.put("ppo/policy/advantages_mean", Common2.r6(advantagesMean));
            m.put("ppo/returns/mean", Common2.r6(returnsMean));
            m.put("ppo/returns/var", Common2.r6(returnsVar));
            m.put("ppo/val/vpred", Common2.r6(vpredMean));
            m.put("ppo/val/error", Common2.r6(valError));
            m.put("ppo/val/clipfrac", 0.0);
            m.put("ppo/val/mean", Common2.r6(vpredMean));
            m.put("ppo/val/var", Common2.r6(vpredVar));
            m.put("ppo/val/var_explained", Common2.r6(varExplained));
            m.put("tokens/queries_len_mean", (double)queriesLenMean);
            m.put("tokens/responses_len_mean", (double)responsesLenMean);
            return m;
        }
    }
    static final class Common2 { static double r6(double v){ return Math.round(v*1e6)/1e6; } }

    private final Config cfg;
    private final AutoModelForCausalLMWithValueHead model;
    private final AutoModelForCausalLMWithValueHead refModel;
    private final AdamW optimizer;
    private final PPOCore core = new PPOCore();
    private FixedKLController fixedKl;
    private AdaptiveKLController adaptiveKl;

    public PPOTrainer(Config cfg, AutoModelForCausalLMWithValueHead model,
                      AutoModelForCausalLMWithValueHead refModel, Object tokenizer) {
        this.cfg = cfg; this.model = model; this.refModel = refModel;
        this.optimizer = new AdamW(model.parameters(), new AdamWOptions(cfg.lr));
        if ("adaptive".equals(cfg.adaptiveKl)) adaptiveKl = new AdaptiveKLController(cfg.initKlCoef, cfg.target, cfg.horizon);
        else fixedKl = new FixedKLController(cfg.initKlCoef);
    }
    public PPOTrainer(Config cfg, AutoModelForCausalLMWithValueHead model, Object tokenizer) {
        this(cfg, model, null, tokenizer);
    }

    public AutoModelForCausalLMWithValueHead model() { return model; }
    public AutoModelForCausalLMWithValueHead refModel() { return refModel; }
    public boolean hasRefModel() { return refModel != null; }
    public Config config() { return cfg; }
    public AdamW optimizer() { return optimizer; }
    public double klCoef() { return adaptiveKl != null ? adaptiveKl.value : fixedKl.value; }

    /** One PPO optimisation step on a pre-built rollout batch. */
    public StepStats step(PPOBatch batch) {
        StepStats stats = new StepStats();
        stats.klCoef = klCoef();
        Tensor ids = batch.inputIds.dim()==1 ? batch.inputIds.unsqueeze(0) : batch.inputIds;
        long B = ids.size(0), T = ids.size(1);
        if (batch.queries != null) stats.queriesLenMean = batch.queries.size();
        if (batch.responses != null) stats.responsesLenMean = batch.responses.get(0).length();

        // Old log-probs / values from current policy (detached) if absent
        Tensor oldLogProbs = batch.oldLogProbs;
        if (oldLogProbs == null) {
            try (NoGradGuard g = new NoGradGuard()) {
                Tensor logits0 = model.logits(ids);
                oldLogProbs = core.computeTokenLogProbs(logits0, ids).detach().clone();
            }
        }
        // Token rewards: [B] -> last position; [B,T] -> shifted [B,T-1]
        Tensor tokenRewards;
        Tensor rewards = batch.rewards;
        if (rewards != null && rewards.dim()==2) tokenRewards = rewards.slice(1, new LongOptional(1), new LongOptional(T), 1).contiguous().to(torch.ScalarType.Float);
        else if (rewards != null && rewards.dim()==1) {
            tokenRewards = torch.zeros(new long[]{B, T-1}, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Float)).device(new DeviceOptional(ids.device()))).to(torch.ScalarType.Float);
            // put reward at last position via index_put-like select fill
            Tensor last = tokenRewards.select(1,(int)(T-2));
            last.copy_(rewards.to(torch.ScalarType.Float));
        } else {
            tokenRewards = torch.zeros(new long[]{B,T-1}, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Float)).device(new DeviceOptional(ids.device())));
        }
        // KL vs ref (approx k1 on shifted logprobs), subtracted with coef
        Tensor klTensor = torch.zeros(new long[]{B,T-1}, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Float)).device(new DeviceOptional(ids.device())));
        if (refModel != null) {
            try (NoGradGuard g = new NoGradGuard()) {
                Tensor refLogits = refModel.logits(ids);
                Tensor refLogProbs = core.computeTokenLogProbs(refLogits, ids);
                klTensor = oldLogProbs.sub(refLogProbs);
                stats.meanKl = klTensor.mean().item().toDouble();
            }
        }
        stats.klDist = stats.klCoef;
        if (adaptiveKl != null) adaptiveKl.update(stats.meanKl, 1);

        // GAE (gamma=1, lam): advantages for shifted positions, values at positions 0..T-2
        Tensor advantages, returns;
        try (NoGradGuard g = new NoGradGuard()) {
            Map<String,Tensor> out0 = model.forward(ids);
            Tensor valuesFull = out0.get("value").to(torch.ScalarType.Float); // [B,T]
            Tensor vShift = valuesFull.slice(1, new LongOptional(0), new LongOptional(T-1), 1).contiguous();
            Tensor vNext = valuesFull.slice(1, new LongOptional(1), new LongOptional(T), 1).contiguous();
            // rewards for state t (logits t predicts token t+1): use tokenRewards at t
            Tensor effReward = tokenRewards.sub(klTensor.mul(new Scalar(stats.klCoef)));
            double gamma = cfg.gamma, lam = cfg.lam;
            // delta = r + gamma * V_{t+1} - V_t ; advantage backward recursion via loop over T (small T in benches)
            advantages = torch.zeros_like(vShift);
            Tensor advNext = torch.zeros(new long[]{B}, new TensorOptions().dtype(new ScalarTypeOptional(torch.ScalarType.Float)).device(new DeviceOptional(ids.device())));
            for (long t = T-2; t >= 0; t--) {
                Tensor delta = effReward.select(1,(int)t).add(vNext.select(1,(int)t).mul(new Scalar(gamma))).sub(vShift.select(1,(int)t));
                Tensor adv = delta.add(advNext.mul(new Scalar(gamma*lam)));
                advantages.select(1,(int)t).copy_(adv);
                advNext = adv;
            }
            returns = advantages.add(vShift);
            stats.advantagesMean = advantages.mean().item().toDouble();
            stats.returnsMean = returns.mean().item().toDouble();
            stats.returnsVar = returns.var().item().toDouble();
            stats.vpredMean = vShift.mean().item().toDouble();
            stats.vpredVar = vShift.var().item().toDouble();
            Tensor err = vShift.sub(returns);
            stats.valError = err.abs().mean().item().toDouble();
            double varRet = stats.returnsVar;
            stats.varExplained = varRet > 1e-12 ? 1.0 - err.pow(new Scalar(2.0)).mean().item().toDouble()/varRet : 0.0;
        }

        // Optimise ppo_epochs times
        double lastPolicy=0, lastValue=0, lastTotal=0, lastEntropy=0;
        for (int epoch=0; epoch<cfg.ppoEpochs; epoch++) {
            optimizer.zero_grad();
            Map<String,Tensor> out = model.forward(ids);
            Tensor logits = out.get("logits");
            Tensor valuesFull = out.get("value").to(torch.ScalarType.Float);
            Tensor valuesShift = valuesFull.slice(1, new LongOptional(0), new LongOptional(T-1), 1).contiguous();
            Tensor policyLoss = core.policyLossTensor(logits, ids, oldLogProbs, advantages, cfg);
            Tensor valueLoss = core.valueLossTensor(valuesShift, returns, cfg);
            Tensor entropy = PPOCore.entropy(logits.slice(1, new LongOptional(0), new LongOptional(T-1), 1).contiguous()).mean();
            Tensor total = policyLoss.add(valueLoss.mul(new Scalar(cfg.vfCoef)));
            lastPolicy = policyLoss.item().toDouble();
            lastValue = valueLoss.item().toDouble();
            lastTotal = total.item().toDouble();
            lastEntropy = entropy.item().toDouble();
            total.backward();
            optimizer.step();
        }
        stats.meanLossPolicy = lastPolicy; stats.meanLossValue = lastValue; stats.meanLoss = lastTotal; stats.meanEntropy = lastEntropy;
        if (rewards != null && rewards.dim()>=1) stats.meanReward = rewards.to(torch.ScalarType.Float).mean().item().toDouble();
        return stats;
    }

    public PPOCore core() { return core; }
}
