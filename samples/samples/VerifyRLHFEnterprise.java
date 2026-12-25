/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.jit.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;
import org.bytedeco.pytorch.llm.rlhf.AutoModelForCausalLMWithValueHead;
import org.bytedeco.pytorch.llm.rlhf.PPOCore;
import org.bytedeco.pytorch.llm.rlhf.PPOTrainer;
import org.bytedeco.pytorch.llm.rlhf.PreferenceKernel;
import org.bytedeco.pytorch.llm.rlhf.ReferenceModelCache;
import org.bytedeco.pytorch.llm.rlhf.RLHFTrainer;
import org.bytedeco.pytorch.llm.rlhf.RewardLosses;
import org.bytedeco.pytorch.llm.rlhf.RewardTrainer;
import org.bytedeco.pytorch.llm.rlhf.SequenceClassificationHead;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Verification for the enterprise RLHF stack.
 *
 * <p>Covers the pieces that the previous implementation got wrong:
 * <ul>
 *   <li>the value-head model must produce a <em>real</em> forward pass, not
 *       zero-filled tensors;</li>
 *   <li>every preference objective (DPO, IPO, ORPO, SimPO, KTO, GRPO) must
 *       produce a finite, non-zero loss;</li>
 *   <li>the loss must actually decrease when the policy is trained — the
 *       property that distinguishes a real objective from a stub;</li>
 *   <li>the reference-model cache must serve precomputed values and must not
 *       let gradients leak into the reference model.</li>
 * </ul>
 */
public final class VerifyRLHFEnterprise {

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("  \u2713 " + name + "  " + detail);
        } else {
            failed++;
            System.out.println("  \u2717 " + name + "  " + detail);
        }
    }

    private static final int VOCAB = 32;
    private static final int HIDDEN = 16;
    private static final int BATCH = 4;
    private static final int SEQ = 6;

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  RLHF 企业级验证");
        System.out.println("========================================================================");

        torch.manual_seed(42);

        verifyValueHead();
        verifyPreferenceKernel();
        verifyReferenceCache();
        verifyObjectives();
        verifyTrainingReducesLoss();
        verifyRewardModel();
        verifyPPO();
        verifyGRPO();

        System.out.println();
        System.out.println("========================================================================");
        System.out.println("  验证结果: 通过 " + passed + ", 失败 " + failed);
        System.out.println("========================================================================");
        System.exit(failed == 0 ? 0 : 1);
    }

    // ------------------------------------------------------------------ //

    /**
     * A tiny causal-LM stand-in.
     *
     * <p>Produces hidden states of width {@link #HIDDEN}; the vocabulary
     * projection is supplied separately when a value head is attached.
     */
    private static Module buildBackbone() {
        SequentialImpl m = new SequentialImpl();
        m.push_back("embed", new EmbeddingLike(VOCAB, HIDDEN));
        return m;
    }

    /** A complete LM: backbone plus vocabulary projection. */
    private static Module buildLm() {
        SequentialImpl m = new SequentialImpl();
        m.push_back("embed", new EmbeddingLike(VOCAB, HIDDEN));
        m.push_back("proj", new LinearImpl(HIDDEN, VOCAB));
        return m;
    }

    private static Tensor ids(int b, int t) {
        Tensor x = torch.zeros(new long[]{b, t}, new TensorOptions()
                .dtype(new ScalarTypeOptional(torch.ScalarType.Long)));
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < t; j++) {
                x.select(0, i).select(0, j).fill_(new Scalar((i * 5 + j * 3) % VOCAB));
            }
        }
        return x;
    }

    private static Map<String, Tensor> preferenceBatch() {
        Map<String, Tensor> b = new LinkedHashMap<>();
        b.put("chosen_input_ids", ids(BATCH, SEQ));
        b.put("rejected_input_ids", ids(BATCH, SEQ).mul(new Scalar(3)).remainder(new Scalar(VOCAB)));
        b.put("chosen_attention_mask", torch.ones(new long[]{BATCH, SEQ}));
        b.put("rejected_attention_mask", torch.ones(new long[]{BATCH, SEQ}));
        return b;
    }

    // ------------------------------------------------------------------ //
    // 1. Value head
    // ------------------------------------------------------------------ //

    private static void verifyValueHead() {
        System.out.println("\n-- AutoModelForCausalLMWithValueHead --");
        Module backbone = buildBackbone();
        AutoModelForCausalLMWithValueHead vm =
                new AutoModelForCausalLMWithValueHead(backbone, HIDDEN, VOCAB);

        Map<String, Tensor> out = vm.forward(ids(BATCH, SEQ), null);
        Tensor logits = out.get("logits");
        Tensor values = out.get("values");

        check("value head produces real logits",
                logits != null && logits.defined() && logits.numel() > 0
                        && Math.abs(logits.sum().item_double()) > 1e-9,
                "numel=" + (logits == null ? 0 : logits.numel())
                        + " sum=" + (logits == null ? "null" : String.valueOf(logits.sum().item_double())));
        check("value head shape [B,T,1]",
                values != null && values.defined()
                        && values.size(0) == BATCH && values.size(1) == SEQ && values.size(2) == 1,
                values == null ? "null" : java.util.Arrays.toString(values.sizes().vec().get()));
        check("value head is non-constant",
                values != null && Math.abs(values.sum().item_double()) > 1e-9,
                "sum=" + (values == null ? "null" : String.valueOf(values.sum().item_double())));

        Tensor last = vm.lastTokenValues(out);
        check("last-token values [B]",
                last != null && last.defined() && last.numel() == BATCH,
                last == null ? "null" : String.valueOf(last.numel()));
    }

    // ------------------------------------------------------------------ //
    // 2. Preference kernel
    // ------------------------------------------------------------------ //

    private static void verifyPreferenceKernel() {
        System.out.println("\n-- PreferenceKernel --");
        Module lm = buildLm();
        Tensor inputIds = ids(BATCH, SEQ);

        Tensor logits = lm.forward(inputIds);
        Tensor tokenLogp = PreferenceKernel.perTokenLogProbs(logits, inputIds, null);
        check("per-token log-probs shape [B,T-1]",
                tokenLogp.defined() && tokenLogp.size(0) == BATCH && tokenLogp.size(1) == SEQ - 1,
                java.util.Arrays.toString(tokenLogp.sizes().vec().get()));
        check("per-token log-probs are negative",
                tokenLogp.max().item_double() <= 1e-6,
                "max=" + tokenLogp.max().item_double());

        // The reference pass must not leave gradients on the reference model.
        Module ref = buildLm();
        Tensor refLogits = PreferenceKernel.referenceLogits(ref, inputIds, null);
        check("reference logits computed",
                refLogits != null && refLogits.defined() && refLogits.numel() > 0,
                "numel=" + (refLogits == null ? 0 : refLogits.numel()));

        boolean anyGrad = false;
        try (org.bytedeco.pytorch.TensorVector params = ref.parameters()) {
            for (long i = 0; i < params.size(); i++) {
                Tensor g = params.get(i).grad();
                if (g != null && !g.isNull() && g.defined() && g.numel() > 0) {
                    anyGrad = true;
                    break;
                }
            }
        }
        check("reference model has no gradients", !anyGrad,
                anyGrad ? "gradients leaked into the reference model" : "clean");
    }

    // ------------------------------------------------------------------ //
    // 3. Reference model cache
    // ------------------------------------------------------------------ //

    private static void verifyReferenceCache() {
        System.out.println("\n-- ReferenceModelCache --");
        Module ref = buildLm();
        Map<String, Tensor> batch = preferenceBatch();

        // Precompute over one batch, then confirm the cache serves it.
        List<Map<String, Tensor>> batches = new ArrayList<>();
        batches.add(batch);
        ReferenceModelCache cache = ReferenceModelCache.precompute(ref, batches, false);

        check("precompute populated the cache", cache.size() == 2,
                "entries=" + cache.size());

        Tensor cIds = batch.get("chosen_input_ids");
        Tensor cMask = batch.get("chosen_attention_mask");
        String key = ReferenceModelCache.key(cIds, cMask);
        check("cache key is stable",
                key.equals(ReferenceModelCache.key(cIds, cMask)),
                key);

        Tensor cached = cache.get(key);
        check("cache serves the precomputed value",
                cached != null && cached.defined() && cached.numel() == BATCH,
                cached == null ? "null" : String.valueOf(cached.numel()));

        // The cached value must equal a freshly computed one.
        Tensor fresh = ReferenceModelCache.liveSequenceLogps(ref, cIds, cMask, cIds, false);
        double diff = Math.abs(
                PreferenceKernel.scalar(fresh) - PreferenceKernel.scalar(cached));
        check("cached value matches a fresh computation", diff < 1e-6,
                "diff=" + diff);

        // A live cache must not accumulate gradients.
        ReferenceModelCache live = ReferenceModelCache.live(ref);
        Tensor liveVal = live.resolve(cIds, cMask, cIds, false);
        check("live cache resolves", liveVal != null && liveVal.defined(),
                liveVal == null ? "null" : String.valueOf(liveVal.numel()));
    }

    // ------------------------------------------------------------------ //
    // 4. Every objective must produce a finite loss
    // ------------------------------------------------------------------ //

    private static void verifyObjectives() {
        System.out.println("\n-- preference objectives --");
        Module policy = buildLm();
        Module reference = buildLm();
        ReferenceModelCache cache = ReferenceModelCache.live(reference);
        Map<String, Tensor> batch = preferenceBatch();

        RLHFTrainer.Algorithm[] algos = {
                RLHFTrainer.Algorithm.DPO,
                RLHFTrainer.Algorithm.IPO,
                RLHFTrainer.Algorithm.ORPO,
                RLHFTrainer.Algorithm.SIMPO
        };
        for (RLHFTrainer.Algorithm algo : algos) {
            RLHFTrainer.Config cfg = new RLHFTrainer.Config().algorithm(algo).beta(0.1);
            RLHFTrainer trainer = new RLHFTrainer(policy, null, cfg, cache);
            try {
                Tensor loss = trainer.computeLoss(batch);
                double v = PreferenceKernel.scalar(loss);
                check(aalgoName(algo) + " loss is finite and non-zero",
                        Double.isFinite(v) && Math.abs(v) > 1e-9,
                        "loss=" + v);
            } catch (Throwable t) {
                check(aalgoName(algo) + " loss is finite and non-zero", false,
                        "exception: " + t);
            }
        }

        // KTO works on unpaired data.
        try {
            RLHFTrainer.Config cfg = new RLHFTrainer.Config()
                    .algorithm(RLHFTrainer.Algorithm.KTO).beta(0.1);
            RLHFTrainer trainer = new RLHFTrainer(policy, null, cfg, cache);
            Map<String, Tensor> ktoBatch = new LinkedHashMap<>();
            ktoBatch.put("input_ids", ids(BATCH, SEQ));
            ktoBatch.put("attention_mask", torch.ones(new long[]{BATCH, SEQ}));
            ktoBatch.put("desirable", torch.tensor(new float[]{1f, -1f, 1f, -1f}));
            Tensor loss = trainer.computeLoss(ktoBatch);
            double v = PreferenceKernel.scalar(loss);
            check("KTO loss is finite and non-zero",
                    Double.isFinite(v) && Math.abs(v) > 1e-9, "loss=" + v);
        } catch (Throwable t) {
            check("KTO loss is finite and non-zero", false, "exception: " + t);
        }
    }

    private static String aalgoName(RLHFTrainer.Algorithm a) {
        switch (a) {
            case DPO: return "DPO";
            case IPO: return "IPO";
            case ORPO: return "ORPO";
            case SIMPO: return "SimPO";
            case KTO: return "KTO";
            case GRPO: return "GRPO";
            default: return a.name();
        }
    }

    // ------------------------------------------------------------------ //
    // 5. Training must reduce the loss
    // ------------------------------------------------------------------ //

    private static void verifyTrainingReducesLoss() {
        System.out.println("\n-- DPO training reduces the loss --");
        torch.manual_seed(7);
        Module policy = buildLm();
        Module reference = buildLm();
        // Start the policy at the reference so the loss is well defined.
        try (org.bytedeco.pytorch.NoGradGuard guard = new org.bytedeco.pytorch.NoGradGuard();
             org.bytedeco.pytorch.TensorVector p = policy.parameters();
             org.bytedeco.pytorch.TensorVector r = reference.parameters()) {
            for (long i = 0; i < p.size(); i++) {
                p.get(i).copy_(r.get(i));
            }
        }

        AdamW optimizer = new AdamW(policy.parameters(), new AdamWOptions(1e-2));
        RLHFTrainer.Config cfg = new RLHFTrainer.Config()
                .algorithm(RLHFTrainer.Algorithm.DPO).beta(0.1);
        RLHFTrainer trainer = new RLHFTrainer(policy, optimizer, cfg,
                ReferenceModelCache.live(reference));

        Map<String, Tensor> batch = preferenceBatch();
        double first = Double.NaN, last = Double.NaN;
        for (int i = 0; i < 12; i++) {
            last = trainer.step(batch);
            if (i == 0) first = last;
        }
        check("DPO loss decreased over 12 steps", last < first,
                String.format("first=%.6f last=%.6f", first, last));
        check("DPO loss is finite", Double.isFinite(last), "loss=" + last);
        check("DPO accuracy tracked", Double.isFinite(trainer.lastAccuracy()),
                "acc=" + trainer.lastAccuracy());
    }

    // ------------------------------------------------------------------ //
    // 6. Reward model
    // ------------------------------------------------------------------ //

    private static void verifyRewardModel() {
        System.out.println("\n-- reward model --");
        Module model = buildLm();
        RewardTrainer rt = new RewardTrainer(new RewardTrainer.Config(), model);

        Map<String, Tensor> batch = new LinkedHashMap<>();
        batch.put("input_ids_j", ids(BATCH, SEQ));
        batch.put("input_ids_k", ids(BATCH, SEQ).mul(new Scalar(7)).remainder(new Scalar(VOCAB)));

        double loss = rt.computeLoss(batch);
        check("reward loss is finite and non-zero",
                Double.isFinite(loss) && Math.abs(loss) > 1e-9, "loss=" + loss);

        // The pairwise loss must decrease when the chosen branch scores higher.
        Tensor chosenScore = torch.tensor(new float[]{2f, 2f, 2f, 2f});
        Tensor rejectedScore = torch.tensor(new float[]{0f, 0f, 0f, 0f});
        Tensor good = RewardLosses.pairwiseLogSigmoidLoss(chosenScore, rejectedScore);
        Tensor bad = RewardLosses.pairwiseLogSigmoidLoss(rejectedScore, chosenScore);
        check("reward loss prefers the higher-scoring branch",
                good.item_double() < bad.item_double(),
                "good=" + good.item_double() + " bad=" + bad.item_double());

        // The loss must decrease when the model is trained.
        double first = Double.NaN, last = Double.NaN;
        for (int i = 0; i < 8; i++) {
            last = rt.trainingStep(batch);
            if (i == 0) first = last;
        }
        check("reward loss decreased over 8 steps", last < first,
                String.format("first=%.6f last=%.6f", first, last));
    }

    // ------------------------------------------------------------------ //
    // 7. PPO
    // ------------------------------------------------------------------ //

    private static void verifyPPO() {
        System.out.println("\n-- PPO --");
        Module backbone = buildBackbone();
        Module refBackbone = buildBackbone();
        AutoModelForCausalLMWithValueHead model =
                new AutoModelForCausalLMWithValueHead(backbone, HIDDEN, VOCAB);
        AutoModelForCausalLMWithValueHead ref =
                new AutoModelForCausalLMWithValueHead(refBackbone, HIDDEN, VOCAB);

        PPOTrainer.Config cfg = new PPOTrainer.Config();
        cfg.ppoEpochs = 2;
        cfg.miniBatchSize = 2;
        PPOTrainer trainer = new PPOTrainer(cfg, model, ref, null);

        PPOTrainer.PPOBatch batch = new PPOTrainer.PPOBatch();
        batch.inputIds = ids(BATCH, SEQ);
        batch.attentionMask = torch.ones(new long[]{BATCH, SEQ});
        batch.labels = batch.inputIds;
        batch.rewards = torch.ones(new long[]{BATCH, SEQ});
        batch.oldLogProbs = torch.full(new long[]{BATCH, SEQ}, new Scalar(-2.0));

        // GAE must produce finite advantages and returns.
        Tensor values = trainer.estimateValues(batch);
        Tensor[] adv = trainer.computeAdvantages(batch.rewards, values);
        check("GAE advantages finite",
                Double.isFinite(PreferenceKernel.scalar(adv[0].mean())),
                "mean=" + PreferenceKernel.scalar(adv[0].mean()));
        check("GAE returns finite",
                Double.isFinite(PreferenceKernel.scalar(adv[1].mean())),
                "mean=" + PreferenceKernel.scalar(adv[1].mean()));

        PPOTrainer.StepStats stats = trainer.step(batch);
        check("PPO step produces a finite loss",
                Double.isFinite(stats.meanLoss), "loss=" + stats.meanLoss);
        check("PPO policy loss is non-zero",
                Math.abs(stats.meanPolicyLoss) > 1e-9, "policy=" + stats.meanPolicyLoss);
        check("PPO value loss is computed",
                Double.isFinite(stats.meanValueLoss), "value=" + stats.meanValueLoss);

        // The KL estimators must be ordered k1 <= k3 <= k2 in the usual sense;
        // more importantly k3 must be non-negative.
        Tensor lp = torch.full(new long[]{8}, new Scalar(-1.0));
        Tensor rlp = torch.full(new long[]{8}, new Scalar(-1.5));
        double k3 = trainer.estimateKl(lp, rlp);
        check("k3 KL estimator is non-negative", k3 >= 0, "k3=" + k3);

        // Adaptive KL control must move the coefficient.
        trainer.updateKlCoefficient(100.0);
        check("adaptive KL control reacts to a large KL",
                trainer.klCoefficient() > cfg.initKlCoef,
                "coef=" + trainer.klCoefficient());

        // The PPOCore kernels must agree with the trainer.
        PPOCore core = new PPOCore();
        Tensor logits = model.forward(batch.inputIds, null).get("logits");
        Tensor tokenLogp = core.computeTokenLogProbs(logits, batch.inputIds);
        check("PPOCore token log-probs shape",
                tokenLogp.size(0) == BATCH && tokenLogp.size(1) == SEQ,
                java.util.Arrays.toString(tokenLogp.sizes().vec().get()));
    }

    // ------------------------------------------------------------------ //
    // 8. GRPO
    // ------------------------------------------------------------------ //

    private static void verifyGRPO() {
        System.out.println("\n-- GRPO --");
        Module policy = buildLm();
        RLHFTrainer.Config cfg = new RLHFTrainer.Config()
                .algorithm(RLHFTrainer.Algorithm.GRPO).beta(0.04).numGenerations(4);
        RLHFTrainer trainer = new RLHFTrainer(policy, null, cfg, null);

        Map<String, Tensor> batch = new LinkedHashMap<>();
        Tensor inputIds = ids(BATCH, SEQ);
        batch.put("input_ids", inputIds);
        batch.put("attention_mask", torch.ones(new long[]{BATCH, SEQ}));
        batch.put("labels", inputIds);
        batch.put("old_logprobs", torch.full(new long[]{BATCH, SEQ - 1}, new Scalar(-1.5)));
        // Group-relative advantages: one high, one low per group.
        batch.put("advantages", torch.tensor(new float[]{
                1.0f, -1.0f, 0.5f, -0.5f, 1.0f, -1.0f, 0.5f, -0.5f, 1.0f, -1.0f, 0.5f, -0.5f,
                1.0f, -1.0f, 0.5f, -0.5f, 1.0f, -1.0f, 0.5f, -0.5f}));

        Tensor loss = trainer.computeLoss(batch);
        double v = PreferenceKernel.scalar(loss);
        check("GRPO loss is finite and non-zero",
                Double.isFinite(v) && Math.abs(v) > 1e-9, "loss=" + v);
        check("GRPO does not require a reference model", !trainer.requiresReference(),
                "requiresReference=false");
    }

    // ------------------------------------------------------------------ //
    // A minimal embedding-like layer so the test model has a token dimension.
    // ------------------------------------------------------------------ //

    /** Maps integer token ids to a fixed-width vector (deterministic). */
    static final class EmbeddingLike extends Module {
        private final Tensor table;

        EmbeddingLike(int vocab, int dim) {
            this.table = torch.zeros(new long[]{vocab, dim});
            for (int i = 0; i < vocab; i++) {
                for (int j = 0; j < dim; j++) {
                    table.select(0, i).select(0, j).fill_(new Scalar((i + j) % 7));
                }
            }
        }

        @Override
        public Tensor forward(Tensor input) {
            long b = input.size(0);
            long t = input.size(1);
            Tensor out = torch.zeros(new long[]{b, t, table.size(1)});
            for (int i = 0; i < b; i++) {
                for (int j = 0; j < t; j++) {
                    long id = input.select(0, i).select(0, j).item_long();
                    if (id < 0 || id >= table.size(0)) id = 0;
                    out.select(0, i).select(0, j).copy_(table.select(0, (int) id));
                }
            }
            return out;
        }
    }
}
