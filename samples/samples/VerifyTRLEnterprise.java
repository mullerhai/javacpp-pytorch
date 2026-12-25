/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.samples;
import org.bytedeco.pytorch.nn.modules.*;
import org.bytedeco.pytorch.nn.modules.container.*;
import org.bytedeco.pytorch.optim.*;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.distributed.*;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.CPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.ConstitutionalAITrainer;
import org.bytedeco.pytorch.llm.trl.trainer.DPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.EnsembleRewardTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.GRPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.IPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.KTOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.MultiModalGRPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.NashMDTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.ORPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.PPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.PPOXTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RLOOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RMRTTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RRHFTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SFTTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.STRTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.SimPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.TDPOTrainer;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.modules.container.SequentialImpl;
import org.bytedeco.pytorch.optim.AdamW;
import org.bytedeco.pytorch.optim.options.AdamWOptions;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Enterprise verification of the {@code llm/trl} trainer family.
 *
 * <p>For every one of the 21 TRL trainers this harness checks the three
 * properties that actually matter for "alignment post-training":
 * <ol>
 *   <li>{@code computeLoss} produces a <em>finite, non-trivial</em> scalar;</li>
 *   <li>the loss is <em>differentiable</em> — {@code backward()} reaches the policy
 *       parameters (a non-null gradient);</li>
 *   <li>the loss <em>responds to training</em> — after a few optimizer steps the
 *       loss on the same batch decreases (or the relevant reward/accuracy metric
 *       improves).</li>
 * </ol>
 *
 * <p>Additionally, each trainer must survive a full {@code trainingStep}
 * (forward + backward + optimizer.step + zero_grad), which exercises the
 * gradient-accumulation, grad-clipping and callback plumbing of
 * {@link BaseTrainer}.
 */
public final class VerifyTRLEnterprise {

    private VerifyTRLEnterprise() {}

    // ── Model / data dimensions ────────────────────────────────────────────
    private static final int VOCAB = 32;
    private static final int HIDDEN = 16;
    private static final int BATCH = 4;
    private static final int SEQ = 6;

    private static int pass = 0;
    private static int fail = 0;
    private static final List<String> failures = new ArrayList<>();

    public static void main(String[] args) {
        System.out.println("========================================================================");
        System.out.println("  TRL (llm/trl) 21 个 trainer 企业级验证");
        System.out.println("========================================================================");

        // ---- Preference trainers (chosen / rejected pairs) -----------------
        verify("DPO",  VerifyTRLEnterprise::verifyDPO);
        verify("IPO",  VerifyTRLEnterprise::verifyIPO);
        verify("SimPO", VerifyTRLEnterprise::verifySimPO);
        verify("ORPO", VerifyTRLEnterprise::verifyORPO);
        verify("KTO",  VerifyTRLEnterprise::verifyKTO);
        verify("TDPO", VerifyTRLEnterprise::verifyTDPO);
        verify("CPO",  VerifyTRLEnterprise::verifyCPO);
        verify("SPO",  VerifyTRLEnterprise::verifySPO);
        verify("RewardModel", VerifyTRLEnterprise::verifyRewardTrainer);

        // ---- Policy-gradient trainers (rewards / advantages) ---------------
        verify("GRPO", VerifyTRLEnterprise::verifyGRPO);
        verify("MultiModalGRPO", VerifyTRLEnterprise::verifyMultiModalGRPO);
        verify("RLOO", VerifyTRLEnterprise::verifyRLOO);
        verify("NashMD", VerifyTRLEnterprise::verifyNashMD);
        verify("RRHF", VerifyTRLEnterprise::verifyRRHF);
        verify("PPO", VerifyTRLEnterprise::verifyPPO);
        verify("PPOX", VerifyTRLEnterprise::verifyPPOX);

        // ---- Supervised / auxiliary trainers ------------------------------
        verify("SFT", VerifyTRLEnterprise::verifySFT);
        verify("ConstitutionalAI", VerifyTRLEnterprise::verifyConstitutionalAI);
        verify("STR", VerifyTRLEnterprise::verifySTR);
        verify("RMRT", VerifyTRLEnterprise::verifyRMRT);
        verify("EnsembleReward", VerifyTRLEnterprise::verifyEnsembleReward);

        System.out.println();
        System.out.println("========================================================================");
        System.out.printf("  验证结果: 通过 %d, 失败 %d%n", pass, fail);
        if (!failures.isEmpty()) {
            System.out.println("  失败项:");
            for (String f : failures) System.out.println("    - " + f);
        }
        System.out.println("========================================================================");
        if (fail > 0) System.exit(1);
    }

    // ══════════════════════════════════════════════════════════════════════
    // Verification driver
    // ══════════════════════════════════════════════════════════════════════

    /** A trainer under test: it must produce a finite loss, a gradient and a decreasing loss. */
    private interface Case {
        TrainerCase build() throws Exception;
    }

    /** Everything a case needs to drive one trainer. */
    private static final class TrainerCase {
        BaseTrainer trainer;
        Module policy;
        Map<String, Tensor> batch;
        /** Extra metric: for reward-style trainers the "score" that should improve. */
        double initialLoss;
    }

    private static void verify(String name, Case c) {
        System.out.println();
        System.out.println("-- " + name + " --");
        TrainerCase tc = null;
        try {
            tc = c.build();
            BaseTrainer t = tc.trainer;

            // (1) finite, non-trivial loss
            Tensor loss = t.computeLoss(tc.batch);
            double v = loss.item_double();
            boolean finite = Double.isFinite(v);
            check(name + ": loss finite", finite, "loss=" + v);
            check(name + ": loss non-trivial", finite && Math.abs(v) > 1e-9, "loss=" + v);

            // (2) differentiable: backward reaches the policy parameters
            t.train();
            Tensor loss2 = t.computeLoss(tc.batch);
            loss2.backward();
            boolean gradOk = hasGrad(tc.policy);
            check(name + ": gradient flows to policy", gradOk, "gradPresent=" + gradOk);

            // (3) a full training step must run without throwing
            double stepLoss = t.trainingStep(tc.batch);
            check(name + ": trainingStep runs", Double.isFinite(stepLoss),
                    "loss=" + stepLoss + " globalStep=" + t.globalStep());

            // (4) training reduces the loss on the same batch
            boolean decreased = false;
            double first = stepLoss;
            double last = stepLoss;
            for (int i = 0; i < 15; i++) {
                double l = t.trainingStep(tc.batch);
                if (Double.isFinite(l) && l < last) { decreased = true; last = l; }
            }
            check(name + ": loss decreases during training", decreased,
                    String.format("first=%.6f last=%.6f", first, last));

            t.close();
        } catch (Throwable e) {
            check(name + ": trainer runs", false, "exception: " + e);
            e.printStackTrace(System.out);
        }
    }

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            pass++;
            System.out.println("  ✓ " + name + "  " + detail);
        } else {
            fail++;
            failures.add(name + "  " + detail);
            System.out.println("  ✗ " + name + "  " + detail);
        }
        System.out.flush();
    }

    private static boolean hasGrad(Module m) {
        // TrainerOps.collectParameters keeps the owning TensorVector alive, so the
        // borrowed parameter pointers (and their .grad()) stay valid.
        for (Tensor p : org.bytedeco.pytorch.distributed.TrainerOps.collectParameters(m)) {
            if (p == null || p.isNull() || !p.defined()) continue;
            Tensor g = p.grad();
            if (g != null && !g.isNull() && g.defined() && g.numel() > 0
                    && Double.isFinite(g.abs().max().item_double())) {
                return true;
            }
        }
        return false;
    }

    // ══════════════════════════════════════════════════════════════════════
    // Model / batch builders
    // ══════════════════════════════════════════════════════════════════════

    private static final long SEED = 4242L;

    /**
     * A tiny causal LM: an embedding table plus a 2-layer MLP head producing
     * {@code [B, T, VOCAB]} logits.
     *
     * <p>The embedding and the head are kept as separate modules so the embedding
     * is applied to integer token ids and the head to float hidden states. Each
     * instance owns its own parameters, so a policy and its reference model are
     * genuinely different models.
     */
    private static final class TinyLm {
        final org.bytedeco.pytorch.nn.modules.EmbeddingImpl embed;
        final Module head;

        TinyLm(long seed, boolean scalarHead) {
            torch.manual_seed(seed);
            this.embed = new org.bytedeco.pytorch.nn.modules.EmbeddingImpl(VOCAB, HIDDEN);
            if (scalarHead) {
                this.head = new LinearImpl(HIDDEN, 1);
            } else {
                SequentialImpl m = new SequentialImpl();
                m.push_back("fc1", new LinearImpl(HIDDEN, HIDDEN));
                m.push_back("fc2", new LinearImpl(HIDDEN, VOCAB));
                this.head = m;
            }
        }

        /** Logits for a batch of token ids: [B, T, VOCAB]. */
        Tensor logits(Tensor ids) {
            return head.forward(embed.forward(ids));
        }

        /** Per-token scalar scores: [B, T, 1]. */
        Tensor scores(Tensor ids) {
            return head.forward(embed.forward(ids));
        }

        /** All trainable parameters of this model. */
        java.util.List<Tensor> parameters() {
            java.util.List<Tensor> out = new java.util.ArrayList<>();
            collect(embed, out);
            collect(head, out);
            return out;
        }

        private static void collect(Module m, java.util.List<Tensor> out) {
            // TrainerOps.collectParameters keeps the owning TensorVector alive, so the
            // borrowed parameter pointers stay valid after this method returns.
            java.util.List<Tensor> pl =
                    org.bytedeco.pytorch.distributed.TrainerOps.collectParameters(m);
            // Retain the list (and thus the TensorVector owner) for as long as the model
            // is used, otherwise the borrowed pointers dangle.
            OWNERS.add(pl);
            out.addAll(pl);
        }

        /** Keeps every parameter container alive for the lifetime of the harness. */
        private static final java.util.List<Object> OWNERS =
                java.util.Collections.synchronizedList(new java.util.ArrayList<>());
    }

    private static TinyLm buildLm() { return new TinyLm(SEED, false); }
    private static TinyLm buildRef() { return new TinyLm(SEED + 7, false); }
    private static TinyLm buildReward() { return new TinyLm(SEED + 13, true); }

    /** LlmForward over a tiny LM: embed the ids then run the head. */
    private static LlmForward forwardFor(TinyLm lm) {
        return (inputIds, attentionMask) -> lm.logits(inputIds);
    }

    /** Reward forward over a tiny LM: embed the ids then run the scalar head. */
    private static org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer.RewardForward
            rewardForwardFor(TinyLm lm) {
        return (inputIds, attentionMask) -> lm.scores(inputIds);
    }

    private static AdamW optFor(TinyLm... models) {
        java.util.List<Tensor> all = new java.util.ArrayList<>();
        for (TinyLm m : models) all.addAll(m.parameters());
        TensorVector tv = new TensorVector();
        for (Tensor t : all) tv.push_back(t);
        return new AdamW(tv, new AdamWOptions(1e-2));
    }

    private static long[] ids(int batch, int seq, int salt) {
        long[] v = new long[batch * seq];
        for (int i = 0; i < batch; i++)
            for (int j = 0; j < seq; j++)
                v[i * seq + j] = (i * 7 + j * 3 + salt) % VOCAB;
        return v;
    }

    private static Tensor inputIds(int batch, int seq, int salt) {
        return torch.tensor(ids(batch, seq, salt))
                .to(torch.ScalarType.Long)
                .reshape(new long[]{batch, seq});
    }

    private static Tensor mask(int batch, int seq) {
        return torch.ones(new long[]{batch, seq});
    }

    private static Tensor rewards(int batch, int salt) {
        float[] v = new float[batch];
        for (int i = 0; i < batch; i++) v[i] = 1.0f + ((i + salt) % 3);
        return torch.tensor(v);
    }

    private static Map<String, Tensor> pairBatch() {
        Map<String, Tensor> b = new LinkedHashMap<>();
        b.put("chosen_input_ids", inputIds(BATCH, SEQ, 0));
        b.put("rejected_input_ids", inputIds(BATCH, SEQ, 5));
        b.put("chosen_attention_mask", mask(BATCH, SEQ));
        b.put("rejected_attention_mask", mask(BATCH, SEQ));
        return b;
    }

    private static Map<String, Tensor> prefBatch() {
        Map<String, Tensor> b = pairBatch();
        b.put("input_ids", inputIds(BATCH, SEQ, 0));
        b.put("attention_mask", mask(BATCH, SEQ));
        b.put("labels", inputIds(BATCH, SEQ, 0));
        return b;
    }

    private static Map<String, Tensor> rewardBatch() {
        Map<String, Tensor> b = prefBatch();
        b.put("rewards", rewards(BATCH, 0));
        b.put("old_logprobs", torch.zeros(new long[]{BATCH}));
        return b;
    }

    // ══════════════════════════════════════════════════════════════════════
    // Cases
    // ══════════════════════════════════════════════════════════════════════

    private static TrainerCase verifyDPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        DPOTrainer t = new DPOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.DPOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyIPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        IPOTrainer t = new IPOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.IPOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifySimPO() {
        TinyLm policy = buildLm();
        AdamW opt = optFor(policy);
        SimPOTrainer t = new SimPOTrainer(policy.head, forwardFor(policy), opt,
                org.bytedeco.pytorch.llm.trl.config.SimPOConfig.builder().beta(2.0).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyORPO() {
        TinyLm policy = buildLm();
        AdamW opt = optFor(policy);
        ORPOTrainer t = new ORPOTrainer(policy.head, forwardFor(policy), opt,
                org.bytedeco.pytorch.llm.trl.config.ORPOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyKTO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        KTOTrainer t = new KTOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.KTOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyTDPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        TDPOTrainer t = new TDPOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.TDPOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyCPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        CPOTrainer t = new CPOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.CPOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifySPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        SPOTrainer t = new SPOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.SPOConfig.builder().beta(0.1).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyRewardTrainer() {
        TinyLm policy = buildLm();
        AdamW opt = optFor(policy);
        TinyLm rewardHead = buildReward();
        RewardTrainer t = new RewardTrainer(rewardHead.head,
                rewardForwardFor(rewardHead), opt,
                org.bytedeco.pytorch.llm.trl.config.RewardConfig.builder().build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = rewardHead.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyGRPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        GRPOTrainer t = new GRPOTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.GRPOConfig.builder()
                        .numGenerations(2).beta(0.0).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = rewardBatch();
        return tc;
    }

    private static TrainerCase verifyMultiModalGRPO() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        MultiModalGRPOTrainer t = new MultiModalGRPOTrainer(policy.head, forwardFor(policy),
                reference.head, forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.MultiModalGRPOConfig.builder()
                        .groupSize(2).beta(0.001).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = rewardBatch();
        return tc;
    }

    private static TrainerCase verifyRLOO() {
        TinyLm policy = buildLm();
        AdamW opt = optFor(policy);
        RLOOTrainer t = new RLOOTrainer(policy.head, forwardFor(policy), opt,
                org.bytedeco.pytorch.llm.trl.config.RLOOConfig.builder()
                        .numSamples(2).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = rewardBatch();
        return tc;
    }

    private static TrainerCase verifyNashMD() {
        TinyLm policy = buildLm();
        TinyLm reference = buildRef();
        AdamW opt = optFor(policy);
        NashMDTrainer t = new NashMDTrainer(policy.head, forwardFor(policy), reference.head,
                forwardFor(reference), opt,
                org.bytedeco.pytorch.llm.trl.config.NashMDConfig.builder().build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = rewardBatch();
        return tc;
    }

    private static TrainerCase verifyRRHF() {
        TinyLm policy = buildLm();
        TinyLm reward = buildReward();
        AdamW opt = optFor(policy);
        RRHFTrainer t = new RRHFTrainer(policy.head, forwardFor(policy), reward.head, opt,
                org.bytedeco.pytorch.llm.trl.config.RRHFConfig.builder().build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = rewardBatch();
        return tc;
    }

    private static TrainerCase verifyPPO() {
        TinyLm policy = buildLm();
        TinyLm value = buildLm();
        AdamW opt = optFor(policy);
        // The PPO trainer needs a joint policy/value forward pass: logits [B,T,V]
        // and per-token values [B,T].
        PPOTrainer.PolicyValueForward pv = (inputIds, attentionMask) -> {
            Tensor hidden = policy.embed.forward(inputIds);
            Tensor logits = policy.head.forward(hidden);
            Tensor values = value.head.forward(hidden).squeeze(-1);
            return new PPOTrainer.PolicyValueOutput(logits, values);
        };
        PPOTrainer t = new PPOTrainer(policy.head, pv, opt,
                org.bytedeco.pytorch.llm.trl.config.PPOConfig.builder().build());
        Map<String, Tensor> b = rewardBatch();
        b.put("advantages", rewards(BATCH, 1));
        b.put("returns", rewards(BATCH, 2));
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = b;
        return tc;
    }

    private static TrainerCase verifyPPOX() {
        TinyLm policy = buildLm();
        TinyLm value = buildLm();
        AdamW opt = optFor(policy);
        PPOXTrainer t = new PPOXTrainer(policy.head, forwardFor(policy), value.head,
                forwardFor(value), opt, optFor(value),
                org.bytedeco.pytorch.llm.trl.config.PPOXConfig.builder().build());
        Map<String, Tensor> b = rewardBatch();
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = b;
        return tc;
    }

    private static TrainerCase verifySFT() {
        TinyLm policy = buildLm();
        AdamW opt = optFor(policy);
        SFTTrainer t = new SFTTrainer(policy.head, forwardFor(policy), opt,
                org.bytedeco.pytorch.llm.trl.config.SFTConfig.builder()
                        .learningRate(1e-2).build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyConstitutionalAI() {
        TinyLm policy = buildLm();
        TinyLm critique = buildLm();
        AdamW opt = optFor(policy);
        ConstitutionalAITrainer t = new ConstitutionalAITrainer(policy.head, forwardFor(policy),
                critique.head, forwardFor(critique), opt,
                org.bytedeco.pytorch.llm.trl.config.ConstitutionalAIConfig.builder().build());
        Map<String, Tensor> b = prefBatch();
        b.put("initial_response", inputIds(BATCH, SEQ, 2));
        b.put("target_response", inputIds(BATCH, SEQ, 3));
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = b;
        return tc;
    }

    private static TrainerCase verifySTR() {
        TinyLm policy = buildLm();
        TinyLm prm = buildReward();
        AdamW opt = optFor(policy);
        STRTrainer t = new STRTrainer(policy.head, forwardFor(policy), prm.head,
                (inputIds, attentionMask) -> prm.scores(inputIds), opt,
                org.bytedeco.pytorch.llm.trl.config.STRConfig.builder()
                        .prmThreshold(0.0).sftWeight(1.0).build());
        Map<String, Tensor> b = prefBatch();
        b.put("target", inputIds(BATCH, SEQ, 4));
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = policy.head; tc.batch = b;
        return tc;
    }

    private static TrainerCase verifyRMRT() {
        TinyLm reward = buildReward();
        AdamW opt = optFor(reward);
        RMRTTrainer t = new RMRTTrainer(reward.head,
                (inputIds, attentionMask) -> reward.scores(inputIds), opt,
                org.bytedeco.pytorch.llm.trl.config.TrainerConfig.builder().build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = reward.head; tc.batch = prefBatch();
        return tc;
    }

    private static TrainerCase verifyEnsembleReward() {
        TinyLm reward = buildReward();
        AdamW opt = optFor(reward);
        EnsembleRewardTrainer t = new EnsembleRewardTrainer(reward.head, opt,
                org.bytedeco.pytorch.llm.trl.config.EnsembleRewardConfig.builder().build());
        TrainerCase tc = new TrainerCase();
        tc.trainer = t; tc.policy = reward.head; tc.batch = prefBatch();
        return tc;
    }
}
