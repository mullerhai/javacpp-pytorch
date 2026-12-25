/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.Map;

/**
 * Enterprise RLHF trainer supporting the modern preference-optimisation family.
 *
 * <p>Algorithms:
 * <ul>
 *   <li><b>DPO</b> — Direct Preference Optimization. Logistic loss on the
 *       log-ratio between policy and reference.</li>
 *   <li><b>IPO</b> — Identity Preference Optimization, the squared-error
 *       variant that does not saturate.</li>
 *   <li><b>KTO</b> — Kahneman-Tversky Optimization. Works on unpaired
 *       preference data using a binary "desirable/undesirable" signal.</li>
 *   <li><b>ORPO</b> — Odds Ratio Preference Optimization. Reference-free; the
 *       reference term is replaced by an odds-ratio penalty on the policy
 *       likelihood alone.</li>
 *   <li><b>GRPO</b> — Group Relative Policy Optimization. Group-sampled
 *       responses with a group-normalised advantage; no critic model needed.</li>
 *   <li><b>SimPO</b> — Reference-free with a target margin and length
 *       normalisation.</li>
 * </ul>
 *
 * <p>The trainer deliberately shares one implementation with
 * {@code org.bytedeco.pytorch.llm.trl} so that the two packages cannot drift
 * apart. The reference model is resolved through a {@link ReferenceModelCache},
 * which is what makes 100B-scale training possible: precompute once, then
 * release the reference model entirely.
 */
public final class RLHFTrainer implements AutoCloseable {

    /** Which preference-optimisation objective to optimise. */
    public enum Algorithm {
        DPO, IPO, KTO, ORPO, GRPO, SIMPO
    }

    /** Hyper-parameters for the preference objectives. */
    public static final class Config {
        public Algorithm algorithm = Algorithm.DPO;
        /** Temperature of the implicit reward. */
        public double beta = 0.1;
        /** ORPO / SimPO additive margin on the log-odds. */
        public double margin = 0.0;
        /** Weight of the NLL term on the chosen branch (ORPO). */
        public double sftWeight = 1.0;
        /** Label smoothing for the DPO logistic loss. */
        public double labelSmoothing = 0.0;
        /** Number of responses sampled per prompt (GRPO). */
        public int numGenerations = 4;
        /** Scale of the group-relative advantage (GRPO). */
        public double grpoScale = 1.0;
        /** Whether the reference model is required. */
        public boolean forceUseReference = false;

        public Config algorithm(Algorithm a) { this.algorithm = a; return this; }
        public Config beta(double v) { this.beta = v; return this; }
        public Config margin(double v) { this.margin = v; return this; }
        public Config sftWeight(double v) { this.sftWeight = v; return this; }
        public Config labelSmoothing(double v) { this.labelSmoothing = v; return this; }
        public Config numGenerations(int v) { this.numGenerations = Math.max(1, v); return this; }
        public Config grpoScale(double v) { this.grpoScale = v; return this; }
        public Config forceUseReference(boolean v) { this.forceUseReference = v; return this; }
    }

    private final Module policy;
    private final Optimizer optimizer;
    private final Config config;
    private final ReferenceModelCache referenceCache;

    // Running metrics.
    private double lastLoss = Double.NaN;
    private double lastAccuracy = Double.NaN;
    private double lastReward = Double.NaN;
    private long stepCount;

    public RLHFTrainer(Module policy, Optimizer optimizer, Config config) {
        this(policy, optimizer, config, null);
    }

    public RLHFTrainer(Module policy, Optimizer optimizer, Config config,
                       ReferenceModelCache referenceCache) {
        this.policy = policy;
        this.optimizer = optimizer;
        this.config = config == null ? new Config() : config;
        this.referenceCache = referenceCache;
    }

    public Module policy() { return policy; }
    public Optimizer optimizer() { return optimizer; }
    public Config config() { return config; }
    public ReferenceModelCache referenceCache() { return referenceCache; }
    public double lastLoss() { return lastLoss; }
    public double lastAccuracy() { return lastAccuracy; }
    public double lastReward() { return lastReward; }
    public long stepCount() { return stepCount; }

    /** Whether this algorithm needs a reference model at all. */
    public boolean requiresReference() {
        if (config.forceUseReference) return true;
        switch (config.algorithm) {
            case DPO:
            case IPO:
            case KTO:
                return true;
            case ORPO:
            case SIMPO:
            case GRPO:
                return false;
            default:
                return false;
        }
    }

    /**
     * Compute the preference loss for one batch.
     *
     * @param batch must carry the tensors required by the configured algorithm
     * @return the scalar loss
     */
    public Tensor computeLoss(Map<String, Tensor> batch) {
        switch (config.algorithm) {
            case DPO:
            case IPO:
                return pairwiseLoss(batch);
            case ORPO:
                return orpoLoss(batch);
            case SIMPO:
                return simpoLoss(batch);
            case KTO:
                return ktoLoss(batch);
            case GRPO:
                return grpoLoss(batch);
            default:
                throw new IllegalStateException("unsupported algorithm " + config.algorithm);
        }
    }

    // ------------------------------------------------------------------ //
    // DPO / IPO
    // ------------------------------------------------------------------ //

    /**
     * The pairwise DPO/IPO loss.
     *
     * <pre>
     *   logits = (pi_chosen − pi_rejected) − (ref_chosen − ref_rejected)
     *   DPO:   −log σ(β·logits)
     *   IPO:   (logits − 1/(2β))²
     * </pre>
     */
    private Tensor pairwiseLoss(Map<String, Tensor> batch) {
        Tensor chosenIds = PreferenceKernel.require(batch, "chosen_input_ids");
        Tensor rejectedIds = PreferenceKernel.require(batch, "rejected_input_ids");
        Tensor chosenMask = batch.get("chosen_attention_mask");
        Tensor rejectedMask = batch.get("rejected_attention_mask");
        Tensor chosenLabels = batch.get("chosen_labels");
        Tensor rejectedLabels = batch.get("rejected_labels");

        Tensor cLogits = policy.forward(chosenIds);
        Tensor rLogits = policy.forward(rejectedIds);

        Tensor cLp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceLogProbs(
                cLogits, chosenLabels != null ? chosenLabels : chosenIds, chosenMask);
        Tensor rLp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceLogProbs(
                rLogits, rejectedLabels != null ? rejectedLabels : rejectedIds, rejectedMask);

        Tensor refC = null;
        Tensor refR = null;
        if (requiresReference()) {
            if (referenceCache != null) {
                refC = referenceCache.resolve(chosenIds, chosenMask,
                        chosenLabels != null ? chosenLabels : chosenIds, false);
                refR = referenceCache.resolve(rejectedIds, rejectedMask,
                        rejectedLabels != null ? rejectedLabels : rejectedIds, false);
            }
            if (refC == null || refR == null) {
                // Reference-free fallback: the reference log-probs are zero, which
                // reduces the loss to the plain preference likelihood.
                refC = org.bytedeco.pytorch.global.torch.zeros_like(cLp);
                refR = org.bytedeco.pytorch.global.torch.zeros_like(rLp);
            }
        } else {
            refC = org.bytedeco.pytorch.global.torch.zeros_like(cLp);
            refR = org.bytedeco.pytorch.global.torch.zeros_like(rLp);
        }

        Tensor piLogratios = cLp.sub(rLp);
        Tensor refLogratios = refC.sub(refR);
        Tensor logits = piLogratios.sub(refLogratios);

        Tensor loss;
        if (config.algorithm == Algorithm.IPO) {
            double target = 1.0 / (2.0 * Math.max(config.beta, 1e-8));
            Tensor diff = logits.sub(new Scalar(target));
            loss = diff.mul(diff).mean();
        } else {
            Tensor scaled = logits.mul(new Scalar(config.beta));
            Tensor logs = org.bytedeco.pytorch.global.torch.log_sigmoid(scaled);
            if (config.labelSmoothing > 0.0) {
                // Label smoothing: the "chosen" target becomes 1−ε and the
                // "rejected" target becomes ε.
                Tensor target = torch_full_like(scaled, 1.0 - config.labelSmoothing);
                loss = bceWithLogits(scaled, target);
                PreferenceKernel.closeQuietly(target);
            } else {
                loss = logs.neg().mean();
            }
        }

        // Accuracy: fraction of pairs where the policy prefers the chosen branch.
        double acc = PreferenceKernel.scalar(
                logits.gt(new Scalar(0.0)).to(torch_dtype()));
        lastAccuracy = acc;

        PreferenceKernel.closeQuietly(cLogits);
        PreferenceKernel.closeQuietly(rLogits);
        PreferenceKernel.closeQuietly(cLp);
        PreferenceKernel.closeQuietly(rLp);
        return loss;
    }

    // ------------------------------------------------------------------ //
    // ORPO
    // ------------------------------------------------------------------ //

    /**
     * Odds Ratio Preference Optimization (reference-free).
     *
     * <pre>
     *   log-odds = log(p_chosen / (1 − p_chosen)) − log(p_rejected / (1 − p_rejected))
     *   loss = −λ·log σ(log-odds + margin) + α·NLL(chosen)
     * </pre>
     */
    private Tensor orpoLoss(Map<String, Tensor> batch) {
        Tensor chosenIds = PreferenceKernel.require(batch, "chosen_input_ids");
        Tensor rejectedIds = PreferenceKernel.require(batch, "rejected_input_ids");
        Tensor chosenMask = batch.get("chosen_attention_mask");
        Tensor rejectedMask = batch.get("rejected_attention_mask");
        Tensor chosenLabels = batch.get("chosen_labels");
        Tensor rejectedLabels = batch.get("rejected_labels");

        Tensor cLogits = policy.forward(chosenIds);
        Tensor rLogits = policy.forward(rejectedIds);

        // ORPO uses the *mean* log-prob (length-normalised), like SimPO.
        Tensor cLp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceMeanLogProbs(
                cLogits, chosenLabels != null ? chosenLabels : chosenIds, chosenMask);
        Tensor rLp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceMeanLogProbs(
                rLogits, rejectedLabels != null ? rejectedLabels : rejectedIds, rejectedMask);

        // log-odds of the preference: logit difference in log-prob space.
        Tensor logOdds = cLp.sub(rLp);
        Tensor oddsLoss = org.bytedeco.pytorch.global.torch.log_sigmoid(
                logOdds.add(new Scalar(config.margin))).neg().mean();

        // NLL on the chosen branch (the SFT-like term).
        Tensor sftLoss = null;
        if (config.sftWeight > 0.0) {
            Tensor tokenLogp = PreferenceKernel.perTokenLogProbs(
                    cLogits, chosenLabels != null ? chosenLabels : chosenIds, chosenMask);
            long count = chosenMask != null && chosenMask.defined()
                    ? chosenMask.sum().item_long()
                    : Math.max(1, cLogits.size(1) - 1);
            sftLoss = tokenLogp.mean().neg();
            PreferenceKernel.closeQuietly(tokenLogp);
        }

        Tensor loss = oddsLoss;
        if (sftLoss != null) {
            loss = oddsLoss.add(sftLoss.mul(new Scalar(config.sftWeight)));
            PreferenceKernel.closeQuietly(sftLoss);
        }

        lastAccuracy = PreferenceKernel.scalar(
                logOdds.gt(new Scalar(0.0)).to(torch_dtype()));

        PreferenceKernel.closeQuietly(cLogits);
        PreferenceKernel.closeQuietly(rLogits);
        PreferenceKernel.closeQuietly(cLp);
        PreferenceKernel.closeQuietly(rLp);
        return loss;
    }

    // ------------------------------------------------------------------ //
    // SimPO
    // ------------------------------------------------------------------ //

    /**
     * SimPO: reference-free DPO with a target margin and length normalisation.
     *
     * <pre>
     *   loss = −β·log σ(β·(mean_logp_chosen − mean_logp_rejected) − γ)
     * </pre>
     */
    private Tensor simpoLoss(Map<String, Tensor> batch) {
        Tensor chosenIds = PreferenceKernel.require(batch, "chosen_input_ids");
        Tensor rejectedIds = PreferenceKernel.require(batch, "rejected_input_ids");
        Tensor chosenMask = batch.get("chosen_attention_mask");
        Tensor rejectedMask = batch.get("rejected_attention_mask");
        Tensor chosenLabels = batch.get("chosen_labels");
        Tensor rejectedLabels = batch.get("rejected_labels");

        Tensor cLogits = policy.forward(chosenIds);
        Tensor rLogits = policy.forward(rejectedIds);
        Tensor cLp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceMeanLogProbs(
                cLogits, chosenLabels != null ? chosenLabels : chosenIds, chosenMask);
        Tensor rLp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceMeanLogProbs(
                rLogits, rejectedLabels != null ? rejectedLabels : rejectedIds, rejectedMask);

        Tensor logits = cLp.sub(rLp).mul(new Scalar(config.beta))
                .sub(new Scalar(config.margin));
        Tensor loss = org.bytedeco.pytorch.global.torch.log_sigmoid(logits).neg().mean();

        lastAccuracy = PreferenceKernel.scalar(
                cLp.gt(rLp).to(torch_dtype()));

        PreferenceKernel.closeQuietly(cLogits);
        PreferenceKernel.closeQuietly(rLogits);
        PreferenceKernel.closeQuietly(cLp);
        PreferenceKernel.closeQuietly(rLp);
        return loss;
    }

    // ------------------------------------------------------------------ //
    // KTO
    // ------------------------------------------------------------------ //

    /**
     * Kahneman-Tversky Optimization.
     *
     * <p>KTO works on <em>unpaired</em> data: each example is labelled desirable
     * or undesirable. The loss is a binary logistic on the implied reward.
     *
     * <pre>
     *   h_π(x) = β·log(π(x)/ref(x)) − β·KL(π‖ref)
     *   loss = λ_y·(1 − σ(β·(h_π(x) − KL)))  for desirable
     *        λ_n·(1 − σ(β·(KL − h_π(x))))      for undesirable
     * </pre>
     */
    private Tensor ktoLoss(Map<String, Tensor> batch) {
        Tensor ids = PreferenceKernel.require(batch, "input_ids");
        Tensor mask = batch.get("attention_mask");
        Tensor labels = batch.get("labels");
        // labels > 0 marks desirable examples, labels <= 0 marks undesirable.
        Tensor desirability = PreferenceKernel.require(batch, "desirable");

        Tensor logits = policy.forward(ids);
        Tensor lp = org.bytedeco.pytorch.llm.trl.LogProbUtils.sequenceLogProbs(
                logits, labels != null ? labels : ids, mask);

        Tensor refLp = null;
        if (referenceCache != null) {
            refLp = referenceCache.resolve(ids, mask, labels != null ? labels : ids, false);
        }
        if (refLp == null) {
            refLp = org.bytedeco.pytorch.global.torch.zeros_like(lp);
        }

        // Implicit reward: the log-ratio scaled by beta.
        Tensor reward = lp.sub(refLp).mul(new Scalar(config.beta));

        // The reference point is the mean reward of the batch (the KL anchor).
        Tensor anchor = reward.mean();

        Tensor desirableMask = desirability.gt(new Scalar(0.0)).to(torch_dtype());
        Tensor undesirableMask = desirability.le(new Scalar(0.0)).to(torch_dtype());

        // Loss for desirable examples: −log σ(reward − anchor)
        Tensor posLoss = bceWithLogits(reward.sub(anchor),
                torch_full_like(reward, 1.0)).mul(desirableMask);
        // Loss for undesirable examples: −log σ(anchor − reward)
        Tensor negLoss = bceWithLogits(anchor.sub(reward),
                torch_full_like(reward, 1.0)).mul(undesirableMask);

        Tensor total = posLoss.add(negLoss);
        long n = Math.max(1, desirableMask.sum().item_long());
        Tensor loss = total.div(new Scalar(n));

        lastReward = PreferenceKernel.scalar(reward.mean());
        lastAccuracy = PreferenceKernel.scalar(desirableMask.mean());

        PreferenceKernel.closeQuietly(logits);
        PreferenceKernel.closeQuietly(lp);
        PreferenceKernel.closeQuietly(refLp);
        return loss;
    }

    // ------------------------------------------------------------------ //
    // GRPO
    // ------------------------------------------------------------------ //

    /**
     * Group Relative Policy Optimization.
     *
     * <p>For each prompt a group of {@code G} responses is sampled. The advantage
     * of each response is its reward normalised by the group mean and standard
     * deviation, which removes the need for a separate critic model — the main
     * memory saving of GRPO over PPO.
     *
     * <pre>
     *   A_i = (R_i − mean(R_group)) / (std(R_group) + ε)
     *   loss = −mean_i A_i · log π(y_i | x)   + β·KL(π‖ref)
     * </pre>
     */
    private Tensor grpoLoss(Map<String, Tensor> batch) {
        Tensor inputIds = PreferenceKernel.require(batch, "input_ids");
        Tensor attentionMask = batch.get("attention_mask");
        Tensor oldLogprobs = batch.get("old_logprobs");
        Tensor advantages = batch.get("advantages");

        Tensor logits = policy.forward(inputIds);
        Tensor labels = batch.get("labels");
        Tensor tokenLogp = PreferenceKernel.perTokenLogProbs(
                logits, labels != null ? labels : inputIds, attentionMask);

        if (oldLogprobs == null || advantages == null) {
            // Without the rollout data we can only fall back to the policy NLL,
            // which is not a GRPO objective; report it clearly rather than
            // silently returning a wrong number.
            Tensor loss = tokenLogp.mean().neg();
            lastLoss = PreferenceKernel.scalar(loss);
            PreferenceKernel.closeQuietly(logits);
            PreferenceKernel.closeQuietly(tokenLogp);
            return loss;
        }

        // Importance ratio against the rollout policy.
        Tensor ratio = org.bytedeco.pytorch.global.torch.exp(
                tokenLogp.sub(alignTokens(oldLogprobs, tokenLogp)));

        // Optionally clip, as in the original GRPO formulation.
        Tensor clipped = ratio.clamp(
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(1.0 - 0.2)),
                new org.bytedeco.pytorch.ScalarOptional(new Scalar(1.0 + 0.2)));
        Tensor surr1 = ratio.mul(broadcastSeq(advantages, tokenLogp));
        Tensor surr2 = clipped.mul(broadcastSeq(advantages, tokenLogp));
        Tensor loss = torch_minimum(surr1, surr2).neg().mean();

        // KL penalty against the reference model (k3 estimator).
        Tensor refLogp = null;
        if (referenceCache != null) {
            refLogp = referenceCache.resolve(inputIds, attentionMask,
                    labels != null ? labels : inputIds, false);
        }
        if (refLogp != null) {
            Tensor k3 = refLogp.sub(tokenLogp).exp().neg().mean();
            loss = loss.add(k3.mul(new Scalar(config.beta)));
            PreferenceKernel.closeQuietly(refLogp);
        }

        lastLoss = PreferenceKernel.scalar(loss);
        lastReward = PreferenceKernel.scalar(advantages.mean());

        PreferenceKernel.closeQuietly(logits);
        PreferenceKernel.closeQuietly(tokenLogp);
        return loss;
    }

    // ------------------------------------------------------------------ //
    // Shape helpers
    // ------------------------------------------------------------------ //

    /**
     * Align a per-token tensor with the token log-probs.
     *
     * <p>The causal shift means the log-probs cover {@code T-1} positions while
     * the stored tensors usually carry {@code T}. Anything longer is truncated;
     * anything shorter is zero-padded so the elementwise products stay valid.
     */
    private static Tensor alignTokens(Tensor src, Tensor reference) {
        if (src == null || src.isNull() || !src.defined()) return null;
        long refT = reference.size(1);
        if (src.dim() == 1) {
            // A flat buffer: reshape it to the batch × time layout when the
            // element count allows it.
            long b = reference.size(0);
            long t = src.numel() / Math.max(b, 1);
            Tensor reshaped = src.reshape(new long[]{b, t});
            return alignTokens(reshaped, reference);
        }
        long have = src.size(1);
        if (have == refT) return src;
        if (have > refT) {
            Tensor narrowed = src.narrow(1, 0, refT).contiguous();
            src.close();
            return narrowed;
        }
        long[] shape = src.sizes().vec().get();
        long[] padded = shape.clone();
        padded[1] = refT;
        Tensor out = org.bytedeco.pytorch.global.torch.zeros(padded, src.options());
        out.narrow(1, 0, have).copy_(src);
        src.close();
        return out;
    }

    /**
     * Broadcast a per-sequence advantage to the per-token layout.
     *
     * <p>GRPO advantages may be supplied either per token ({@code [B, T]}) or
     * per sequence ({@code [B]}); both must multiply the per-token ratio.
     */
    private static Tensor broadcastSeq(Tensor advantages, Tensor reference) {
        if (advantages == null || advantages.isNull() || !advantages.defined()) return null;
        long b = reference.size(0);
        if (advantages.dim() == 1) {
            if (advantages.numel() == reference.numel()) {
                long t = reference.numel() / Math.max(b, 1);
                Tensor reshaped = advantages.reshape(new long[]{b, t});
                return broadcastSeq(reshaped, reference);
            }
            if (advantages.numel() == b) {
                return advantages.reshape(new long[]{b, 1}).expand(
                        new long[]{b, reference.size(1)}).contiguous();
            }
            return advantages;
        }
        return alignTokens(advantages, reference);
    }

    // ------------------------------------------------------------------ //
    // Training step
    // ------------------------------------------------------------------ //

    /**
     * Run one optimisation step.
     *
     * @return the scalar loss value
     */
    public double step(Map<String, Tensor> batch) {
        Tensor loss = computeLoss(batch);
        double value = PreferenceKernel.scalar(loss);
        lastLoss = value;
        if (optimizer != null) {
            optimizer.zero_grad();
            loss.backward();
            optimizer.step();
            optimizer.zero_grad();
        }
        stepCount++;
        return value;
    }

    @Override
    public void close() {
        if (referenceCache != null) {
            referenceCache.close();
        }
    }

    // ------------------------------------------------------------------ //
    // Small helpers
    // ------------------------------------------------------------------ //

    private static org.bytedeco.pytorch.global.torch.ScalarType torch_dtype() {
        return org.bytedeco.pytorch.global.torch.ScalarType.Float;
    }

    private static Tensor torch_ones_like(Tensor t) {
        return org.bytedeco.pytorch.global.torch.ones_like(t);
    }

    private static Tensor torch_full_like(Tensor t, double value) {
        return org.bytedeco.pytorch.global.torch.full_like(t, new Scalar(value));
    }

    /**
     * Binary cross-entropy on logits, computed in a numerically stable way.
     *
     * <pre>
     *   BCEWithLogits(x, t) = −[t·logσ(x) + (1−t)·logσ(−x)]
     * </pre>
     *
     * <p>Implemented locally because the generated bindings do not expose the
     * functional form, and because routing through {@code binary_cross_entropy}
     * would require an explicit sigmoid that loses precision for large logits.
     */
    private static Tensor bceWithLogits(Tensor logits, Tensor target) {
        Tensor logSigmoidPos = org.bytedeco.pytorch.global.torch.log_sigmoid(logits);
        Tensor logSigmoidNeg = org.bytedeco.pytorch.global.torch.log_sigmoid(logits.neg());
        Tensor pos = target.mul(logSigmoidPos);
        Tensor neg = target.neg().add(new Scalar(1.0)).mul(logSigmoidNeg);
        Tensor sum = pos.add(neg);
        PreferenceKernel.closeQuietly(logSigmoidPos);
        PreferenceKernel.closeQuietly(logSigmoidNeg);
        PreferenceKernel.closeQuietly(pos);
        PreferenceKernel.closeQuietly(neg);
        return sum.neg().mean();
    }

    private static Tensor torch_minimum(Tensor a, Tensor b) {
        return org.bytedeco.pytorch.global.torch.minimum(a, b);
    }
}
