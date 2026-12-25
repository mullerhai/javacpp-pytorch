/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl.trainer;
import org.bytedeco.pytorch.optim.options.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.LogProbUtils;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.llm.trl.config.GRPOConfig;
import org.bytedeco.pytorch.llm.trl.loss.GRPOLoss;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyKernel;
import org.bytedeco.pytorch.llm.trl.online.OnlineRL;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.Map;
import java.util.Objects;

import static org.bytedeco.pytorch.global.torch.clamp;

/**
 * Group Relative Policy Optimization trainer (DeepSeek-R1 / HF TRL GRPO).
 *
 * <p>Enterprise-grade features:
 * <ul>
 *   <li>{@code loss_type}: {@code grpo} (clipped surrogate) or {@code dapo} (no clipping)</li>
 *   <li>Two-sided clipping with {@code epsilon} / {@code epsilon_high} (DAPO)</li>
 *   <li>Reward scaling ({@code none} / {@code group} / {@code batch}) and clipping</li>
 *   <li>Advantage whitening</li>
 *   <li>Truncated-completion masking</li>
 *   <li>MoE router aux loss</li>
 *   <li>vLLM server integration hook</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class GRPOTrainer extends BaseTrainer {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private volatile boolean closed;
    private long numTrainingSteps;

    private final Module policy;
    private final LlmForward policyForward;
    private final Module reference;
    private final LlmForward referenceForward;
    private final GRPOConfig grpoConfig;
    private final TensorVector params;
    private final boolean useClipping;

    // ----- M5: the dynamic-sampling bookkeeping -----
    /** The number of degenerate groups dropped by the last dynamic-sampling pass. */
    private volatile int lastDroppedGroups;
    /** The number of groups kept by the last dynamic-sampling pass. */
    private volatile int lastKeptGroups;
    /** The number of batches in which the dynamic sampling dropped groups. */
    private volatile int dynamicSampleHits;

    /** The number of degenerate groups dropped by the last dynamic sampling. */
    public int lastDroppedGroups() { return lastDroppedGroups; }
    /** The number of groups kept by the last dynamic sampling. */
    public int lastKeptGroups() { return lastKeptGroups; }
    /** How many batches were affected by the dynamic sampling. */
    public int dynamicSampleHits() { return dynamicSampleHits; }

    // ------------------------------------------------------------------
    // M8: the runtime observations for the health monitor
    // ------------------------------------------------------------------

    /**
     * The mean batch reward, as observed by the health monitor.
     *
     * <p>The reward is read from the batch <b>before</b> the reward scaling
     * and the clipping, because the health monitor reasons about the
     * reward the policy actually earns, not about the normalised
     * advantage.</p>
     */
    @Override
    protected double observedReward(Map<String, Tensor> batch) {
        Tensor r = batch == null ? null : batch.get("rewards");
        return org.bytedeco.pytorch.llm.enterprise.TrainObservations.mean(r);
    }

    /**
     * The mean policy entropy, when the batch carries it.
     */
    @Override
    protected double observedEntropy(Map<String, Tensor> batch) {
        Tensor e = batch == null ? null : batch.get("entropy");
        return org.bytedeco.pytorch.llm.enterprise.TrainObservations.mean(e);
    }

    /**
     * The mean completion length, when the batch carries it.
     */
    @Override
    protected double observedResponseLength(Map<String, Tensor> batch) {
        Tensor l = batch == null ? null : batch.get("completion_lengths");
        return org.bytedeco.pytorch.llm.enterprise.TrainObservations.mean(l);
    }

    // ------------------------------------------------------------------
    // M8: the preflight gate
    // ------------------------------------------------------------------

    /**
     * Builds the preflight report for this trainer's configuration.
     *
     * <p>The report is <b>not</b> applied automatically: the caller
     * decides what to do with it. The typical usage is:</p>
     *
     * <pre>{@code
     * PreflightReport report = trainer.preflight(true, true, 2, false);
     * report.assertCanStart();
     * }</pre>
     *
     * @param hasVerifier whether a deterministic verifier is configured
     * @param hasLearnedReward whether a learned reward model is configured
     * @param rewardSources the number of reward sources
     * @param profEnabled whether the process/outcome filter is enabled
     */
    public org.bytedeco.pytorch.llm.enterprise.PreflightReport preflight(
            boolean hasVerifier, boolean hasLearnedReward,
            int rewardSources, boolean profEnabled) {
        org.bytedeco.pytorch.llm.enterprise.PreflightReport report =
                new org.bytedeco.pytorch.llm.enterprise.PreflightReport();
        org.bytedeco.pytorch.llm.enterprise.PreflightChecks.checkOnlineRL(
                report, config, grpoConfig, hasVerifier, hasLearnedReward,
                rewardSources, profEnabled);
        org.bytedeco.pytorch.llm.enterprise.PreflightChecks.checkDevice(report, config);
        return report;
    }

    /**
     * Installs the guard rails and returns this trainer, so that the
     * setup can be chained.
     */
    public GRPOTrainer withGuardrails(
            org.bytedeco.pytorch.llm.enterprise.TrainingGuardrails g) {
        super.guardrails(g);
        return this;
    }

    public GRPOTrainer(
            Module policy,
            LlmForward policyForward,
            Module reference,
            LlmForward referenceForward,
            Optimizer optimizer,
            GRPOConfig config) {
        this(policy, policyForward, reference, referenceForward, optimizer, config, true);
    }

    public GRPOTrainer(
            Module policy,
            LlmForward policyForward,
            Module reference,
            LlmForward referenceForward,
            Optimizer optimizer,
            GRPOConfig config,
            boolean useClipping) {
        super(config, optimizer);
        this.policy = Objects.requireNonNull(policy, "policy");
        this.policyForward = Objects.requireNonNull(policyForward, "policyForward");
        this.reference = reference;
        this.referenceForward = referenceForward;
        this.grpoConfig = Objects.requireNonNull(config, "config");
        this.params = policy.parameters();
        this.useClipping = useClipping && config.useClipping();
        // Only freeze a reference that is a *different* module from the
        // policy — in PEFT training the reference is the same base model
        // with its adapters disabled.
        if (reference != null && reference != policy) {
            freeze(reference);
        }
    }

    public GRPOTrainer(Module policy, LlmForward policyForward, Optimizer optimizer, GRPOConfig config) {
        this(policy, policyForward, null, null, optimizer, config);
    }

    /**
     * HuggingFace TRL {@code GRPOTrainer(model=, args=, train_dataset=, reward_funcs=, processing_class=)}.
     */
    public static GRPOTrainer fromArgs(org.bytedeco.pytorch.nn.Module model,
                                       GRPOConfig args,
                                       org.bytedeco.pytorch.llm.datasets.HfDataset trainDataset,
                                       org.bytedeco.pytorch.llm.trl.RewardFunc rewardFunc,
                                       org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(args, "args");
        LlmForward fw = (ids, mask) -> model.forward(ids);
        org.bytedeco.pytorch.optim.options.AdamWOptions optOpts =
                new org.bytedeco.pytorch.optim.options.AdamWOptions(args.learningRate());
        org.bytedeco.pytorch.optim.Optimizer opt =
                new org.bytedeco.pytorch.optim.AdamW(model.parameters(), optOpts);
        GRPOTrainer trainer = new GRPOTrainer(model, fw, opt, args);
        trainer.rewardFunc = rewardFunc;
        trainer.trainDataset = trainDataset;
        trainer.tokenizer = tokenizer;
        return trainer;
    }

    private org.bytedeco.pytorch.llm.trl.RewardFunc rewardFunc;
    private org.bytedeco.pytorch.llm.datasets.HfDataset trainDataset;
    private org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer;

    public org.bytedeco.pytorch.llm.trl.RewardFunc rewardFunc() { return rewardFunc; }
    public org.bytedeco.pytorch.llm.datasets.HfDataset trainDataset() { return trainDataset; }
    public org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tokenizer() { return tokenizer; }

    public Module policy() { return policy; }
    public Module reference() { return reference; }
    public GRPOConfig grpoConfig() { return grpoConfig; }

    @Override
    protected TensorVector trainableParameters() {
        return params;
    }

    @Override
    public void train() {
        super.train();
        policy.train(true);
        if (reference != null) {
            reference.eval();
        }
    }

    @Override
    public void eval() {
        super.eval();
        policy.eval();
        if (reference != null && reference != policy) {
            reference.eval();
        }
    }

    @Override
    public Tensor computeLoss(Map<String, Tensor> batch) {
        Tensor rewards = require(batch, "rewards");
        int groupSize = grpoConfig.numGenerations();
        String algo = grpoConfig.algorithm();

        // ----- Compute new log-probs -----
        Tensor newLogprobs;
        Tensor newTokenLogprobs = null;
        Tensor responseMask = null;
        Tensor tokenCounts = null;
        if (hasKey(batch, "logprobs")) {
            newLogprobs = batch.get("logprobs");
        } else if (hasKey(batch, "token_logprobs")) {
            // The batch carries the PER-TOKEN log-probabilities directly.
            // The sequence-level log-probabilities are their row sums, and
            // the response mask is optional (a full mask is assumed).
            newTokenLogprobs = batch.get("token_logprobs");
            // ★ The token-level mask is already aligned with the token
            //   log-probabilities (it has T−1 columns), so it must NOT be
            //   shifted again.
            Tensor tokenMask = batch.get("token_response_mask");
            if (tokenMask != null && tokenMask.defined()) {
                responseMask = tokenMask;
            } else {
                Tensor completionMask = batch.get("completion_mask");
                if (completionMask != null && completionMask.defined()
                        && completionMask.size(1) == newTokenLogprobs.size(1)) {
                    responseMask = completionMask;
                } else {
                    responseMask = org.bytedeco.pytorch.global.torch.ones(
                            new long[]{newTokenLogprobs.size(0), newTokenLogprobs.size(1)},
                            new org.bytedeco.pytorch.TensorOptions()
                                    .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                            org.bytedeco.pytorch.global.torch.ScalarType.Float)));
                }
            }
            tokenCounts = responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                    .sum(new long[]{1L});
            newLogprobs = newTokenLogprobs.sum(new long[]{1L});
        } else {
            Tensor inputIds = require(batch, "input_ids");
            Tensor attentionMask = batch.get("attention_mask");
            Tensor labels = orElse(batch.get("labels"), inputIds);
            Tensor completionMask = orElse(batch.get("completion_mask"), attentionMask);
            Tensor logits = policyForward.forward(inputIds, attentionMask);
            newLogprobs = LogProbUtils.sequenceLogProbs(logits, labels, completionMask);
            // ★ The sequence-level objectives (GSPO / GMPO / SAPO / CISPO) need
            //   the PER-TOKEN log-probabilities, not the sequence sums. They
            //   are only materialised for those algorithms, so the classic
            //   GRPO path does not pay the extra memory cost.
            if (needsTokenLogprobs(algo)) {
                newTokenLogprobs = LogProbUtils.tokenLogProbs(logits, labels);
                responseMask = LogProbUtils.shiftedMask(completionMask);
                tokenCounts = responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                        .sum(new long[]{1L});
            }
        }

        Tensor oldLogprobs = batch.get("old_logprobs");
        Tensor oldTokenLogprobs = batch.get("old_token_logprobs");
        Tensor refLogprobs = batch.get("ref_logprobs");

        // ----- Reference log-probs (if needed) -----
        if ((refLogprobs == null || !refLogprobs.defined())
                && grpoConfig.beta() > 0.0
                && referenceForward != null
                && batch.containsKey("input_ids")) {
            Tensor inputIds = batch.get("input_ids");
            Tensor attentionMask = batch.get("attention_mask");
            Tensor labels = orElse(batch.get("labels"), inputIds);
            Tensor completionMask = orElse(batch.get("completion_mask"), attentionMask);
            try (NoGradGuard guard = new NoGradGuard()) {
                Tensor refLogits = referenceForward.forward(inputIds, attentionMask);
                refLogprobs = LogProbUtils.sequenceLogProbs(refLogits, labels, completionMask).detach();
            }
        }

        // ----- DAPO's overlong reward shaping -----
        // A response that is longer than L_max but shorter than L_overflow
        // receives a soft, linearly growing penalty. The shaping is applied
        // BEFORE the reward scaling / clipping, because it modifies the raw
        // reward, not the normalised advantage.
        if (grpoConfig.overlongLength() > 0 && grpoConfig.overlongPenalty() > 0.0
                && hasKey(batch, "completion_lengths")) {
            rewards = PolicyKernel.dapoOverlongShaping(
                    rewards,
                    batch.get("completion_lengths"),
                    grpoConfig.overlongLength() - grpoConfig.overlongBufferLen(),
                    (double) grpoConfig.overlongLength(),
                    grpoConfig.overlongPenalty());
        }

        // ----- Reward scaling -----
        if (!"none".equalsIgnoreCase(grpoConfig.scaleRewards())) {
            rewards = scaleRewards(rewards, grpoConfig.scaleRewards(), groupSize);
        }

        // ----- Reward clipping -----
        if (grpoConfig.rewardClip() > 0.0) {
            double clip = grpoConfig.rewardClip();
            rewards = clamp(rewards,
                    new org.bytedeco.pytorch.ScalarOptional(new Scalar(-clip)),
                    new org.bytedeco.pytorch.ScalarOptional(new Scalar(clip)));
        }

        // ----- Mask truncated completions -----
        if (grpoConfig.maskTruncatedCompletions() && hasKey(batch, "truncation_mask")) {
            Tensor truncMask = batch.get("truncation_mask");
            if (truncMask != null && truncMask.defined()) {
                rewards = rewards.mul(truncMask);
            }
        }

        // ----- DAPO's dynamic sampling -----
        // A group whose rewards are all identical has an identically-zero
        // group-relative advantage and therefore contributes NO gradient.
        // Keeping it in the batch only dilutes the effective batch size, so
        // the degenerate groups are dropped here.
        if (grpoConfig.dynamicSampling()) {
            PolicyKernel.DynamicSampleResult ds = PolicyKernel.dynamicSample(rewards, groupSize);
            if (ds.droppedGroups > 0) {
                lastDroppedGroups = ds.droppedGroups;
                lastKeptGroups = ds.keptGroups;
                dynamicSampleHits++;
                if (ds.keptIndices.length == 0) {
                    // Every group was degenerate — there is nothing to learn
                    // from this batch. Return a zero loss that still carries
                    // the graph, so the optimizer step is a no-op instead of a
                    // NaN.
                    return newLogprobs.sum().mul(new Scalar(0.0));
                }
                rewards = selectRows(rewards, ds.keptIndices);
                newLogprobs = selectRows(newLogprobs, ds.keptIndices);
                if (oldLogprobs != null && oldLogprobs.defined()) {
                    oldLogprobs = selectRows(oldLogprobs, ds.keptIndices);
                }
                if (refLogprobs != null && refLogprobs.defined()) {
                    refLogprobs = selectRows(refLogprobs, ds.keptIndices);
                }
                if (newTokenLogprobs != null && newTokenLogprobs.defined()) {
                    newTokenLogprobs = selectRows(newTokenLogprobs, ds.keptIndices);
                    oldTokenLogprobs = (oldTokenLogprobs != null && oldTokenLogprobs.defined())
                            ? selectRows(oldTokenLogprobs, ds.keptIndices) : null;
                    responseMask = selectRows(responseMask, ds.keptIndices);
                    tokenCounts = selectRows(tokenCounts, ds.keptIndices);
                }
            }
        }

        // ----- Group-normalize advantages -----
        // ★ Dr. GRPO deliberately does NOT divide by the group standard
        //   deviation — that normalisation is the "group-difficulty bias".
        boolean normalizeAdv = !"dr_grpo".equals(algo);
        Tensor advantages = PolicyKernel.groupAdvantage(rewards, groupSize, normalizeAdv, 1e-8);

        // ----- Advantage whitening -----
        if (grpoConfig.whitenAdvantages() && !"dr_grpo".equals(algo)) {
            advantages = whiten(advantages);
        }

        // ----- Advantage clipping -----
        if (grpoConfig.advantageClip() > 0.0) {
            double aClip = grpoConfig.advantageClip();
            advantages = clamp(advantages,
                    new org.bytedeco.pytorch.ScalarOptional(new Scalar(-aClip)),
                    new org.bytedeco.pytorch.ScalarOptional(new Scalar(aClip)));
        }

        // ----- The entropy-flow balancing (OPEFO) -----
        // The tokens whose update decreases the entropy consistently outweigh
        // the ones whose update increases it; that imbalance IS the entropy
        // collapse. The balancing rescales the two flows so that neither
        // drowns the other out.
        //
        // ★ The weights are computed BEFORE the surrogate and applied PER
        //   TOKEN inside it — a scalar rescaling of the aggregated loss
        //   would be a no-op.
        Tensor tokenWeights = null;
        if (grpoConfig.entropyFlowBalance() > 0.0
                && newTokenLogprobs != null && newTokenLogprobs.defined()
                && oldTokenLogprobs != null && oldTokenLogprobs.defined()) {
            Tensor tokenAdv = advantages.unsqueeze(1).expand(
                    new long[]{advantages.size(0), newTokenLogprobs.size(1)});
            tokenWeights = PolicyKernel.entropyFlowBalance(newTokenLogprobs, oldTokenLogprobs,
                    tokenAdv, responseMask, grpoConfig.entropyFlowBalance(), 1e-8);
        }

        // ----- Surrogate objective: dispatch to the algorithm -----
        // The surrogate reports whether it folded the KL term into the loss,
        // so the trainer knows if it must add the KL itself. Getting this
        // wrong in either direction either doubles the KL (the original bug)
        // or drops it entirely.
        Surrogate surrogate = computeSurrogate(algo, newLogprobs, oldLogprobs, advantages,
                rewards, groupSize, refLogprobs, newTokenLogprobs, oldTokenLogprobs,
                responseMask, tokenCounts, tokenWeights);

        Tensor totalLoss = surrogate.loss;

        // ----- KL penalty -----
        // ★ The KL term is added EXACTLY ONCE. The earlier implementation
        //   added it inside GRPOLoss.compute and then added it a second
        //   time here, which doubled the effective β and destabilised the
        //   run. The kernel reports whether it already folded the KL in.
        if (!surrogate.klIncluded && grpoConfig.beta() > 0.0
                && refLogprobs != null && refLogprobs.defined()) {
            Tensor kl = PolicyKernel.klEstimate(newLogprobs, refLogprobs,
                    grpoConfig.klEstimatorName()).mul(new Scalar(grpoConfig.beta()));
            totalLoss = totalLoss.add(kl);
        }

        // ----- Router aux loss (MoE) -----
        if (grpoConfig.routerAuxLossCoef() > 0.0 && hasKey(batch, "router_aux_loss")) {
            Tensor aux = batch.get("router_aux_loss");
            if (aux != null && aux.defined()) {
                totalLoss = totalLoss.add(aux.mul(new Scalar(grpoConfig.routerAuxLossCoef())));
            }
        }

        return totalLoss;
    }

    /**
     * The surrogate objective together with the flag that says whether the
     * KL term is already part of it.
     */
    private static final class Surrogate {
        final Tensor loss;
        final boolean klIncluded;
        Surrogate(Tensor loss, boolean klIncluded) {
            this.loss = loss;
            this.klIncluded = klIncluded;
        }
    }

    /**
     * The algorithm dispatch.
     *
     * <p>Every branch delegates to {@link PolicyKernel}, so the trainer's
     * loss is exactly the kernel's loss (acceptance criterion AC-5).</p>
     */
    private Surrogate computeSurrogate(String algo,
                                        Tensor newLogprobs, Tensor oldLogprobs, Tensor advantages,
                                        Tensor rewards, int groupSize, Tensor refLogprobs,
                                        Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                                        Tensor responseMask, Tensor tokenCounts) {
        return computeSurrogate(algo, newLogprobs, oldLogprobs, advantages, rewards,
                groupSize, refLogprobs, newTokenLogprobs, oldTokenLogprobs, responseMask,
                tokenCounts, null);
    }

    /**
     * The algorithm dispatch.
     *
     * <p>Every branch delegates to {@link PolicyKernel}, so the trainer's
     * loss is exactly the kernel's loss (acceptance criterion AC-5).</p>
     *
     * @param tokenWeights an optional per-token weight applied by the
     *                     entropy-flow balancing
     */
    private Surrogate computeSurrogate(String algo,
                                        Tensor newLogprobs, Tensor oldLogprobs, Tensor advantages,
                                        Tensor rewards, int groupSize, Tensor refLogprobs,
                                        Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                                        Tensor responseMask, Tensor tokenCounts,
                                        Tensor tokenWeights) {
        double eps = 1e-8;
        boolean hasOld = oldLogprobs != null && oldLogprobs.defined();

        switch (algo) {
            case "dapo":
            case "grpo": {
                if (hasOld) {
                    if (!useClipping) {
                        // The unclipped surrogate: DAPO's original "no clipping"
                        // variant, safe only in the strictly on-policy regime.
                        return new Surrogate(
                                PolicyKernel.unclippedSurrogate(newLogprobs, oldLogprobs, advantages),
                                false);
                    }
                    // The clipped surrogate with the asymmetric DAPO bounds.
                    double clipLow = grpoConfig.epsilon();
                    double clipHigh = (grpoConfig.epsilonHigh() > 0.0
                            && grpoConfig.epsilonHigh() != grpoConfig.epsilon())
                            ? grpoConfig.epsilonHigh() : grpoConfig.epsilon();
                    return new Surrogate(
                            PolicyKernel.dapoWithAdvantages(newLogprobs, oldLogprobs, advantages,
                                    clipLow, clipHigh, grpoConfig.tokenLevelLoss(), tokenCounts, eps),
                            false);
                }
                // On-policy: the ratio is identically 1, so the loss reduces to
                // the plain GRPO objective (with the KL term folded in).
                return new Surrogate(
                        PolicyKernel.grpoWithAdvantages(newLogprobs, advantages,
                                grpoConfig.beta(), refLogprobs, grpoConfig.klEstimatorName()),
                        true);
            }
            case "dr_grpo": {
                if (hasOld) {
                    return new Surrogate(
                            PolicyKernel.drGrpoWithAdvantages(newLogprobs, oldLogprobs, advantages,
                                    grpoConfig.epsilon(),
                                    (grpoConfig.epsilonHigh() > 0.0
                                            && grpoConfig.epsilonHigh() != grpoConfig.epsilon())
                                            ? grpoConfig.epsilonHigh() : grpoConfig.epsilon(),
                                    tokenCounts, eps),
                            false);
                }
                return new Surrogate(
                        PolicyKernel.grpoWithAdvantages(newLogprobs, advantages,
                                grpoConfig.beta(), refLogprobs, grpoConfig.klEstimatorName()),
                        true);
            }
            case "gspo": {
                requireTokenLogprobs(newTokenLogprobs, oldTokenLogprobs, "GSPO");
                return new Surrogate(
                        PolicyKernel.gspo(newTokenLogprobs, oldTokenLogprobs, advantages,
                                responseMask, grpoConfig.epsilon(), eps, tokenWeights),
                        false);
            }
            case "abc_grpo": {
                // ★ ABC-GRPO: the four-quadrant bounded clipping. The clip is
                //   applied to the ratio BEFORE it is multiplied by the
                //   advantage, and there is deliberately no outer min.
                requireTokenLogprobs(newTokenLogprobs, oldTokenLogprobs, "ABC-GRPO");
                double[] abc = grpoConfig.abcEpsilons();
                double e1 = (abc != null && abc.length > 0 && abc[0] > 0) ? abc[0] : grpoConfig.epsilon();
                double e2 = (abc != null && abc.length > 1 && abc[1] > 0) ? abc[1] : grpoConfig.epsilon();
                double e3 = (abc != null && abc.length > 2 && abc[2] > 0) ? abc[2] : grpoConfig.epsilon();
                double e4 = (abc != null && abc.length > 3 && abc[3] > 0) ? abc[3] : grpoConfig.epsilon();
                // The sequence-level advantage is broadcast over the response
                // tokens — ABC-GRPO uses the token-level ratio with a
                // sequence-level advantage, exactly like GRPO.
                Tensor tokenAdv = advantages.unsqueeze(1).expand(
                        new long[]{advantages.size(0), newTokenLogprobs.size(1)});
                return new Surrogate(
                        PolicyKernel.abcGrpo(newTokenLogprobs, oldTokenLogprobs, tokenAdv,
                                responseMask, e1, e2, e3, e4, eps, tokenWeights),
                        false);
            }
            case "gapo": {
                // ★ GAPO: the group-adaptive clipping boundary. The standard
                //   PPO/GSPO surrogate is preserved — only the boundary
                //   changes, according to the group success statistic c.
                requireTokenLogprobs(newTokenLogprobs, oldTokenLogprobs, "GAPO");
                double epsLo = grpoConfig.gapoEpsLo() > 0.0
                        ? grpoConfig.gapoEpsLo() : grpoConfig.epsilon();
                double epsMaxHi = grpoConfig.gapoEpsMaxHi() > 0.0
                        ? grpoConfig.gapoEpsMaxHi()
                        : (grpoConfig.epsilonHigh() > 0.0 ? grpoConfig.epsilonHigh()
                                                          : grpoConfig.epsilon());
                // The group success statistic c: the number of rollouts in the
                // group whose reward exceeds the threshold.
                Tensor groupSuccess = null;
                if (rewards != null && rewards.defined()) {
                    double[] rv = toDoubleArray(rewards);
                    double[] c = OnlineRL.groupSuccessCounts(rv, groupSize,
                            grpoConfig.successThreshold());
                    float[] cf = new float[c.length];
                    for (int i = 0; i < cf.length; i++) cf[i] = (float) c[i];
                    groupSuccess = org.bytedeco.pytorch.global.torch.tensor(cf);
                }
                return new Surrogate(
                        PolicyKernel.gapo(newTokenLogprobs, oldTokenLogprobs, advantages,
                                responseMask, groupSuccess, groupSize, epsLo, epsMaxHi, eps),
                        false);
            }
            case "gmpo": {
                requireTokenLogprobs(newTokenLogprobs, oldTokenLogprobs, "GMPO");
                return new Surrogate(
                        PolicyKernel.gmpo(newTokenLogprobs, oldTokenLogprobs, advantages,
                                responseMask, grpoConfig.gmpoLogClipRange(), eps),
                        false);
            }
            case "sapo": {
                requireTokenLogprobs(newTokenLogprobs, oldTokenLogprobs, "SAPO");
                return new Surrogate(
                        PolicyKernel.sapo(newTokenLogprobs, oldTokenLogprobs, advantages,
                                responseMask, grpoConfig.sapoGateBeta(), eps),
                        false);
            }
            case "cispo": {
                requireTokenLogprobs(newTokenLogprobs, oldTokenLogprobs, "CISPO");
                // CISPO works at the token level: the sequence-level advantage
                // is broadcast to the tokens.
                Tensor tokenAdv = advantages.unsqueeze(1).expand(
                        new long[]{advantages.size(0), newTokenLogprobs.size(1)});
                return new Surrogate(
                        PolicyKernel.cispo(newTokenLogprobs, oldTokenLogprobs, tokenAdv,
                                responseMask, grpoConfig.epsilon(),
                                (grpoConfig.epsilonHigh() > 0.0
                                        && grpoConfig.epsilonHigh() != grpoConfig.epsilon())
                                        ? grpoConfig.epsilonHigh() : grpoConfig.epsilon(),
                                grpoConfig.cispoWeightPower(), eps),
                        false);
            }
            case "gdpo": {
                // The GDPO advantage is computed per reward; the surrogate is
                // the DPO-style log-sigmoid on the normalised advantage.
                Tensor gdpoAdv = PolicyKernel.gdpoAdvantage(rewards, groupSize,
                        grpoConfig.gdpoRewardWeights(), eps);
                return new Surrogate(
                        PolicyKernel.grpoWithAdvantages(newLogprobs, gdpoAdv,
                                grpoConfig.beta(), refLogprobs, grpoConfig.klEstimatorName()),
                        true);
            }
            default:
                throw new IllegalArgumentException("unknown online-RL algorithm: " + algo);
        }
    }

    /** Whether the algorithm needs the per-token log-probabilities. */
    private static boolean needsTokenLogprobs(String algo) {
        return "gspo".equals(algo) || "gmpo".equals(algo)
                || "sapo".equals(algo) || "cispo".equals(algo)
                || "abc_grpo".equals(algo) || "gapo".equals(algo);
    }

    /** Converts a 1-D tensor into a double array. */
    private static double[] toDoubleArray(Tensor t) {
        if (t == null || !t.defined()) return new double[0];
        long n = t.numel();
        double[] out = new double[(int) n];
        for (int i = 0; i < n; i++) {
            out[i] = t.select(0, i).item_double();
        }
        return out;
    }

    private static void requireTokenLogprobs(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                                             String algo) {
        if (newTokenLogprobs == null || !newTokenLogprobs.defined()) {
            throw new IllegalArgumentException(
                    "the " + algo + " loss requires the per-token log-probabilities; "
                    + "the batch must carry 'input_ids'/'labels' or 'token_logprobs'");
        }
        if (oldTokenLogprobs == null || !oldTokenLogprobs.defined()) {
            throw new IllegalArgumentException(
                    "the " + algo + " loss requires the rollout's per-token "
                    + "log-probabilities ('old_token_logprobs')");
        }
    }

    /**
     * Selects the rows of a {@code [N]} or {@code [N, T]} tensor.
     *
     * <p>Used by the dynamic-sampling filter, which keeps only the
     * non-degenerate groups.</p>
     */
    private static Tensor selectRows(Tensor t, int[] indices) {
        if (t == null || !t.defined() || indices == null || indices.length == 0) return t;
        long[] idx = new long[indices.length];
        for (int i = 0; i < indices.length; i++) idx[i] = indices[i];
        // ★ The index tensor must live on the SAME device as the source
        //   tensor, otherwise the index_select fails with a device mismatch.
        org.bytedeco.pytorch.TensorOptions opts =
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Long)
                        .device(new org.bytedeco.pytorch.DeviceOptional(t.device()));
        org.bytedeco.pytorch.Tensor index = org.bytedeco.pytorch.global.torch.tensor(idx, opts);
        return t.index_select(0, index);
    }

    /** Reward scaling variants. */
    private static Tensor scaleRewards(Tensor rewards, String mode, int groupSize) {
        if ("group".equalsIgnoreCase(mode)) {
            long n = rewards.size(0);
            if (n % groupSize != 0) {
                return batchScale(rewards);
            }
            Tensor reshaped = rewards.reshape(n / groupSize, groupSize);
            Tensor mean = reshaped.mean(new long[]{1}, true,new ScalarTypeOptional());
            Tensor std = reshaped.std(new long[]{1}, true).add(new Scalar(1e-8));
            return reshaped.sub(mean).div(std).reshape(n);
        }
        return batchScale(rewards);
    }

    private static Tensor batchScale(Tensor rewards) {
        Tensor mean = rewards.mean();
        Tensor std = rewards.std().add(new Scalar(1e-8));
        return rewards.sub(mean).div(std);
    }

    private static Tensor whiten(Tensor x) {
        Tensor mean = x.mean();
        Tensor std = x.std().add(new Scalar(1e-8));
        return x.sub(mean).div(std);
    }

    public static Tensor groupNormalizeAdvantages(Tensor rewards, int groupSize) {
        return GRPOLoss.groupNormalize(rewards, groupSize);
    }

    private static void freeze(Module m) {
        TensorVector pv = m.parameters();
        for (long i = 0, n = pv.size(); i < n; i++) {
            Tensor p = pv.get(i);
            if (p != null && !p.isNull() && p.defined()) {
                p.requires_grad_(false);
            }
        }
        m.eval();
    }

    private static Tensor orElse(Tensor a, Tensor b) {
        return a != null && a.defined() ? a : b;
    }

    private static boolean hasKey(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        return t != null && t.defined();
    }

    private static Tensor require(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        if (t == null || !t.defined()) {
            throw new IllegalArgumentException("batch missing required key: " + key);
        }
        return t;
    }

    @Override
    public void close() {
        if (closed) return;
        closed = true;
        super.close();
        System.out.printf("[GRPOTrainer] Closed: trainingSteps=%d%n", numTrainingSteps);
    }

    public boolean isClosed() { return closed; }
}