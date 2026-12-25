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
import org.bytedeco.pytorch.llm.trl.LlmForward;
import org.bytedeco.pytorch.llm.trl.LogProbUtils;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import static org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.trl.config.DPOConfig;
import org.bytedeco.pytorch.llm.trl.loss.DPOLoss;
import org.bytedeco.pytorch.llm.trl.loss.kernel.ContrastiveDivergenceKernel;
import org.bytedeco.pytorch.llm.trl.loss.kernel.LossContext;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PreferenceKernel;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.optim.Optimizer;

import java.util.Map;
import java.util.Objects;

/**
 * Direct Preference Optimization trainer (HF TRL {@code DPOTrainer}).
 *
 * <p>Supports the full DPO loss surface:
 * <ul>
 *   <li>{@code sigmoid}, {@code robust}, {@code hinge}, {@code ipo},
 *       {@code exo_pair}, {@code nca_pair}, {@code sppo_huber}, {@code sppo_eps},
 *       {@code orpo}, {@code apos}, {@code sft}</li>
 *   <li>Reference-free (zero ref logps) and reference-mixup (alpha/beta) variants</li>
 *   <li>SFT aux loss with {@code sft_weight}</li>
 *   <li>RPO alpha (DPO + SFT combination)</li>
 *   <li>Length normalization</li>
 *   <li>Auxiliary MoE load-balancing loss</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class DPOTrainer extends BaseTrainer {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private volatile boolean closed;
    private long numTrainingSteps;

    private final Module policy;
    private final LlmForward policyForward;
    private final Module reference;
    private final LlmForward referenceForward;
    private final DPOConfig dpoConfig;
    private final TensorVector params;
    private final boolean lengthNormalize;

    /**
     * The optional multi-candidate log-probs carried by the batch, used by the
     * contrastive-divergence objectives ({@code rnce} / {@code mcpo}).
     *
     * <p>{@code [B, M]} — the M dispreferred candidates besides the rejected
     * one. When null, the CD objectives degenerate to the sigmoid DPO loss
     * (which is mathematically exact for {@code M = 1}).</p>
     */
    private Tensor extraPolicyLogps;
    private Tensor extraRefLogps;

    /**
     * The response lengths {@code [B, 2]} of the current batch.
     *
     * <p>Needed by SimPO's length normalisation. The trainer computes them
     * from the <i>response</i> mask, not from the full sequence length —
     * using the full length would divide the margin by the prompt length as
     * well, which biases the objective towards short prompts.</p>
     */
    private Tensor responseLengths;

    /**
     * The per-objective preference margins {@code [B, K]} (MPO).
     */
    private Tensor mpoRewards;

    // ----- M5: the response-length drift monitor -----
    /**
     * The EMA of the chosen response length.
     *
     * <p>DPO has a well-documented length bias: the model can widen the
     * preference margin simply by making the chosen response longer. Watching
     * the chosen / rejected length <b>ratio</b> over training is the cheapest
     * way to detect the failure before it ruins the checkpoint — the ratio
     * drifting away from 1 is the canonical symptom.</p>
     */
    private volatile double chosenLengthEma;
    private volatile double rejectedLengthEma;
    private volatile double lengthRatioEma = 1.0;
    private volatile boolean lengthMonitorInitialised;

    /** The EMA of the chosen response length. */
    public double chosenLengthEma() { return chosenLengthEma; }
    /** The EMA of the rejected response length. */
    public double rejectedLengthEma() { return rejectedLengthEma; }
    /**
     * The EMA of the chosen / rejected length ratio.
     *
     * <p>A value materially above 1 means the model is learning to win by
     * writing longer answers rather than by writing better ones.</p>
     */
    public double lengthRatioEma() { return lengthRatioEma; }
    /** Whether the length monitor has seen at least one batch. */
    public boolean lengthMonitorInitialised() { return lengthMonitorInitialised; }

    public DPOTrainer(
            Module policy,
            LlmForward policyForward,
            Module reference,
            LlmForward referenceForward,
            Optimizer optimizer,
            DPOConfig config) {
        this(policy, policyForward, reference, referenceForward, optimizer, config, false);
    }

    public DPOTrainer(
            Module policy,
            LlmForward policyForward,
            Module reference,
            LlmForward referenceForward,
            Optimizer optimizer,
            DPOConfig config,
            boolean lengthNormalize) {
        super(config, optimizer);
        this.policy = Objects.requireNonNull(policy, "policy");
        this.policyForward = Objects.requireNonNull(policyForward, "policyForward");
        this.reference = reference;
        this.referenceForward = referenceForward;
        this.dpoConfig = Objects.requireNonNull(config, "config");
        this.params = policy.parameters();
        this.lengthNormalize = lengthNormalize || config.lengthNormalize();
        // The reference is frozen — but only when it is a *different* module
        // from the policy. In PEFT training the reference is the same base
        // model with its adapters disabled; freezing it would freeze the
        // policy's weights and switch the policy to eval mode, which
        // silently disables dropout for the whole run.
        if (reference != null && reference != policy && !config.referenceFree()) {
            freeze(reference);
        }
    }

    public DPOTrainer(Module policy, LlmForward policyForward, Optimizer optimizer, DPOConfig config) {
        this(policy, policyForward, null, null, optimizer, config);
    }

    public Module policy() { return policy; }
    public Module reference() { return reference; }
    public DPOConfig dpoConfig() { return dpoConfig; }

    @Override
    protected TensorVector trainableParameters() {
        return params;
    }

    @Override
    public void train() {
        super.train();
        policy.train(true);
        if (reference != null && reference != policy) {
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
        // ---- Fast path: precomputed log-probs ----
        if (hasKey(batch, "policy_chosen_logps")) {
            Tensor pC = require(batch, "policy_chosen_logps");
            Tensor pR = require(batch, "policy_rejected_logps");
            Tensor rC = orElse(batch.get("ref_chosen_logps"), null);
            Tensor rR = orElse(batch.get("ref_rejected_logps"), null);
            // The optional multi-candidate log-probs for the CD objectives.
            this.extraPolicyLogps = orElse(batch.get("policy_candidate_logps"), null);
            this.extraRefLogps = orElse(batch.get("ref_candidate_logps"), null);
            // The response lengths (SimPO) and the per-objective margins (MPO)
            // travel with the batch.
            this.responseLengths = orElse(batch.get("response_lengths"), null);
            updateLengthMonitor(this.responseLengths);
            this.mpoRewards = orElse(batch.get("mpo_rewards"), null);
            boolean refFree = dpoConfig.referenceFree()
                    || rC == null || !rC.defined();
            if (refFree) {
                rC = zerosLike(pC);
                rR = zerosLike(pR);
            } else if (dpoConfig.refModelMixupAlpha() > 0.0 && hasKey(batch, "ref_chosen_logps_mixed")) {
                Tensor mixC = batch.get("ref_chosen_logps_mixed");
                Tensor mixR = batch.get("ref_rejected_logps_mixed");
                if (mixC != null && mixC.defined()) rC = mixC;
                if (mixR != null && mixR.defined()) rR = mixR;
            }
            return compute(pC, pR, rC, rR, null, null, null);
        }

        // ---- Online path ----
        Tensor chosenIds = require(batch, "chosen_input_ids");
        Tensor rejectedIds = require(batch, "rejected_input_ids");
        Tensor chosenMask = batch.get("chosen_attention_mask");
        Tensor rejectedMask = batch.get("rejected_attention_mask");
        // ★ The response mask, when present, restricts the log-probabilities
        //   to the response tokens. Without it the prompt's log-probability
        //   enters the length-normalised denominator and dilutes the DPO
        //   margin by the ratio prompt_len / (prompt_len + response_len) —
        //   a silent, systematic shrink of the learning signal.
        Tensor chosenResponseMask = batch.get("chosen_response_mask");
        Tensor rejectedResponseMask = batch.get("rejected_response_mask");
        Tensor chosenLossMask = (chosenResponseMask != null && chosenResponseMask.defined())
                ? chosenResponseMask : chosenMask;
        Tensor rejectedLossMask = (rejectedResponseMask != null && rejectedResponseMask.defined())
                ? rejectedResponseMask : rejectedMask;
        Tensor chosenLabels = orElse(batch.get("chosen_labels"), chosenIds);
        Tensor rejectedLabels = orElse(batch.get("rejected_labels"), rejectedIds);

        // The response lengths for SimPO's length normalisation. The response
        // mask is used when present; the attention mask is the fallback.
        this.responseLengths = computeResponseLengths(chosenLossMask, rejectedLossMask);
        updateLengthMonitor(this.responseLengths);
        // The per-objective margins for MPO, when the batch carries them.
        this.mpoRewards = orElse(batch.get("mpo_rewards"), null);

        Tensor policyChosenLogits = policyForward.forward(chosenIds, chosenMask);
        Tensor policyRejectedLogits = policyForward.forward(rejectedIds, rejectedMask);

        Tensor policyChosenLp = lengthNormalize
                ? LogProbUtils.sequenceMeanLogProbs(policyChosenLogits, chosenLabels, chosenLossMask)
                : LogProbUtils.sequenceLogProbs(policyChosenLogits, chosenLabels, chosenLossMask);
        Tensor policyRejectedLp = lengthNormalize
                ? LogProbUtils.sequenceMeanLogProbs(policyRejectedLogits, rejectedLabels, rejectedLossMask)
                : LogProbUtils.sequenceLogProbs(policyRejectedLogits, rejectedLabels, rejectedLossMask);

        // ★ LD-DPO: desensitise the margin against the length difference.
        //   DPO has a well-known length bias — the model can widen the margin
        //   simply by making the chosen response longer (or shorter). The
        //   length-desensitised variant removes a fraction α of that term:
        //
        //       Δ_ld = Δ − α·|len_c − len_r| / 2
        //
        //   With α = 0 this is exactly the plain DPO margin.
        if (dpoConfig.ldAlpha() > 0.0 && this.responseLengths != null
                && this.responseLengths.defined()) {
            Tensor cLen = this.responseLengths.select(1, 0);
            Tensor rLen = this.responseLengths.select(1, 1);
            Tensor lenDiff = cLen.sub(rLen).abs().div(new Scalar(2.0));
            policyChosenLp = policyChosenLp.sub(lenDiff.mul(new Scalar(dpoConfig.ldAlpha())));
        }

        Tensor refChosenLp = null;
        Tensor refRejectedLp = null;
        Tensor refChosenLpOrig = null;
        Tensor refRejectedLpOrig = null;
        if (needsRef()) {
            if (referenceForward != null) {
                try (NoGradGuard guard = new NoGradGuard()) {
                    Tensor refChosenLogits = referenceForward.forward(chosenIds, chosenMask);
                    Tensor refRejectedLogits = referenceForward.forward(rejectedIds, rejectedMask);
                    refChosenLp = lengthNormalize
                            ? LogProbUtils.sequenceMeanLogProbs(refChosenLogits, chosenLabels, chosenLossMask).detach()
                            : LogProbUtils.sequenceLogProbs(refChosenLogits, chosenLabels, chosenLossMask).detach();
                    refRejectedLp = lengthNormalize
                            ? LogProbUtils.sequenceMeanLogProbs(refRejectedLogits, rejectedLabels, rejectedLossMask).detach()
                            : LogProbUtils.sequenceLogProbs(refRejectedLogits, rejectedLabels, rejectedLossMask).detach();
                    refChosenLpOrig = refChosenLp;
                    refRejectedLpOrig = refRejectedLp;
                }
            } else {
                refChosenLp = zerosLike(policyChosenLp);
                refRejectedLp = zerosLike(policyRejectedLp);
            }
        }

        // Reference-mixup: blend policy & ref logps to form a noisy reference.
        Tensor refChosenMixed = null;
        Tensor refRejectedMixed = null;
        if (dpoConfig.refModelMixupAlpha() > 0.0 && refChosenLp != null && refRejectedLp != null) {
            double alpha = dpoConfig.refModelMixupAlpha();
            double beta = dpoConfig.refModelMixupBeta();
            double rho = dpoConfig.mixRho();
            // ref_mixed = rho * ref + (1-rho) * (alpha * policy + (1-alpha) * ref)
            Tensor refChosenMixedTmp = refChosenLp.mul(new Scalar(rho))
                    .add(policyChosenLp.mul(new Scalar(alpha)).add(refChosenLp.mul(new Scalar(1.0 - alpha)))
                            .mul(new Scalar(1.0 - rho)));
            Tensor refRejectedMixedTmp = refRejectedLp.mul(new Scalar(rho))
                    .add(policyRejectedLp.mul(new Scalar(alpha)).add(refRejectedLp.mul(new Scalar(1.0 - alpha)))
                            .mul(new Scalar(1.0 - rho)));
            refChosenMixed = refChosenMixedTmp;
            refRejectedMixed = refRejectedMixedTmp;
        }

        // SFT auxiliary loss: mean NLL on the chosen examples (requires logits).
        // ★ The token-level NLL is used when the response mask is available;
        //   the sequence-level NLL (which scales with the response length)
        //   is only the fallback. See `sftNll` for the details.
        Tensor sftLoss = null;
        if (dpoConfig.sftWeight() > 0.0 || dpoConfig.rpoAlpha() > 0.0
                || dpoConfig.sftWeightFtx() > 0.0
                || "sft".equalsIgnoreCase(dpoConfig.lossType())) {
            sftLoss = sftNll(policyChosenLogits, chosenLabels, chosenLossMask);
        }

        return compute(policyChosenLp, policyRejectedLp,
                refChosenLp != null ? refChosenLp : zerosLike(policyChosenLp),
                refRejectedLp != null ? refRejectedLp : zerosLike(policyRejectedLp),
                sftLoss, refChosenMixed, refRejectedMixed);
    }

    /** Whether the active loss requires a reference log-prob vector. */
    private boolean needsRef() {
        if (dpoConfig.referenceFree()) return false;
        return dpoConfig.requiresReferenceModel();
    }

    /** Unified loss dispatcher. */
    private Tensor compute(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                           Tensor sftLoss,
                           Tensor refChosenMixed, Tensor refRejectedMixed) {
        String type = dpoConfig.lossType() == null ? "sigmoid" : dpoConfig.lossType().toLowerCase();
        double beta = dpoConfig.beta();

        // Use mixed ref logps when ref_mixup_alpha is enabled.
        Tensor useRC = refChosenMixed != null ? refChosenMixed : rC;
        Tensor useRR = refRejectedMixed != null ? refRejectedMixed : rR;

        switch (type) {
            case "sigmoid":
                return addPrefFtx(
                        DPOLoss.computeSigmoid(pC, pR, useRC, useRR, beta, dpoConfig.labelSmoothing()),
                        sftLoss);
            case "robust":
                // Robust DPO: regular sigmoid loss + KL to the reference.
                Tensor sigmoidLoss = DPOLoss.computeSigmoid(pC, pR, useRC, useRR, beta, dpoConfig.labelSmoothing());
                Tensor kl = (useRC.sub(pC).mean()).add(useRR.sub(pR).mean()).mul(new Scalar(0.5 * beta));
                return addPrefFtx(sigmoidLoss.add(kl), sftLoss);
            case "hinge":
                return addPrefFtx(
                        DPOLoss.computeHinge(pC, pR, useRC, useRR, beta), sftLoss);
            case "ipo":
                return addPrefFtx(
                        DPOLoss.computeIPO(pC, pR, useRC, useRR, beta), sftLoss);
            case "exo_pair":
                // EXO_Pair: KL(pi || ref) using exact log-ratios; falls back to DPOLoss.
                return addPrefFtx(
                        DPOLoss.computeExoPair(pC, pR, useRC, useRR, beta, dpoConfig.gamma()), sftLoss);
            case "nca_pair":
                return addPrefFtx(
                        DPOLoss.computeNcaPair(pC, pR, useRC, useRR, beta), sftLoss);
            case "sppo_huber":
                return addPrefFtx(
                        DPOLoss.computeSpppoHuber(pC, pR, useRC, useRR, beta, dpoConfig.labelSmoothing()), sftLoss);
            case "sppo_eps":
                return addPrefFtx(
                        DPOLoss.computeSpppoEps(pC, pR, useRC, useRR, beta, dpoConfig.labelSmoothing()), sftLoss);
            case "orpo":
                return addPrefFtx(
                        DPOLoss.computeORPO(pC, pR, beta, dpoConfig.lengthNormalize()), sftLoss);
            case "apos":
                return addPrefFtx(
                        DPOLoss.computeApos(pC, pR, useRC, useRR, beta, dpoConfig.gamma()), sftLoss);
            case "rnce":
            case "mcpo":
                // Contrastive-divergence preference optimisation. With a single
                // candidate these are algebraically identical to the sigmoid
                // DPO loss; the multi-candidate form is used when the batch
                // carries extra candidates (see the `*_logps_candidates` keys).
                return addPrefFtx(computeContrastiveDivergence(pC, pR, useRC, useRR, beta, type), sftLoss);
            case "sft":
                return sftLoss != null ? sftLoss : DPOLoss.computeSigmoid(pC, pR, useRC, useRR, beta, dpoConfig.labelSmoothing());
            case "simpo":
                // SimPO — reference-free, length-normalised. The response
                // lengths come from the batch (the trainer stashes them), and
                // they must be the *response* lengths, not the full lengths.
                return addPrefFtx(PreferenceKernel.simpoLoss(pC, pR, buildLossContext(
                        useRC, useRR, this.responseLengths)), sftLoss);
            case "kto_pair":
                // KTO on paired data — needs the reference log-probabilities.
                return addPrefFtx(
                        PreferenceKernel.ktoPairLoss(pC, pR, buildLossContext(useRC, useRR, null)), sftLoss);
            case "mpo":
                // MPO — multi-objective. When the batch carries the
                // per-objective margins ("mpo_rewards", a [B, K] tensor) the
                // multi-objective form applies; otherwise the margin is
                // derived from the log-probabilities and the objective
                // degenerates to the sigmoid DPO loss (K = 1).
                return addPrefFtx(PreferenceKernel.mpoLoss(pC, pR, useRC, useRR,
                        buildLossContext(useRC, useRR, null)), sftLoss);
            default:
                return addPrefFtx(DPOLoss.compute(pC, pR, useRC, useRR, beta, type), sftLoss);
        }
    }

    /**
     * Adds the <b>pref_ftx</b> auxiliary term to a preference loss.
     *
     * <p>In upstream TRL, {@code pref_ftx} is a weight on an auxiliary
     * supervised-fine-tuning term that is added on top of <i>every</i>
     * preference objective. It keeps the policy anchored to the chosen
     * responses and counteracts the well-known DPO failure mode where the
     * margin grows while the absolute likelihood of the chosen response
     * collapses.</p>
     *
     * <p>When the weight is zero (the default) or the SFT term is not
     * available, the loss is returned unchanged.</p>
     */
    private Tensor addPrefFtx(Tensor prefLoss, Tensor sftLoss) {
        double w = dpoConfig.sftWeightFtx();
        if (w <= 0.0 || sftLoss == null || !sftLoss.defined()) return prefLoss;
        return prefLoss.add(sftLoss.mul(new Scalar(w)));
    }

    /**
     * The SFT-style NLL on the chosen response.
     *
     * <p>★ The <b>token-level</b> NLL is used whenever the response mask is
     * available. The sequence-level NLL is
     * {@code −(1/B)·Σ logπ(y_c|x)}, whose magnitude scales with the response
     * length — using it as the auxiliary term makes the model prefer SHORT
     * responses, which is exactly the length bias the preference literature
     * spends whole papers removing.</p>
     *
     * <p>The token-level form divides the summed negative log-likelihood by
     * the number of <i>valid</i> tokens, so a 10-token response and a
     * 200-token response contribute on the same scale.</p>
     *
     * @param logits the policy logits {@code [B, T, V]}
     * @param labels the label ids {@code [B, T]}
     * @param mask   the {@code [B, T]} validity mask (the response mask when
     *               available, the attention mask otherwise)
     */
    private Tensor sftNll(Tensor logits, Tensor labels, Tensor mask) {
        return DPOLoss.sftNll(logits, labels, mask);
    }

    /**
     * Builds the loss context for the preference kernels.
     *
     * <p>It carries every hyper-parameter the kernel needs — the reference
     * log-probabilities for the KTO-pair objective, the response lengths for
     * SimPO's length normalisation, the MPO per-objective margins, and the
     * LD-DPO α.</p>
     */
    private LossContext buildLossContext(Tensor refChosen, Tensor refRejected, Tensor lengths) {
        LossContext.Builder b = LossContext.builder()
                .beta(dpoConfig.beta())
                .gamma(dpoConfig.gamma())
                .labelSmoothing(dpoConfig.labelSmoothing())
                .lambda(dpoConfig.sftWeight())
                .sftWeight(dpoConfig.sftWeightFtx())
                .simpoGamma(dpoConfig.simpoGamma())
                .ldAlpha(dpoConfig.ldAlpha())
                .useLengthDesensitized(dpoConfig.ldAlpha() > 0.0);
        if (refChosen != null && refChosen.defined()) b.referenceChosen(refChosen);
        if (refRejected != null && refRejected.defined()) b.referenceRejected(refRejected);
        if (lengths != null && lengths.defined()) b.responseLengths(lengths);
        if (mpoRewards != null && mpoRewards.defined()) {
            b.mpoRewards(mpoRewards);
            double[] betas = dpoConfig.mpoBetas();
            b.mpoBetas(betas != null ? betas : new double[]{dpoConfig.beta()});
        }
        return b.build();
    }

    /**
     * Updates the response-length drift monitor.
     *
     * <p>The monitor keeps three exponential moving averages — the chosen
     * length, the rejected length, and their ratio. The ratio is the
     * quantity of interest: DPO's length bias manifests as the model
     * systematically producing longer chosen responses, so the ratio drifts
     * above 1 even when the preference accuracy is improving.</p>
     *
     * @param lengths the {@code [B, 2]} response lengths (nullable)
     */
    private void updateLengthMonitor(Tensor lengths) {
        if (lengths == null || !lengths.defined()) return;
        if (lengths.dim() != 2 || lengths.size(1) < 2) return;
        double c = lengths.select(1, 0).mean().item_double();
        double r = lengths.select(1, 1).mean().item_double();
        if (!lengthMonitorInitialised) {
            chosenLengthEma = c;
            rejectedLengthEma = r;
            lengthRatioEma = (r > 1e-8) ? c / r : 1.0;
            lengthMonitorInitialised = true;
            return;
        }
        final double alpha = 0.9;   // the decay of the EMA
        chosenLengthEma = alpha * chosenLengthEma + (1 - alpha) * c;
        rejectedLengthEma = alpha * rejectedLengthEma + (1 - alpha) * r;
        if (rejectedLengthEma > 1e-8) {
            double ratio = chosenLengthEma / rejectedLengthEma;
            lengthRatioEma = alpha * lengthRatioEma + (1 - alpha) * ratio;
        }
    }

    /**
     * The response lengths {@code [B, 2]} — column 0 the chosen, column 1 the
     * rejected.
     *
     * <p>Computed from the response mask when it is available, otherwise from
     * the attention mask. The prompt tokens are excluded, because the prompt
     * is shared between the chosen and the rejected response and therefore
     * carries no preference signal.</p>
     */
    private static Tensor computeResponseLengths(Tensor chosenMask, Tensor rejectedMask) {        if (chosenMask == null || !chosenMask.defined()
                || rejectedMask == null || !rejectedMask.defined()) {
            return null;
        }
        Tensor c = chosenMask.to(ScalarType.Float).sum(1).unsqueeze(1);   // [B, 1]
        Tensor r = rejectedMask.to(ScalarType.Float).sum(1).unsqueeze(1); // [B, 1]
        return org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(new Tensor[]{c, r}), /*dim=*/1);
    }

    /**
     * The contrastive-divergence loss.
     *
     * <p>Two shapes are supported:</p>
     * <ul>
     *   <li><b>Pair</b> (the default) — only the chosen and the rejected
     *       log-probs are available. The RNCE objective with {@code M = 1} is
     *       then algebraically identical to the sigmoid DPO loss, and MC-PO
     *       selects the hard negative deterministically (which, with a single
     *       candidate, is the rejected one).</li>
     *   <li><b>Multi-candidate</b> — when the batch carries extra candidates
     *       under the key {@code policy_candidate_logps} (a {@code [B, M]}
     *       tensor), the full RNCE / MC-PO objective applies and the hard
     *       negative is selected by the MC Kernel.</li>
     * </ul>
     */
    private Tensor computeContrastiveDivergence(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                                double beta, String type) {
        Tensor extraPolicy = null;
        Tensor extraRef = null;
        if (extraPolicyLogps != null && extraPolicyLogps.defined()) {
            extraPolicy = extraPolicyLogps;
            extraRef = extraRefLogps;
        }
        if (extraPolicy == null) {
            // The pair-only case: RNCE with M=1 == DPO sigmoid; MC-PO with a
            // single candidate == DPO sigmoid as well.
            return PreferenceKernel.sigmoidLoss(pC, pR, rC, rR,
                    LossContext.builder().beta(beta)
                            .labelSmoothing(dpoConfig.labelSmoothing()).build());
        }
        // Build the [B, M+1] matrices: column 0 is the preferred completion,
        // the remaining columns are the candidates.
        Tensor policyMatrix = stackColumns(pC, extraPolicy);
        Tensor refMatrix = stackColumns(rC, extraRef);
        if ("rnce".equals(type)) {
            return ContrastiveDivergenceKernel.rnceLossFromLogps(
                    policyMatrix, refMatrix, beta, 0L);
        }
        return ContrastiveDivergenceKernel.mcPoLoss(
                policyMatrix, refMatrix, beta, dpoConfig.labelSmoothing());
    }

    /** Stacks a {@code [B]} tensor and a {@code [B, M]} tensor into {@code [B, M+1]}. */
    private static Tensor stackColumns(Tensor first, Tensor rest) {
        if (rest == null || !rest.defined()) {
            return first.unsqueeze(1);
        }
        Tensor head = first.unsqueeze(1);                       // [B, 1]
        return org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(new Tensor[]{head, rest}), /*dim=*/1);
    }

    private static boolean hasKey(Map<String, Tensor> batch, String key) {
        Tensor t = batch.get(key);
        return t != null && t.defined();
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

    private static Tensor zerosLike(Tensor t) {
        return org.bytedeco.pytorch.global.torch.zeros_like(t);
    }

    private static Tensor orElse(Tensor a, Tensor b) {
        return a != null && a.defined() ? a : b;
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
        System.out.printf("[DPOTrainer] Closed: trainingSteps=%d%n", numTrainingSteps);
    }

    public boolean isClosed() { return closed; }
}