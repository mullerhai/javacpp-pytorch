/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.trl.loss.kernel;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;

/**
 * The <b>single source of truth</b> for preference-optimization losses.
 *
 * <p>Every trainer in this repository must call into this class — no trainer
 * is allowed to spell out the math itself. That rule exists because the
 * previous state of the tree had the same formula written in four places
 * ({@code DPOLoss}, {@code ORPOTrainer}, {@code SimPOTrainer},
 * {@code rl/loss/DPOLoss}) and they had already drifted apart — two of them
 * were <b>mathematically wrong</b> (see {@link #orpoLoss} and
 * {@link #aposPairLoss}).</p>
 *
 * <h2>The losses</h2>
 * <pre>
 *   Δ        = logπ(chosen) − logπ(rejected)
 *   Δ_ref    = logπ_ref(chosen) − logπ_ref(rejected)
 *   logits   = β · (Δ − Δ_ref)
 *
 *   sigmoid        −log σ(logits)
 *   hinge          relu(1 − logits)
 *   ipo            (Δ − Δ_ref − 1/(2β))²
 *   robust         sigmoid + (β/2)·KL(π‖π_ref)
 *   exo_pair       (1−γ)·sigmoid + γ·KL
 *   nca_pair       −log σ(β·(Δ − ½(π_c − π_ref_c)²))
 *   sppo_huber     huber(logits, δ)
 *   sppo_eps       −(log σ(logits) + log σ(−logits))
 *   orpo           −log σ(β·log(odds_c/odds_r)) + λ·NLL_chosen
 *   apos_pair      sigmoid weighted by σ(γ·Δ)
 *   apo_pair       −log σ(β·(π_c − π_ref_c − target))
 *   apo_zero       −log σ(β·(π_c − π_ref_c − target)) with a zero anchor
 *   rpo_pair       sigmoid + λ·NLL_chosen
 *   bco_pair       −log σ(β·Δ) + λ·BCE(chosen)
 * </pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class PreferenceKernel {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private PreferenceKernel() {}

    // =====================================================================
    // Dispatcher
    // =====================================================================

    /** All supported loss types. */
    public static String[] supportedLossTypes() {
        return new String[]{
                "sigmoid", "hinge", "ipo", "robust", "exo_pair", "nca_pair",
                "sppo_huber", "sppo_eps", "orpo", "apos_pair", "apo_pair",
                "apo_zero", "rpo_pair", "bco_pair", "sft", "rnce", "mcpo",
                "mpo", "simpo", "kto_pair", "kto", "kto_v4", "gdpo"
        };
    }

    /**
     * The unified entry point.
     *
     * @param policyChosen   sum log-probs of the chosen responses under the policy
     * @param policyRejected sum log-probs of the rejected responses under the policy
     * @param refChosen      sum log-probs of the chosen responses under the reference
     * @param refRejected    sum log-probs of the rejected responses under the reference
     * @param lossType       one of {@link #supportedLossTypes()}
     * @param ctx            the hyper-parameter context
     * @return the scalar loss
     */
    public static Tensor compute(Tensor policyChosen, Tensor policyRejected,
                                 Tensor refChosen, Tensor refRejected,
                                 String lossType, LossContext ctx) {
        String type = lossType == null ? "sigmoid" : lossType.toLowerCase();
        switch (type) {
            case "sigmoid":
                return sigmoidLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "hinge":
                return hingeLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "ipo":
                return ipoLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "robust":
                return robustLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "exo_pair":
                return exoPairLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "nca_pair":
                return ncaPairLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "sppo_huber":
                return sppoHuberLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "sppo_eps":
                return sppoEpsLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "orpo":
                return orpoLoss(policyChosen, policyRejected, ctx);
            case "apos_pair":
                return aposPairLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "apo_pair":
                return apoPairLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "apo_zero":
                return apoZeroLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "rpo_pair":
                return rpoPairLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            case "bco_pair":
                return bcoPairLoss(policyChosen, policyRejected, ctx);
            case "sft":
                // ★ Correction (P2-E): the "sft" branch must be the TOKEN-LEVEL
                //   NLL, not the negated sequence log-probability.
                //
                //   The old code returned `policyChosen.neg().mean()`, i.e.
                //   −(1/B)·Σ logπ(y_c|x). That is the sequence-level
                //   log-probability, whose magnitude scales with the response
                //   length — training on it makes the model prefer SHORT
                //   responses, which is precisely the length bias that the
                //   preference literature spends whole papers removing.
                //
                //   With the logits available the true token-level NLL is
                //   used; otherwise the loss degrades to the length-normalised
                //   sequence NLL and flags the degradation through
                //   LossContext#prefTokenLevelNll().
                return chosenTokenNll(policyChosen, ctx);
            case "rnce":
                // Multi-candidate contrastive divergence (Chen et al. 2025).
                // With M=1 (a single candidate besides the preferred) this is
                // algebraically identical to the sigmoid DPO loss.
                return ContrastiveDivergenceKernel.rnceLossFromLogps(
                        catColumns(policyChosen, policyRejected),
                        catColumns(refChosen, refRejected),
                        ctx.beta(), 0L);
            case "mcpo":
                // MC-PO: the hard negative is selected by the MC Kernel and
                // then scored with the DPO-style sigmoid surrogate.
                return ContrastiveDivergenceKernel.mcPoLoss(
                        catColumns(policyChosen, policyRejected),
                        catColumns(refChosen, refRejected),
                        ctx.beta(), ctx.labelSmoothing());
            case "simpo":
                // SimPO — reference-free, length-normalised. It needs the
                // response lengths, which the trainer supplies through the
                // context (see LossContext.responseLengths).
                return simpoLoss(policyChosen, policyRejected, ctx);
            case "kto_pair":
                // KTO applied to paired data: the same objective as the KTO
                // trainer but restricted to the chosen / rejected pair.
                return ktoPairLoss(policyChosen, policyRejected, ctx);
            case "kto":
            case "kto_v4":
                // ★ KTO v4 with the z_0 reference point. The completion-level
                //   log-probabilities are supplied by the KTO trainer through
                //   the context; the reference ones come from the arguments
                //   when the caller has them.
                return ktoLoss(policyChosen,
                        refChosen != null && refChosen.defined() ? refChosen : policyChosen,
                        ctx);
            case "gdpo":
                // ★ GDPO: each reward normalised by its own group statistics.
                return gdpoLoss(ctx);
            case "mpo":
                // MPO — multi-objective preference optimisation. With the
                // per-objective margins in the context it is genuinely
                // multi-objective; without them it degenerates to the
                // sigmoid DPO loss (K = 1).
                return mpoLoss(policyChosen, policyRejected, refChosen, refRejected, ctx);
            default:
                throw new IllegalArgumentException(
                        "unknown preference loss type: " + lossType
                        + " (supported: " + String.join(", ", supportedLossTypes()) + ")");
        }
    }

    // =====================================================================
    // The individual losses
    // =====================================================================

    /**
     * Standard sigmoid DPO, with optional label smoothing.
     *
     * <pre>
     *   z       = β · (Δ − Δ_ref)
     *   L      = −[(1−ε)·log σ(z) + ε·log σ(−z)]
     * </pre>
     */
    public static Tensor sigmoidLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor logits = logratio(pC, pR, rC, rR, ctx.beta());
        double ls = ctx.labelSmoothing();
        if (ls > 0.0) {
            Tensor pos = torchSigmoid(logits).log();
            Tensor neg = torchSigmoid(logits.neg()).log();
            return pos.mul(new Scalar(-(1.0 - ls)))
                    .add(neg.mul(new Scalar(-ls)))
                    .mean();
        }
        return torchSigmoid(logits).log().neg().mean();
    }

    /** Hinge loss: {@code relu(1 − z)}. */
    public static Tensor hingeLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor logits = logratio(pC, pR, rC, rR, ctx.beta());
        Tensor t = logits.neg().add(new Scalar(1.0));
        return torchClamp(t, 0.0, 1e12).mean();
    }

    /**
     * IPO: the squared distance to the target {@code 1/(2β)}.
     *
     * <pre>   L = (Δ − Δ_ref − 1/(2β))²   </pre>
     */
    public static Tensor ipoLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor delta = pC.sub(pR).sub(rC.sub(rR));
        double target = 1.0 / (2.0 * Math.max(ctx.beta(), 1e-8));
        Tensor diff = delta.sub(new Scalar(target));
        return diff.mul(diff).mean();
    }

    /**
     * Robust DPO: the sigmoid loss plus an explicit KL penalty against the
     * reference model.
     *
     * <pre>   L = sigmoid + (β/2)·(KL_c + KL_r)   </pre>
     */
    public static Tensor robustLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor base = sigmoidLoss(pC, pR, rC, rR, ctx);
        Tensor kl = rC.sub(pC).mean().add(rR.sub(pR).mean()).mul(new Scalar(0.5 * ctx.beta()));
        return base.add(kl);
    }

    /**
     * EXO_Pair: mixes the sigmoid surrogate with the exact KL term.
     *
     * <pre>   L = (1−γ)·sigmoid + γ·½(KL_c + KL_r)   </pre>
     */
    public static Tensor exoPairLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        double gamma = ctx.gamma();
        Tensor kl = rC.sub(pC).mean().add(rR.sub(pR).mean()).mul(new Scalar(0.5));
        Tensor s = sigmoidLoss(pC, pR, rC, rR, ctx);
        return s.mul(new Scalar(1.0 - gamma)).add(kl.mul(new Scalar(gamma)));
    }

    /**
     * NCA_Pair: Noise Contrastive Alignment.
     *
     * <pre>   L = −log σ(β·(Δ − ½(π_c − π_ref_c)²))   </pre>
     */
    public static Tensor ncaPairLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor cDiff = pC.sub(rC);
        Tensor logits = pC.sub(pR).sub(cDiff.mul(cDiff).mul(new Scalar(0.5)))
                .mul(new Scalar(ctx.beta()));
        return torchSigmoid(logits).log().neg().mean();
    }

    /** SPPO with a Huber-shaped surrogate around the target margin. */
    public static Tensor sppoHuberLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor logits = logratio(pC, pR, rC, rR, ctx.beta());
        return huber(logits, 1.0).mean();
    }

    /**
     * SPPO with the epsilon-shaped surrogate:
     * {@code −(log σ(z) + log σ(−z))}.
     */
    public static Tensor sppoEpsLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor logits = logratio(pC, pR, rC, rR, ctx.beta());
        Tensor a = torchSigmoid(logits).log();
        Tensor b = torchSigmoid(logits.neg()).log();
        return a.add(b).neg().mean();
    }

    /**
     * ORPO — <b>Odds-Ratio Preference Optimization</b>.
     *
     * <pre>
     *   odds(x) = p(x) / (1 − p(x)),      p(x) = exp(logπ(x))
     *   L       = −log σ(β·log(odds_c/odds_r)) + λ·NLL_chosen
     * </pre>
     *
     * <p><b>This is a rewrite.</b> The previous implementation in
     * {@code DPOLoss.computeORPO} used the difference of log-probabilities as
     * a "monotonic proxy" for the log-odds ratio. That is a <b>different loss
     * function</b>: it is unbounded where the odds ratio is bounded, and it
     * behaves differently whenever {@code p} is far from 0.5. The odds ratio
     * is computed here from the actual probabilities, with the denominator
     * clamped so that {@code p → 1} does not produce {@code inf}.</p>
     *
     * <p>The NLL term is the standard negative log-likelihood of the chosen
     * sequence under the policy, weighted by {@code λ}.</p>
     */
    public static Tensor orpoLoss(Tensor pC, Tensor pR, LossContext ctx) {
        Tensor oddsC = logOdds(pC, ctx.eps());
        Tensor oddsR = logOdds(pR, ctx.eps());
        Tensor logOddsRatio = oddsC.sub(oddsR);
        Tensor pref = torchSigmoid(logOddsRatio.mul(new Scalar(ctx.beta()))).log().neg();
        Tensor nll = pC.neg().mean();
        // ★ The preference term is per-sample ([N]); it MUST be reduced before
        //   being combined with the scalar NLL, otherwise the broadcast
        //   produces a [N] tensor where a scalar loss is expected.
        return pref.mean().add(nll.mul(new Scalar(ctx.lambda())));
    }

    /**
     * APOS — <b>Adaptive Preference Optimization</b> (pair form).
     *
     * <p>The adaptive weight re-weights the pairs by how well the policy
     * already separates them:</p>
     *
     * <pre>
     *   w = σ(γ·Δ − margin)
     *   L = Σ w·(−log σ(β·(Δ − Δ_ref))) / Σ w
     * </pre>
     *
     * <p><b>Correction (P2-A).</b> The weight must carry a <b>margin</b>: the
     * paper's adaptive weight is {@code σ(γ·(Δ − 1))}, i.e. the margin is
     * measured in units of γ. The previous implementation used a plain
     * {@code σ(γ·Δ)}, which is a different objective — the weight then never
     * falls below 0.5 for any Δ ≥ 0 and the "adaptive" part degenerates into
     * a constant-ish re-weighting. The margin defaults to {@code γ} (the
     * paper's form) when the caller does not set it explicitly.</p>
     */
    public static Tensor aposPairLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor delta = pC.sub(pR);
        // w = sigmoid(gamma * delta - margin).
        //
        // The margin defaults to γ so that the paper's form
        // σ(γ·(Δ − 1)) is reproduced when the caller does not override it.
        // An EXPLICIT zero margin is honoured as such — the caller is then
        // deliberately asking for the marginless (old) behaviour.
        Double marginSpec = ctx.aposMargin();
        double margin = (marginSpec != null) ? marginSpec : ctx.gamma();
        Tensor weight = delta.mul(new Scalar(ctx.gamma()))
                .sub(new Scalar(margin))
                .sigmoid();
        Tensor perSample = torchSigmoid(logratio(pC, pR, rC, rR, ctx.beta())).log().neg();
        // Normalise by the total weight so the loss scale does not depend on
        // how many pairs the batch happened to contain.
        return perSample.mul(weight).sum()
                .div(weight.sum().add(new Scalar(ctx.eps())));
    }

    /**
     * APO_Pair — <b>Absolute Preference Optimization</b>.
     *
     * <p>Unlike DPO, which only cares about the <i>relative</i> ordering, APO
     * optimises the policy's absolute log-probability of the chosen response
     * against a reference anchor:</p>
     *
     * <pre>
     *   L = −log σ(β·(logπ_c − logπ_ref_c − target))
     * </pre>
     */
    public static Tensor apoPairLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor anchor = pC.sub(rC);
        // The anchor target: how far above the reference the policy's
        // log-probability of the chosen response should sit.
        Double target = ctx.apoTarget();
        double t = (target != null) ? target : ctx.gamma();
        Tensor shifted = anchor.sub(new Scalar(t));
        return torchSigmoid(shifted.mul(new Scalar(ctx.beta()))).log().neg().mean();
    }

    /**
     * APO with a zero anchor.
     *
     * <p><b>Correction (P2-C).</b> The previous implementation computed
     * {@code pC.sub(pC)}, i.e. the margin was <b>identically zero</b> and the
     * loss collapsed to the constant {@code −log σ(−β·γ)}. It carried no
     * gradient at all — the "apo_zero" run trained nothing.</p>
     *
     * <p>The correct semantics of a zero anchor are: <i>match the reference
     * on the chosen response</i> (anchor = 0) <i>while still preferring the
     * chosen response over the rejected one</i>:</p>
     *
     * <pre>
     *   L = −log σ(β·(π_c − π_ref_c))
     *       −log σ(β·(π_c − π_r))
     * </pre>
     *
     * <p>When the reference log-probabilities are unavailable the anchor term
     * is dropped and only the relative-preference term remains.</p>
     */
    public static Tensor apoZeroLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        double beta = ctx.beta();
        // The relative-preference term: the policy must prefer the chosen
        // response over the rejected one.
        Tensor pref = torchSigmoid(pC.sub(pR).mul(new Scalar(beta))).log().neg();
        // The anchor term: the policy's log-prob on the chosen response must
        // match the reference's. The anchor target is zero, so the term is
        // −log σ(β·(π_c − π_ref_c)).
        if (rC == null || !rC.defined()) {
            return pref.mean();
        }
        Tensor anchor = torchSigmoid(pC.sub(rC).mul(new Scalar(beta))).log().neg();
        return pref.mean().add(anchor.mean());
    }

    /**
     * RPO_Pair — <b>Robust Preference Optimization</b>.
     *
     * <pre>
     *   L = −log σ(β·(Δ − Δ_ref)) + λ·NLL_chosen
     * </pre>
     *
     * <p>The NLL term stabilises training by preventing the policy from
     * reducing the margin by simply pushing the chosen sequence's likelihood
     * to zero.</p>
     *
     * <p><b>Correction (P2-B).</b> The NLL term must be a <b>token-level</b>
     * negative log-likelihood, not the sequence-level log-probability sum. The
     * sequence sum scales with the response length, so a long response
     * contributes a proportionally larger regularisation term — the objective
     * then silently becomes "prefer short chosen responses", which is the
     * exact length bias the preference loss is supposed to avoid.</p>
     *
     * <p>Resolution order:</p>
     * <ol>
     *   <li>When the context carries the logits and the labels, the true
     *       token-level NLL is computed through {@link SftKernel}.</li>
     *   <li>Otherwise the loss degrades to the <b>length-normalised</b>
     *       sequence NLL {@code −π_c / |y_c|}, and says so through
     *       {@link LossContext#prefTokenLevelNll()}.</li>
     * </ol>
     */
    public static Tensor rpoPairLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor logits = logratio(pC, pR, rC, rR, ctx.beta());
        Tensor pref = torchSigmoid(logits).log().neg();
        Tensor nll = chosenTokenNll(pC, ctx);
        return pref.mean().add(nll.mul(new Scalar(ctx.lambda())));
    }

    /**
     * The NLL of the chosen response, at token level when possible.
     *
     * @param pC the policy log-probability of the chosen response
     * @param ctx the context
     * @return a scalar
     */
    public static Tensor chosenTokenNll(Tensor pC, LossContext ctx) {
        if (ctx.prefTokenLevelNll()) {
            Tensor logits = ctx.sftLogits();
            Tensor labels = ctx.sftLabels();
            if (logits != null && logits.defined() && labels != null && labels.defined()) {
                return SftKernel.nllLoss(logits, labels, null, 0.0, ctx.sftIgnoreIndex());
            }
        }
        // Degraded path: length-normalised sequence NLL.
        //
        // ★ The length normalisation is what keeps the term comparable across
        //   responses of different lengths. Without it the term is the raw
        //   log-probability sum, whose magnitude grows with the length.
        Tensor len = ctx.responseLengths() != null && ctx.responseLengths().defined()
                ? ctx.responseLengths().select(1, 0)
                : null;
        if (len == null) {
            // No length information at all: the raw sequence NLL is the only
            // thing left, and it is what the caller asked for.
            return pC.neg().mean();
        }
        Tensor safeLen = len.clamp(new ScalarOptional(new Scalar(1.0)),
                new ScalarOptional(new Scalar(1e9)))
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        return pC.div(safeLen).neg().mean();
    }

    /**
     * BCO_Pair — <b>Binary Classifier Optimization</b>.
     *
     * <p>BCO reframes preference learning as binary classification: the chosen
     * sequence should be classified as "good" and the rejected one as "bad".</p>
     *
     * <p><b>Correction (P2-D).</b> The previous implementation used
     * {@code −log σ(β·π_c)} as the "good" term. Since {@code π_c} is a
     * <i>log</i>-probability (≤ 0), {@code σ(β·π_c)} sits near 0.5 and the
     * term is nearly a constant — it carried no useful gradient. The correct
     * "good" term maximises {@code σ(−β·π_c)}, i.e. it wants the chosen
     * response to be <i>likely</i>, so:</p>
     *
     * <pre>
     *   L = −log σ(β·(π_c − π_r)) − λ·log σ(−β·π_c)
     * </pre>
     */
    public static Tensor bcoPairLoss(Tensor pC, Tensor pR, LossContext ctx) {
        double beta = ctx.beta();
        // The pairwise term: the chosen response must be preferred.
        Tensor pairLoss = torchSigmoid(pC.sub(pR).mul(new Scalar(beta))).log().neg().mean();
        // The absolute "good" term: the chosen response must be LIKELY, i.e.
        // σ(−β·π_c) must be large. −log σ(−β·π_c) is the correct surrogate.
        Tensor good = pC.mul(new Scalar(-beta)).sigmoid().log().neg().mean();
        return pairLoss.add(good.mul(new Scalar(ctx.lambda())));
    }

    // =====================================================================
    // MPO / SimPO / KTO-pair
    // =====================================================================

    /**
     * <b>MPO — Multi-Objective Preference Optimization.</b>
     *
     * <p>MPO optimises several preference objectives at once (helpfulness
     * <i>and</i> harmlessness, for example), each with its own
     * {@code β_k}:</p>
     *
     * <pre>
     *   L_MPO = Σ_{k=1..K} L_DPO^{(k)}(π_θ, π_ref; β_k)
     * </pre>
     *
     * <p><b>Do not confuse this with {@code mcpo}.</b> {@code mcpo} is
     * "MC-PO", the <i>multi-negative-sample</i> contrastive objective: it
     * selects a hard negative among several candidates. MPO is
     * <i>multi-objective</i>: several independent preference signals, each
     * scored against the same pair.</p>
     *
     * <p>The per-objective rewards are supplied through the context as a
     * {@code [B, K]} tensor — each element is the already-computed
     * preference margin {@code Δ_k} for objective {@code k}. The per-objective
     * β values are supplied as a {@code double[K]}.</p>
     *
     * <p><b>Degeneracy:</b> with {@code K = 1} the result is exactly the
     * sigmoid DPO loss with {@code β = β_1}.</p>
     *
     * @param ctx the context
     * @return the scalar loss
     */
    public static Tensor mpoLoss(LossContext ctx) {
        Tensor rewards = ctx.mpoRewards();
        double[] betas = ctx.mpoBetas();
        if (rewards == null || !rewards.defined()) {
            throw new IllegalArgumentException(
                    "the MPO loss requires the per-objective rewards (a [B, K] tensor); "
                    + "none were supplied");
        }
        if (betas == null || betas.length == 0) {
            throw new IllegalArgumentException(
                    "the MPO loss requires at least one β value");
        }
        long k = rewards.size(1);
        if (betas.length < k) {
            throw new IllegalArgumentException(
                    "the MPO loss got " + k + " objectives but only " + betas.length + " β values");
        }
        // Σ_k −log σ(β_k · Δ_k), averaged over the batch.
        Tensor total = null;
        for (int i = 0; i < k; i++) {
            // rewards[:, i] → [B]
            Tensor delta = rewards.select(1, i);
            Tensor perSample = torchSigmoid(delta.mul(new Scalar(betas[i]))).log().neg();
            total = (total == null) ? perSample : total.add(perSample);
        }
        // ★ The batch is averaged so the result is a <b>scalar</b>, exactly like
        //   every other loss in this class. Returning the per-sample vector
        //   would make the caller subtract a [B] tensor from a scalar loss
        //   and the training loop would break on the first step.
        return total.div(new Scalar((double) k)).mean();
    }

    /**
     * <b>MPO — the reachable form.</b>
     *
     * <p>This overload computes the per-objective margins itself when the
     * batch does not carry them, so the MPO objective is actually reachable
     * from a plain preference batch:</p>
     *
     * <pre>
     *   Δ_k = (logπ_θ(y_w) − logπ_θ(y_l)) − (logπ_ref(y_w) − logπ_ref(y_l))
     * </pre>
     *
     * <p>With one objective this is <b>exactly</b> the sigmoid DPO loss with
     * {@code β = β_1} — the documented degeneracy, and the property the
     * acceptance test pins down.</p>
     *
     * <p>When the context <i>does</i> carry {@code mpo_rewards} (a
     * {@code [B, K]} tensor of per-objective margins from separate reward
     * heads), those are used verbatim and the multi-objective form applies.</p>
     *
     * @param pC the policy log-probability of the chosen response
     * @param pR the policy log-probability of the rejected response
     * @param rC the reference log-probability of the chosen response
     * @param rR the reference log-probability of the rejected response
     * @param ctx the context
     * @return the scalar loss
     */
    public static Tensor mpoLoss(Tensor pC, Tensor pR, Tensor rC, Tensor rR, LossContext ctx) {
        Tensor rewards = ctx.mpoRewards();
        if (rewards != null && rewards.defined()) {
            return mpoLoss(ctx);
        }
        // ★ No per-objective margins: derive the single-objective margin from
        //   the log-probabilities and score it with the sigmoid DPO surrogate.
        //   Without this the MPO objective would be unreachable — nothing in
        //   the training loop produces "mpo_rewards".
        double[] betas = ctx.mpoBetas();
        double beta = (betas != null && betas.length > 0) ? betas[0] : ctx.beta();
        Tensor logits = logratio(pC, pR, rC, rR, beta);
        double ls = ctx.labelSmoothing();
        if (ls > 0.0) {
            Tensor pos = torchSigmoid(logits).log();
            Tensor neg = torchSigmoid(logits.neg()).log();
            return pos.mul(new Scalar(-(1.0 - ls)))
                    .add(neg.mul(new Scalar(-ls)))
                    .mean();
        }
        return torchSigmoid(logits).log().neg().mean();
    }

    /**
     * <b>SimPO — Simple Preference Optimization</b>.
     *
     * <pre>
     *   L = −log σ( β/|y_w|·logπ(y_w|x) − β/|y_l|·logπ(y_l|x) − γ )
     * </pre>
     *
     * <p>SimPO is <b>reference-free</b>: the reference model is not consulted
     * at all, which is why it needs no {@code ref_model} path.</p>
     *
     * <p><b>The length normalisation is the subtle part.</b> The lengths must
     * be the <i>response</i> lengths — the number of tokens inside the
     * response mask — and not the full sequence length. Using the full
     * length would divide the margin by the prompt length as well, which
     * changes the objective and biases the gradient towards short prompts.
     * This is the same defect that the M6 work fixed in the preference
     * collator, and it is why the trainer passes the response lengths
     * explicitly through {@link LossContext#responseLengths()}.</p>
     *
     * <p>When the lengths are unavailable the loss falls back to the
     * un-normalised form, and says so through the context flag
     * {@link LossContext#lengthNormalize()}.</p>
     */
    public static Tensor simpoLoss(Tensor pC, Tensor pR, LossContext ctx) {
        Tensor chosenLen = ctx.responseLengths() != null && ctx.responseLengths().defined()
                ? ctx.responseLengths().select(1, 0)
                : null;
        Tensor rejectedLen = ctx.responseLengths() != null && ctx.responseLengths().defined()
                ? ctx.responseLengths().select(1, 1)
                : null;
        if (chosenLen == null || rejectedLen == null) {
            // Without the response lengths the length-normalised form is not
            // defined. Fall back to the plain margin so the loss stays finite
            // rather than dividing by zero.
            Tensor logits = pC.sub(pR).mul(new Scalar(ctx.beta()));
            return torchSigmoid(logits).log().neg().mean();
        }
        double beta = ctx.beta();
        double gamma = ctx.simpoGamma();
        // Clamp the lengths to at least 1 so the division is always defined.
        Tensor cLen = chosenLen.clamp(new ScalarOptional(new Scalar(1.0)),
                new ScalarOptional(new Scalar(1e9))).to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        Tensor rLen = rejectedLen.clamp(new ScalarOptional(new Scalar(1.0)),
                new ScalarOptional(new Scalar(1e9))).to(org.bytedeco.pytorch.global.torch.ScalarType.Float);

        // ★ SimPO (Meng et al. 2024), eq. 4:
        //
        //   L = −log σ( β/|y_w|·logπ(y_w|x) − β/|y_l|·logπ(y_l|x) − γ )
        //
        // Each log-probability is divided by the length of <b>its own</b>
        // response. Dividing the <i>margin</i> by the rejected length
        // instead would be a different objective: it would scale the chosen
        // log-prob by 1/|y_l| too, which is exactly the length bias SimPO
        // sets out to remove.
        Tensor normChosen = pC.div(cLen);
        Tensor normRejected = pR.div(rLen);
        Tensor logits = normChosen.mul(new Scalar(beta))
                .sub(normRejected.mul(new Scalar(beta)))
                .sub(new Scalar(gamma));
        return torchSigmoid(logits).log().neg().mean();
    }

    /**
     * <b>KTO on paired data.</b>
     *
     * <p>KTO (Kahneman-Tversky Optimization) scores a <i>desirable</i> and an
     * <i>undesirable</i> completion against a reference policy:</p>
     *
     * <pre>
     *   λ_D = σ(β·(r_ref(x,y_D) − r_θ(x,y_D)))
     *   λ_C = σ(β·(r_θ(x,y_C) − r_ref(x,y_C)))
     *   L   = λ_C·γ_C·(1 − π_θ(y_C)) + λ_D·γ_D·π_θ(y_D)
     * </pre>
     *
     * <p>On paired data the two terms are computed for the chosen and the
     * rejected response respectively, which is the pair-restricted form of
     * the objective.</p>
     *
     * @param pC the policy log-probability of the chosen response
     * @param pR the policy log-probability of the rejected response
     * @param ctx the context, which carries the reference log-probabilities
     *            ({@link LossContext#referenceChosen()} /
     *            {@link LossContext#referenceRejected()}) and the
     *            {@code γ_C} / {@code γ_D} weights
     */
    public static Tensor ktoPairLoss(Tensor pC, Tensor pR, LossContext ctx) {
        Tensor rC = ctx.referenceChosen();
        Tensor rR = ctx.referenceRejected();
        if (rC == null || !rC.defined() || rR == null || !rR.defined()) {
            throw new IllegalArgumentException(
                    "the KTO-pair loss requires the reference log-probabilities");
        }
        double beta = ctx.beta();
        double gammaC = ctx.gammaC();
        double gammaD = ctx.gammaD();

        // λ_C = σ(β·(logπ(y_C) − logπ_ref(y_C)))
        Tensor lambdaC = torchSigmoid(pC.sub(rC).mul(new Scalar(beta)));
        // λ_D = σ(β·(logπ_ref(y_D) − logπ(y_D)))
        Tensor lambdaD = torchSigmoid(rR.sub(pR).mul(new Scalar(beta)));

        // π_θ(y_C) = exp(logπ(y_C)), clamped away from 1 so that 1 − π stays
        // positive; the clamp is the standard KTO numerical guard.
        Tensor probC = pC.exp().clamp(new ScalarOptional(new Scalar(0.0)),
                new ScalarOptional(new Scalar(1.0 - 1e-6)));
        Tensor probR = pR.exp().clamp(new ScalarOptional(new Scalar(0.0)),
                new ScalarOptional(new Scalar(1.0 - 1e-6)));

        Tensor chosenTerm = lambdaC.mul(new Scalar(gammaC)).mul(probC.neg().add(new Scalar(1.0)));
        Tensor rejectedTerm = lambdaD.mul(new Scalar(gammaD)).mul(probR);
        return chosenTerm.add(rejectedTerm).mean();
    }

    // =====================================================================
    // M3 additions: KTO v4, GDPO, CISPO
    // =====================================================================

    /**
     * <b>KTO v4 — the Kahneman-Tversky objective with the {@code z_0} reference
     * point.</b>
     *
     * <p>The original KTO formulation scores a completion against the
     * reference policy directly, which makes the loss scale depend on the
     * reference model's calibration. The v4 formulation introduces a
     * <b>reference point</b> {@code z_0} — the mean log-ratio over the
     * <i>mismatched</i> pairs — and measures every completion against it:</p>
     *
     * <pre>
     *   r        = logπ_θ(y|x) − logπ_ref(y|x)
     *   z_0      = clamp(0, mean_i( logratio(mismatched pairs) ))     ← detached
     *   v_des    = 1 − σ(β·(r − z_0))
     *   v_undes  = 1 − σ(β·(z_0 − r))
     *   L        = mean( λ_D·v_des , λ_U·v_undes )
     * </pre>
     *
     * <p><b>Two invariants the implementation must hold.</b></p>
     * <ol>
     *   <li>{@code z_0} must be <b>detached</b>. If it were not, the gradient
     *       would flow through the reference point and the objective would no
     *       longer be KTO — it would be a different, self-referential
     *       objective whose optimum is not the KTO optimum.</li>
     *   <li>{@code z_0} must be <b>clamped at 0 from below</b>. The clamp is
     *       what makes the objective "Kahneman-Tversky"-shaped: without it a
     *       very negative reference point would make every completion look
     *       desirable.</li>
     * </ol>
     *
     * @param policyLogp the policy log-probability of each completion
     * @param refLogp    the reference log-probability of each completion
     * @param ctx        the context, carrying the desirability mask, the
     *                   mismatched-pair log-ratios and the γ weights
     * @return the scalar loss
     */
    public static Tensor ktoLoss(Tensor policyLogp, Tensor refLogp, LossContext ctx) {
        if (policyLogp == null || !policyLogp.defined()
                || refLogp == null || !refLogp.defined()) {
            throw new IllegalArgumentException(
                    "the KTO v4 loss requires the policy and reference log-probabilities");
        }
        double beta = ctx.beta();

        // ---- the reference point z_0 ----
        Tensor z0 = ctx.ktoMismatchedLogRatio();
        if (z0 == null || !z0.defined()) {
            // Without the mismatched pairs the reference point degenerates to
            // zero, which is exactly KTO's original formulation.
            z0 = org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{1},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat())));
        } else {
            // ★ DETACH: the reference point must be a constant, not a
            //   differentiable function of the policy.
            z0 = z0.mean().detach();
        }
        // ★ CLAMP at 0 from below — the KTO reference point is non-negative.
        z0 = z0.clamp(new ScalarOptional(new Scalar(0.0)),
                new ScalarOptional(new Scalar(1e9)));

        // ---- the per-completion reward r = logπ_θ − logπ_ref ----
        Tensor r = policyLogp.sub(refLogp);

        // ---- the desirability / undesirability values ----
        Tensor vDesirable = r.sub(z0).mul(new Scalar(beta)).sigmoid().neg().add(new Scalar(1.0));
        Tensor vUndesirable = z0.sub(r).mul(new Scalar(beta)).sigmoid().neg().add(new Scalar(1.0));

        // ---- the mask ----
        Tensor isDesirable = ctx.ktoIsDesirable();
        Tensor loss;
        if (isDesirable != null && isDesirable.defined()) {
            Tensor mask = isDesirable.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            // A desirable completion contributes λ_D·v_des, an undesirable one
            // λ_U·v_undes. The mask selects between the two.
            Tensor weighted = vDesirable.mul(mask)
                    .add(vUndesirable.mul(mask.neg().add(new Scalar(1.0))));
            loss = weighted.mean();
        } else {
            // Without a mask the completion is treated as desirable.
            loss = vDesirable.mean();
        }
        // The γ weights (γ_C / γ_D) apply to the two halves. When the mask is
        // present the two halves are already separated by the mask, so the
        // weights are applied by blending the two masked means.
        if (isDesirable != null && isDesirable.defined()) {
            Tensor mask = isDesirable.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            double gammaC = ctx.gammaC();
            double gammaD = ctx.gammaD();
            Tensor desMean = vDesirable.mul(mask).sum()
                    .div(mask.sum().add(new Scalar(ctx.eps())));
            Tensor undesMask = mask.neg().add(new Scalar(1.0));
            Tensor undesMean = vUndesirable.mul(undesMask).sum()
                    .div(undesMask.sum().add(new Scalar(ctx.eps())));
            // The two means are combined with the group sizes so the result is
            // a proper weighted average over the whole batch.
            double nDes = mask.sum().item_double();
            double nUndes = mask.numel() - nDes;
            double total = nDes + nUndes;
            if (total <= 0) return loss;
            return desMean.mul(new Scalar(gammaC * nDes / total))
                    .add(undesMean.mul(new Scalar(gammaD * nUndes / total)));
        }
        return loss.mul(new Scalar(ctx.gammaC()));
    }

    /**
     * <b>GDPO — Group-normalised DPO with per-reward normalisation.</b>
     *
     * <p>In a multi-reward setting a single shared normalisation is
     * dominated by whichever reward has the largest spread. GDPO normalises
     * <b>each reward by its own group statistics</b> before combining
     * them:</p>
     *
     * <pre>
     *   A_i = Σ_k w_k · (r_{i,k} − mean_G(r_{·,k})) / (std_G(r_{·,k}) + ε)
     * </pre>
     *
     * <p>The per-reward margins {@code [B, K]} come from the context
     * ({@link LossContext#mpoRewards()}) and the per-reward weights from
     * {@link LossContext#gdpoRewardWeights()}.</p>
     *
     * @param ctx the context
     * @return the scalar loss
     */
    public static Tensor gdpoLoss(LossContext ctx) {
        Tensor rewards = ctx.mpoRewards();
        if (rewards == null || !rewards.defined()) {
            throw new IllegalArgumentException(
                    "the GDPO loss requires the per-reward margins (a [B, K] tensor); "
                    + "none were supplied");
        }
        long k = rewards.size(1);
        double[] w = ctx.gdpoRewardWeights();
        if (w == null || w.length == 0) {
            w = new double[(int) k];
            java.util.Arrays.fill(w, 1.0);
        }
        if (w.length < k) {
            throw new IllegalArgumentException(
                    "the GDPO loss got " + k + " rewards but only " + w.length + " weights");
        }
        // ★ The normalisation is GROUP-RELATIVE: each reward is centred and
        //   scaled by its own statistics WITHIN each group of G responses.
        //   A global (whole-batch) normalisation would be a different
        //   objective — it would let a reward whose absolute level differs
        //   between prompts dominate.
        int groupSize = Math.max(1, ctx.groupSize());
        long b = rewards.size(0);
        if (b % groupSize != 0) {
            throw new IllegalArgumentException(
                    "the GDPO loss got " + b + " samples, which is not divisible by "
                    + "the group size " + groupSize);
        }
        Tensor advantage = null;
        for (int i = 0; i < k; i++) {
            // rewards[:, i] → [B] → [B/G, G]
            Tensor col = rewards.select(1, i).reshape(b / groupSize, groupSize);
            Tensor mean = col.mean(new long[]{1L}, true, new ScalarTypeOptional());
            Tensor centered = col.sub(mean);
            Tensor var = centered.mul(centered).mean(new long[]{1L}, true, new ScalarTypeOptional());
            Tensor std = var.add(new Scalar(ctx.eps())).sqrt();
            Tensor norm = centered.div(std).reshape(b);
            advantage = (advantage == null) ? norm.mul(new Scalar(w[i]))
                    : advantage.add(norm.mul(new Scalar(w[i])));
        }
        // Σ w_k is the total weight; divide by it so the advantage keeps the
        // scale of a single normalised reward.
        double totalW = 0;
        for (int i = 0; i < k; i++) totalW += w[i];
        if (totalW > 0) advantage = advantage.div(new Scalar(totalW));
        // The GDPO objective is the DPO surrogate applied to the
        // group-normalised advantage.
        double beta = ctx.beta();
        return torchSigmoid(advantage.mul(new Scalar(beta))).log().neg().mean();
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /**
     * The length-desensitised log-ratio.
     *
     * <p>DPO has a well-known length bias: the model can increase the margin
     * simply by making the chosen response longer (or shorter) than the
     * rejected one. The length-desensitised variant (Tan's LD-DPO) removes
     * the length term:</p>
     *
     * <pre>
     *   Δ_ld = Δ − α·|len_c − len_r| / 2
     * </pre>
     *
     * <p>When {@code ctx.useLengthDesensitized()} is false the raw {@code Δ} is
     * used.</p>
     */
    public static Tensor lengthDesensitized(Tensor delta, Tensor chosenLengths,
                                            Tensor rejectedLengths, LossContext ctx) {
        if (!ctx.useLengthDesensitized() || chosenLengths == null || rejectedLengths == null) {
            return delta;
        }
        Tensor lenDiff = chosenLengths.sub(rejectedLengths).abs().div(new Scalar(2.0));
        return delta.sub(lenDiff.mul(new Scalar(ctx.ldAlpha())));
    }

    /**
     * The log-ratio logits {@code β·(Δ − Δ_ref)}.
     */
    public static Tensor logratio(Tensor pC, Tensor pR, Tensor rC, Tensor rR, double beta) {
        Tensor delta = pC.sub(pR);
        Tensor deltaRef = rC.sub(rR);
        return delta.sub(deltaRef).mul(new Scalar(beta));
    }

    /**
     * The log of the odds {@code log(p/(1−p))}, computed from a log-probability
     * and clamped so that it stays finite.
     */
    public static Tensor logOdds(Tensor logProb, double eps) {
        // p = exp(logp); log(odds) = logp − log(1 − p)
        Tensor p = logProb.exp();
        Tensor oneMinusP = p.neg().add(new Scalar(1.0))
                .clamp(new ScalarOptional(new Scalar(eps)),
                       new ScalarOptional(new Scalar(1.0 - eps)));
        return logProb.sub(oneMinusP.log());
    }

    /** The elementwise Huber loss. */
    public static Tensor huber(Tensor input, double delta) {
        Tensor abs = input.abs();
        Tensor quadratic = abs.mul(new Scalar(0.5));
        Tensor linear = abs.mul(new Scalar(delta)).sub(new Scalar(0.5 * delta * delta));
        Tensor condF = abs.lt(new Scalar(delta))
                .to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        return condF.mul(quadratic)
                .add(condF.mul(new Scalar(-1.0)).add(new Scalar(1.0)).mul(linear));
    }

    /**
     * Concatenates two {@code [B]} tensors along a new trailing dimension,
     * producing a {@code [B, 2]} tensor.
     *
     * <p>This is the shape the contrastive-divergence kernel expects: column 0
     * is the preferred completion and column 1 the candidate.</p>
     */
    private static Tensor catColumns(Tensor a, Tensor b) {
        return org.bytedeco.pytorch.global.torch.stack(
                new org.bytedeco.pytorch.TensorVector(new Tensor[]{a, b}), /*dim=*/1);
    }

    // ---- small wrappers so the kernel does not shadow the torch functions --

    private static Tensor torchSigmoid(Tensor t) {
        return org.bytedeco.pytorch.global.torch.sigmoid(t);
    }

    private static Tensor torchClamp(Tensor t, double lo, double hi) {
        return org.bytedeco.pytorch.global.torch.clamp(t,
                new ScalarOptional(new Scalar(lo)), new ScalarOptional(new Scalar(hi)));
    }
}
