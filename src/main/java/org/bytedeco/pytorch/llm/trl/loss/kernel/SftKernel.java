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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl.loss.kernel;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptional;

import static org.bytedeco.pytorch.global.torch.Reduction;
import static org.bytedeco.pytorch.global.torch.ScalarType;
import static org.bytedeco.pytorch.global.torch.cross_entropy_loss;
import static org.bytedeco.pytorch.global.torch.gather;
import static org.bytedeco.pytorch.global.torch.log_softmax;
import static org.bytedeco.pytorch.global.torch.softmax;
import static org.bytedeco.pytorch.global.torch.where;

/**
 * The <b>single source of truth</b> for supervised fine-tuning losses.
 *
 * <p>Before this class existed the SFT math was spread across three places:
 * {@code SFTLoss}, {@code SFTTrainer.applyLossType} and
 * {@code DPOLoss.sftNll}. They had drifted apart — the {@code dft} loss type in
 * the trainer was a no-op stub that silently returned the plain NLL, and
 * {@code SFTLoss} had no way to express label smoothing or a per-token
 * weight mask. All three now route here.</p>
 *
 * <h2>The losses</h2>
 * <pre>
 *   nll       L = −(1/T)·Σ_t log π(y_t | y_&lt;t, x)
 *   dft       L = −(1/T)·Σ_t sg(π(y_t|·))·log π(y_t|·)          (ICLR 2026)
 *   eaft      L = −(1/T)·Σ_t w_t·log π(y_t|·),  w_t ∝ exp(−H_t/τ)
 *   asft      L = dft + α·KL(π_θ ‖ π_ref)                       (anchored)
 *   label smoothing via nn.CrossEntropyLoss(label_smoothing=ε)
 * </pre>
 *
 * <h2>Why DFT is not just SFT</h2>
 * <p>The DFT paper (Wu et al., ICLR 2026, "On the Generalization of SFT: A
 * Reinforcement Learning Perspective with Reward Rectification") shows that
 * the SFT gradient implicitly encodes a reward proportional to {@code 1/π},
 * which over-concentrates the update on a handful of low-probability tokens.
 * Multiplying each token's loss by its <i>detached</i> probability neutralises
 * that weight, giving a uniform reward of 1 per expert trajectory — the same
 * idea as RLVR. The detach is essential: without it the weight would itself
 * receive a gradient and the objective would no longer be the intended
 * reweighted CE.</p>
 *
 * <p>Note that the DFT weight uses {@code softmax} (the probability), not
 * {@code exp(log p)} (which underflows to 0 on long sequences), and the
 * sequence-level variant of DFT is deliberately <b>not</b> provided because
 * its probability underflows — the paper explicitly recommends the token-level
 * form for exactly this reason.</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class SftKernel {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** HuggingFace / PyTorch default ignore index. */
    public static final long DEFAULT_IGNORE_INDEX = -100L;

    private SftKernel() {}

    // =====================================================================
    // Dispatcher
    // =====================================================================

    /** All supported SFT loss types. */
    public static String[] supportedLossTypes() {
        return new String[]{"nll", "chunked_nll", "dft", "eaft", "asft"};
    }

    /**
     * The unified entry point.
     *
     * @param logits         {@code [B, T, V]}
     * @param labels         {@code [B, T]} with {@code -100} marking ignored positions
     * @param weights        optional per-token weight {@code [B, T]} (may be null)
     * @param lossType       one of {@link #supportedLossTypes()}
     * @param labelSmoothing ε for the label-smoothed CE (0 disables it)
     * @param ignoreIndex    the sentinel meaning "do not train on this token"
     */
    public static Tensor compute(Tensor logits, Tensor labels, Tensor weights,
                                 String lossType, double labelSmoothing, long ignoreIndex) {
        return compute(logits, labels, weights, lossType, labelSmoothing, ignoreIndex,
                null, 1.0, 0.1);
    }

    /**
     * The unified entry point, with the EAFT / ASFT hyper-parameters.
     *
     * @param eaftAlpha the EAFT temperature τ (only used by {@code eaft})
     * @param asftAlpha the ASFT anchor strength α (only used by {@code asft})
     * @param refLogits the reference-model logits {@code [B, T, V]}, required
     *                  by {@code asft} and ignored otherwise (may be null)
     */
    public static Tensor compute(Tensor logits, Tensor labels, Tensor weights,
                                 String lossType, double labelSmoothing, long ignoreIndex,
                                 Tensor refLogits, double eaftAlpha, double asftAlpha) {
        String type = lossType == null ? "nll" : lossType.toLowerCase();
        switch (type) {
            case "nll":
                return nllLoss(logits, labels, weights, labelSmoothing, ignoreIndex);
            case "chunked_nll":
                // The chunked variant differs only in how the batch is cut into
                // chunks before the forward pass; the objective is identical to
                // the plain NLL, so it shares the implementation.
                return nllLoss(logits, labels, weights, labelSmoothing, ignoreIndex);
            case "dft":
                return dftLoss(logits, labels, weights, ignoreIndex);
            case "eaft":
                return eaftLoss(logits, labels, weights, ignoreIndex, eaftAlpha);
            case "asft":
                if (refLogits == null || !refLogits.defined()) {
                    throw new IllegalArgumentException(
                            "the ASFT loss requires the reference-model logits; "
                            + "none were supplied (use_asft_loss needs a reference model)");
                }
                return asftLoss(logits, refLogits, labels, weights, ignoreIndex, asftAlpha);
            default:
                throw new IllegalArgumentException(
                        "unknown SFT loss type: " + lossType
                        + " (supported: " + String.join(", ", supportedLossTypes()) + ")");
        }
    }

    /** The default NLL loss with the default ignore index. */
    public static Tensor nllLoss(Tensor logits, Tensor labels) {
        return nllLoss(logits, labels, null, 0.0, DEFAULT_IGNORE_INDEX);
    }

    // =====================================================================
    // NLL
    // =====================================================================

    /**
     * The token-level negative log-likelihood.
     *
     * <p>Two modes:</p>
     * <ul>
     *   <li><b>No weights, no label smoothing</b> — delegates to ATen's
     *       {@code cross_entropy_loss} with {@code reduction=Mean} and an
     *       explicit {@code ignore_index}, so the denominator is the number of
     *       <i>non-ignored</i> tokens. This is byte-for-byte the same code path
     *       as {@code nn.CrossEntropyLoss}, which is what the HuggingFace
     *       reference implementation uses.</li>
     *   <li><b>With weights or label smoothing</b> — ATen cannot express a
     *       per-token weight together with {@code ignore_index} in one call
     *       without corrupting the denominator, so the loss is computed
     *       explicitly: unreduced CE, multiplied by the weights, summed, and
     *       divided by the weight sum.</li>
     * </ul>
     *
     * @param logits  {@code [B, T, V]}
     * @param labels  {@code [B, T]}
     * @param weights optional {@code [B, T]} (1 = include), aligned with labels
     */
    public static Tensor nllLoss(Tensor logits, Tensor labels, Tensor weights,
                                 double labelSmoothing, long ignoreIndex) {
        Tensor promoted = promoteToLongOn(labels, logits);
        // ★ The fast path may ONLY be taken when there is no weight vector.
        //   ATen's cross_entropy_loss cannot express a per-token weight, so
        //   the weights must be applied explicitly — ignoring them here would
        //   silently train on tokens the caller asked to exclude.
        boolean hasWeights = weights != null && weights.defined();
        if (!hasWeights) {
            // Fast path — exactly the ATen reference behaviour.
            long t = logits.size(1);
            Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
            Tensor shiftLabels = promoted.slice(1, new LongOptional(1),
                    new LongOptional(promoted.size(1)), 1);
            long b = shiftLogits.size(0);
            long tt = shiftLogits.size(1);
            long v = shiftLogits.size(2);
            Tensor flatLogits = shiftLogits.reshape(b * tt, v);
            Tensor flatLabels = shiftLabels.reshape(b * tt);
            return cross_entropy_loss(flatLogits, flatLabels, new TensorOptional(),
                    Reduction.Mean.value, ignoreIndex, labelSmoothing);
        }

        // Explicit path — per-token weights (and optional label smoothing).
        Tensor unreduced = perTokenCrossEntropy(logits, promoted, ignoreIndex, labelSmoothing);
        Tensor w = buildWeights(weights, ignoreIndex, promoted, unreduced.size(1));
        Tensor weighted = unreduced.mul(w);
        return weighted.sum().div(w.sum().add(new Scalar(1e-8)));
    }

    // =====================================================================
    // DFT
    // =====================================================================

    /**
     * The <b>Dynamic Fine-Tuning</b> loss.
     *
     * <pre>
     *   L_DFT = −(1/T)·Σ_t sg(π_θ(y_t|y_&lt;t,x)) · log π_θ(y_t|y_&lt;t,x)
     * </pre>
     *
     * <p>The stop-gradient is applied to the probability <b>before</b> the
     * multiplication. If the detach were omitted, the optimiser would also
     * push the weight itself down, which re-introduces the {@code 1/π}
     * concentration DFT is designed to remove.</p>
     *
     * <p>The probability is taken from {@code softmax} rather than from
     * {@code exp(log_softmax)}: the latter underflows to exactly 0 for long
     * sequences and would silently zero the whole loss.</p>
     */
    public static Tensor dftLoss(Tensor logits, Tensor labels, Tensor weights,
                                  long ignoreIndex) {
        Tensor promoted = promoteToLongOn(labels, logits);
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = promoted.slice(1, new LongOptional(1),
                new LongOptional(promoted.size(1)), 1);

        // The probability of the *target* token under the current policy.
        Tensor probs = softmax(shiftLogits, /*dim=*/-1);                     // [B, T-1, V]
        long vocab = shiftLogits.size(2);
        Tensor isValid = shiftLabels.ne(new Scalar((double) ignoreIndex));
        Tensor safeLabels = safeLabels(shiftLabels, ignoreIndex);           // [B, T-1]
        Tensor idx = safeLabels.unsqueeze(-1);                               // [B, T-1, 1]
        Tensor targetProb = gather(probs, /*dim=*/2, idx).squeeze(-1);       // [B, T-1]
        Tensor tokenLogp = gather(log_softmax(shiftLogits, /*dim=*/-1), /*dim=*/2, idx).squeeze(-1);

        // Ignore-index handling: positions whose *target* is the sentinel must
        // not contribute, and they must not contribute to the denominator.
        Tensor valid = isValid.to(ScalarType.Float);
        if (weights != null && weights.defined()) {
            valid = valid.mul(weights.slice(1, new LongOptional(1),
                    new LongOptional(weights.size(1)), 1).to(ScalarType.Float));
        }
        // The detached weight — the whole point of DFT.
        Tensor w = targetProb.mul(valid).detach();
        Tensor weighted = tokenLogp.mul(w).neg();
        return weighted.sum().div(w.sum().add(new Scalar(1e-8)));
    }

    // =====================================================================
    // EAFT
    // =====================================================================

    /**
     * The <b>Entropy-Adaptive Fine-Tuning</b> loss.
     *
     * <pre>
     *   H_t = −Σ_v p_v log p_v                       (the predictive entropy, in nats)
     *   w_t = exp(−H_t / τ) / Σ_{t'} exp(−H_{t'}/τ)
     *   L   = −(1/T)·Σ_t sg(w_t)·log π_θ(y_t | y_&lt;t, x)
     * </pre>
     *
     * <p><b>Semantics — note that this is counter-intuitive.</b> The
     * temperature τ controls how sharply the weight follows the entropy:</p>
     * <ul>
     *   <li>A <b>low-entropy</b> token (the model is already certain) has
     *       {@code H_t ≈ 0}, hence {@code w_t ≈ 1} — a <b>high</b> weight.</li>
     *   <li>A <b>high-entropy</b> token (the model is confused) has a large
     *       {@code H_t}, hence a <b>low</b> weight.</li>
     * </ul>
     *
     * <p>EAFT protects the tokens the model has already learned (their
     * gradient is near zero, so re-training them is wasted) while moving the
     * gradient budget towards the mid-difficulty tokens that still have
     * something to learn. It is <b>not</b> the same as DFT, which down-weights
     * <i>low-probability</i> (hard) tokens — the criterion here is the entropy
     * of the whole predictive distribution, not the probability of the
     * target.</p>
     *
     * <p>Implementation notes:</p>
     * <ol>
     *   <li>The entropy is computed from the <b>same</b> {@code softmax(logits)}
     *       that the target probability comes from, so the two share the
     *       computation graph.</li>
     *   <li>The weight is <b>detached</b>. Without the detach the optimiser
     *       would also push the entropy itself down, which changes the
     *       objective into something that is no longer EAFT.</li>
     *   <li>The entropy is normalised by {@code log V} so that it lands in
     *       {@code [0, 1]}. Without the normalisation the temperature τ would
     *       have a dimension that depends on the vocabulary size and could
     *       not be transferred between models.</li>
     * </ol>
     *
     * @param logits    {@code [B, T, V]}
     * @param labels    {@code [B, T]}
     * @param weights   optional per-token weight {@code [B, T]}
     * @param ignoreIndex the ignore sentinel
     * @param tau       the temperature; larger → flatter weighting
     */
    public static Tensor eaftLoss(Tensor logits, Tensor labels, Tensor weights,
                                  long ignoreIndex, double tau) {
        Tensor promoted = promoteToLongOn(labels, logits);
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = promoted.slice(1, new LongOptional(1),
                new LongOptional(promoted.size(1)), 1);

        long vocab = shiftLogits.size(2);
        // The log-softmax gives numerically stable log-probabilities.
        Tensor logProbs = log_softmax(shiftLogits, /*dim=*/-1);   // [B, T-1, V]
        // H_t = −Σ_v p_v · log p_v, computed from the log-probabilities to avoid
        // a second exp() round-trip. p_v = exp(log p_v) is recovered inside
        // the sum; the terms are bounded so the product cannot overflow.
        Tensor entropy = logProbs.mul(logProbs.exp()).sum(-1).neg();   // [B, T-1]
        // Normalise to [0, 1] by log(V) so that τ is vocabulary-independent.
        double logV = Math.log(Math.max(2.0, (double) vocab));
        Tensor normalized = entropy.div(new Scalar(logV)).clamp(
                new ScalarOptional(new Scalar(0.0)), new ScalarOptional(new Scalar(1.0)));

        // w_t ∝ exp(−H_t / τ). The temperature is clamped away from zero so
        // the division cannot produce an infinity.
        double safeTau = Math.max(1e-3, tau);
        Tensor scaled = normalized.div(new Scalar(safeTau)).neg();
        // Subtract the max before exp for numerical stability, then normalise
        // so that the weights sum to one over the *valid* positions.
        Tensor maxV = scaled.max().detach();
        Tensor unnorm = scaled.sub(maxV).exp();
        // Zero-out the ignored positions so they do not enter the normaliser.
        Tensor isValid = shiftLabels.ne(new Scalar((double) ignoreIndex));
        if (weights != null && weights.defined()) {
            isValid = isValid.mul(weights.slice(1, new LongOptional(1),
                    new LongOptional(weights.size(1)), 1).to(ScalarType.Float))
                    .ne(new Scalar(0.0));
        }
        Tensor validF = isValid.to(ScalarType.Float);
        Tensor masked = unnorm.mul(validF);
        Tensor denom = masked.sum();
        Tensor w = masked.div(denom.add(new Scalar(1e-8))).detach();

        // The weighted NLL. The denominator is the number of valid positions,
        // matching the DFT convention (a mean over the trained tokens).
        Tensor tokenLogp = gather(logProbs, /*dim=*/2, safeLabels(shiftLabels, ignoreIndex)
                .unsqueeze(-1)).squeeze(-1);
        Tensor weighted = tokenLogp.mul(w).neg();
        return weighted.sum().div(validF.sum().add(new Scalar(1e-8)));
    }

    // =====================================================================
    // ASFT
    // =====================================================================

    /**
     * The <b>Anchored SFT</b> loss.
     *
     * <pre>
     *   L_ASFT = L_DFT + α · KL(π_θ(·|y_&lt;t) ‖ π_ref(·|y_&lt;t))
     * </pre>
     *
     * <p>The KL term anchors the policy to the reference model so that the
     * reweighted DFT objective cannot drift away from the base model's
     * distribution. The token-level KL is computed directly from the two
     * {@code log_softmax} tensors:</p>
     *
     * <pre>
     *   KL_t = Σ_v p_ref(v)·(log p_ref(v) − log p_θ(v))
     * </pre>
     *
     * <p>which needs no explicit {@code softmax}: {@code p_ref(v)·log p_ref(v)}
     * is computed as {@code exp(log p_ref)·log p_ref}.</p>
     *
     * <p><b>Degeneracy:</b> with {@code α = 0} this is <b>exactly</b> the DFT
     * loss — the property the numerical-alignment test asserts.</p>
     *
     * @param logits     the policy logits {@code [B, T, V]}
     * @param refLogits  the reference logits {@code [B, T, V]}
     * @param labels     {@code [B, T]}
     * @param weights    optional per-token weight {@code [B, T]}
     * @param ignoreIndex the ignore sentinel
     * @param alpha      the anchor strength; 0 degenerates to DFT
     */
    public static Tensor asftLoss(Tensor logits, Tensor refLogits, Tensor labels,
                                  Tensor weights, long ignoreIndex, double alpha) {
        if (refLogits == null || !refLogits.defined()) {
            throw new IllegalArgumentException("the ASFT loss requires the reference logits");
        }
        Tensor dft = dftLoss(logits, labels, weights, ignoreIndex);
        if (alpha == 0.0) {
            // ★ With α = 0 the KL term vanishes and ASFT must be bit-identical
            //   to DFT. Returning early guarantees that, rather than relying on
            //   a floating-point cancellation.
            return dft;
        }
        Tensor kl = tokenLevelKldivergence(logits, refLogits, labels, weights, ignoreIndex);
        return dft.add(kl.mul(new Scalar(alpha)));
    }

    /**
     * The token-level KL divergence {@code KL(π_θ ‖ π_ref)} averaged over the
     * valid positions.
     *
     * <p>Both distributions come from the same shifted slice, so the token
     * alignment is identical to the one the loss kernels use.</p>
     */
    public static Tensor tokenLevelKldivergence(Tensor logits, Tensor refLogits,
                                                Tensor labels, Tensor weights, long ignoreIndex) {
        Tensor promoted = promoteToLongOn(labels, logits);
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftRef = refLogits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = promoted.slice(1, new LongOptional(1),
                new LongOptional(promoted.size(1)), 1);

        Tensor logP = log_softmax(shiftLogits, /*dim=*/-1);
        Tensor logQ = log_softmax(shiftRef, /*dim=*/-1);
        // KL(P‖Q) = Σ_v P(v)·(log P(v) − log Q(v)), with P = exp(logP).
        Tensor perVocab = logP.sub(logQ).mul(logP.exp());
        Tensor perToken = perVocab.sum(-1);           // [B, T-1]

        Tensor valid = shiftLabels.ne(new Scalar((double) ignoreIndex)).to(ScalarType.Float);
        if (weights != null && weights.defined()) {
            valid = valid.mul(weights.slice(1, new LongOptional(1),
                    new LongOptional(weights.size(1)), 1).to(ScalarType.Float));
        }
        Tensor masked = perToken.mul(valid);
        return masked.sum().div(valid.sum().add(new Scalar(1e-8)));
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /**
     * The unreduced (per-token) cross-entropy with {@code ignore_index}
     * positions zeroed out.
     *
     * @return {@code [B, T-1]} — the CE of position {@code t} predicting
     *         token {@code t+1}; ignored positions are exactly 0.
     */
    public static Tensor perTokenCrossEntropy(Tensor logits, Tensor labels,
                                               long ignoreIndex, double labelSmoothing) {
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = promoteToLongOn(labels, logits).slice(1, new LongOptional(1),
                new LongOptional(labels.size(1)), 1);

        long b = shiftLogits.size(0);
        long tt = shiftLogits.size(1);
        long v = shiftLogits.size(2);
        Tensor flatLogits = shiftLogits.reshape(b * tt, v);
        Tensor flatLabels = shiftLabels.reshape(b * tt);

        // reduction=None → a [B*T-1] vector of per-token CE.
        Tensor flat = cross_entropy_loss(flatLogits, flatLabels, new TensorOptional(),
                Reduction.None.value, ignoreIndex, labelSmoothing);
        Tensor perToken = flat.reshape(b, tt);

        // ATen already zeroes the ignored positions, but only when the label
        // equals ignore_index exactly; make it explicit so the result does not
        // depend on the ATen version's behaviour.
        Tensor valid = shiftLabels.ne(new Scalar((double) ignoreIndex))
                .to(ScalarType.Float);
        return perToken.mul(valid);
    }

    /**
     * Builds the per-token weight vector: the caller's weight multiplied by
     * the validity mask (so ignored positions carry weight 0 and never enter
     * the denominator).
     */
    private static Tensor buildWeights(Tensor weights, long ignoreIndex,
                                       Tensor labels, long tokenCount) {
        Tensor valid = labels.ne(new Scalar((double) ignoreIndex)).to(ScalarType.Float);
        // labels is [B, T]; the loss is over [B, T-1].
        Tensor shifted = valid.slice(1, new LongOptional(1), new LongOptional(labels.size(1)), 1);
        Tensor w = shifted;
        if (weights != null && weights.defined()) {
            Tensor ws = weights.slice(1, new LongOptional(1),
                    new LongOptional(weights.size(1)), 1).to(ScalarType.Float);
            w = shifted.mul(ws);
        }
        return w;
    }

    /**
     * Promotes the labels to {@code Long} — ATen's CE only accepts Long/Byte
     * targets and the JavaCPP {@code tensor(long[])} overload can materialise
     * a Float tensor without an explicit {@code TensorOptions}.
     */
    /** Promote to Long *and* move onto the logits device (collators emit CPU labels). */
    public static Tensor promoteToLongOn(Tensor labels, Tensor logits) {
        Tensor promoted = promoteToLong(labels);
        if (logits != null && logits.defined() && promoted.defined()
                && promoted.device().is_cuda() != logits.device().is_cuda()) {
            promoted = promoted.to(logits.device(), ScalarType.Long);
        }
        return promoted;
    }

    public static Tensor promoteToLong(Tensor labels) {
        // scalar_type() returns a non-canonical proxy — intern() before compare.
        ScalarType st = labels.scalar_type().intern();
        if (st != ScalarType.Long && st != ScalarType.Byte && st != ScalarType.Char) {
            return labels.to(ScalarType.Long);
        }
        return labels;
    }

    /**
     * Replaces the {@code ignore_index} sentinel with a valid vocabulary index.
     *
     * <p>The sentinel is not a legal index, so it must be neutralised before
     * it can be used with {@code gather}. The positions it occupies are
     * masked out by the validity mask afterwards, so the replacement value
     * never influences the result.</p>
     *
     * <p>A {@code clamp} with scalar bounds would promote the Long labels to
     * Float and {@code gather} would then reject the index tensor; {@code
     * where} keeps the dtype intact.</p>
     */
    public static Tensor safeLabels(Tensor shiftLabels, long ignoreIndex) {
        Tensor isValid = shiftLabels.ne(new Scalar((double) ignoreIndex));
        Tensor zeroIdx = org.bytedeco.pytorch.global.torch.zeros_like(shiftLabels);
        return where(isValid, shiftLabels, zeroIdx);
    }
}
