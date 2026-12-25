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
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.logsumexp;
import static org.bytedeco.pytorch.global.torch.multinomial;
import static org.bytedeco.pytorch.global.torch.softmax;

/**
 * <b>Contrastive-Divergence Preference Optimization</b> — CDP / MC-PO.
 *
 * <p>Grounded in Chen et al., "Preference Optimization via Contrastive
 * Divergence: Your Reward Model is Secretly an NLL Estimator" (arXiv
 * 2502.04567, AWS AI).</p>
 *
 * <h2>The idea</h2>
 * <p>Preference optimisation is recast as minimising the negative log-likelihood
 * of a probability model whose normaliser is intractable:</p>
 * <pre>
 *   L(θ, x, y₀) = −β·r_θ(x, y₀) + log Σ_{i=0..M} exp(β·r_θ(x, yᵢ))
 * </pre>
 * <p>where {@code r_θ(x,y) = log π_θ(y|x) − log π_ref(y|x)} is the implicit
 * reward. The normaliser is estimated from a set of candidate completions.
 * With {@code M=1} this collapses exactly to the DPO sigmoid loss — which is
 * the paper's central theoretical result: <b>DPO is a one-sample contrastive
 * divergence.</b></p>
 *
 * <p>The contribution is <i>how</i> to pick the candidates. Random sampling
 * (RNCE) is the baseline; the paper's <b>MC Kernel</b> (Algorithm 1) samples
 * in proportion to the reward:</p>
 * <pre>
 *   input x, y₀
 *   do  sample {yᵢ}_{i=1..L} from the proposal μ
 *   do  compute wᵢ = exp(β·r_θ(x,yᵢ)) / Σ_{j=0..L} exp(β·r_θ(x,yⱼ))
 *   do  sample z ~ Categorical([w₀, w₁, …, w_L])
 *   output y_z
 * </pre>
 * <p>Sampling proportionally to the reward selects <b>hard negatives</b> —
 * dispreferred completions that the policy currently scores highly. Lemma 3.2
 * of the paper shows that a hard negative whose estimated reward exceeds the
 * preferred one produces a <i>larger</i> gradient magnitude, so the update is
 * more informative than on a random negative.</p>
 *
 * <h2>What this class provides</h2>
 * <ul>
 *   <li>{@link #rnceLoss} — the multi-candidate loss (Eq. 7), which reduces to
 *       DPO when {@code M = 1}.</li>
 *   <li>{@link #mcKernelWeights} — the categorical weights of Algorithm 1.</li>
 *   <li>{@link #selectHardNegative} — the sampling step that picks the hard
 *       negative from a candidate set.</li>
 * </ul>
 *
 * <p><b>Important.</b> The candidate set must contain the preferred completion
 * as one of its members, otherwise the loss would be minimising the wrong
 * thing.</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class ContrastiveDivergenceKernel {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private ContrastiveDivergenceKernel() {}

    // =====================================================================
    // The loss
    // =====================================================================

    /**
     * The multi-candidate contrastive-divergence loss (Eq. 7 of the paper).
     *
     * <pre>
     *   L = −β·r_θ(x, y₀) + log Σ_{i=0..M} exp(β·r_θ(x, yᵢ))
     * </pre>
     *
     * <p>With {@code M = 1} (one candidate besides the preferred one) this is
     * algebraically identical to {@code −log σ(β·(r₀ − r₁))}, i.e. the DPO
     * sigmoid loss. The implementation below uses the log-sum-exp form
     * directly, which is numerically better behaved than forming the
     * difference of two exponentials.</p>
     *
     * @param rewards   {@code [B, M+1]} — the implicit rewards of the preferred
     *                  completion (index 0) and the M candidates
     * @param beta      the reward temperature
     * @param preferredIndex the index of the preferred completion within each row
     * @return a scalar loss
     */
    public static Tensor rnceLoss(Tensor rewards, double beta, long preferredIndex) {
        if (rewards.dim() != 2) {
            throw new IllegalArgumentException(
                    "rewards must be [B, M+1], got dim=" + rewards.dim());
        }
        long m = rewards.size(1);
        if (preferredIndex < 0 || preferredIndex >= m) {
            throw new IllegalArgumentException(
                    "preferredIndex " + preferredIndex + " out of range [0, " + m + ")");
        }
        // β·r for every candidate.
        Tensor scaled = rewards.mul(new Scalar(beta));
        // The preferred completion's reward.
        Tensor preferred = scaled.select(1, preferredIndex);          // [B]
        // log Σ_i exp(β·r_i) — numerically stable via logsumexp.
        Tensor lse = logsumexp(scaled, new long[]{1L}, /*keepdim=*/false);  // [B]
        return lse.sub(preferred).mean();
    }

    /**
     * The loss with the preferred completion always at index 0.
     *
     * @param rewards {@code [B, M+1]} — index 0 is the preferred completion
     */
    public static Tensor rnceLoss(Tensor rewards, double beta) {
        return rnceLoss(rewards, beta, 0L);
    }

    /**
     * The loss built from log-probabilities rather than rewards.
     *
     * @param policyLogps {@code [B, M+1]} — the policy log-probs
     * @param refLogps    {@code [B, M+1]} — the reference log-probs
     */
    public static Tensor rnceLossFromLogps(Tensor policyLogps, Tensor refLogps,
                                           double beta, long preferredIndex) {
        return rnceLoss(policyLogps.sub(refLogps), beta, preferredIndex);
    }

    // =====================================================================
    // The MC Kernel
    // =====================================================================

    /**
     * The MC Kernel weights of Algorithm 1.
     *
     * <pre>
     *   wᵢ = exp(β·r_θ(x, yᵢ)) / Σ_{j=0..L} exp(β·r_θ(x, yⱼ))
     * </pre>
     *
     * <p>The weights are computed with a softmax over {@code β·r}, which is
     * algebraically the same expression but avoids the overflow that the
     * explicit {@code exp} / {@code sum} form suffers from when the rewards
     * are large.</p>
     *
     * @param rewards {@code [B, M]} — the implicit rewards of the candidates
     * @param beta    the reward temperature
     * @return {@code [B, M]} — each row sums to 1
     */
    public static Tensor mcKernelWeights(Tensor rewards, double beta) {
        return softmax(rewards.mul(new Scalar(beta)), /*dim=*/1);
    }

    /**
     * The MC Kernel: picks one candidate per row, in proportion to the
     * reward.
     *
     * <p>The sampling is done with {@code torch.multinomial}, which draws from
     * a categorical distribution over the (normalised) weights. Because the
     * weights come from a softmax they are guaranteed non-negative and sum to
     * one per row.</p>
     *
     * @param rewards {@code [B, M]}
     * @param beta    the reward temperature
     * @param replace whether to sample with replacement
     * @return {@code [B, 1]} — the index of the selected candidate per row
     */
    public static Tensor selectHardNegative(Tensor rewards, double beta, boolean replace) {
        Tensor weights = mcKernelWeights(rewards, beta);
        return multinomial(weights, /*num_samples=*/1L,
                replace, new org.bytedeco.pytorch.GeneratorOptional());
    }

    /**
     * The MC Kernel with a deterministic (arg-max) selection.
     *
     * <p>Useful for evaluation and for reproducible tests: the "hardest"
     * negative is the one with the highest reward, which is exactly what the
     * kernel would sample with the highest probability.</p>
     *
     * @param rewards {@code [B, M]}
     * @return {@code [B, 1]} — the index of the highest-reward candidate
     */
    public static Tensor selectHardNegativeArgmax(Tensor rewards) {
        return rewards.argmax(new org.bytedeco.pytorch.LongOptional(1L), /*keepdim=*/true);
    }

    /**
     * The MC-PO training loss with the hard negative selected <b>inside</b>
     * the objective.
     *
     * <p>This is the full Algorithm-1 pipeline for the offline case: the
     * candidate set is given, the kernel picks the hard negative, and the
     * resulting pair is scored with the DPO-style sigmoid loss. When the
     * candidate set has exactly two members the selection is trivial and the
     * result equals plain DPO.</p>
     *
     * <p>The selection is done with {@code argmax} rather than a stochastic
     * sample so that the loss is deterministic and differentiable-free: the
     * index is a discrete choice, and the gradient flows only through the
     * log-probabilities of the selected pair. This is the standard
     * "hard negative mining" relaxation used by contrastive training in
     * practice, and it is what makes the objective reproducible.</p>
     *
     * @param policyLogps {@code [B, M+1]} — index 0 is the preferred completion
     * @param refLogps    {@code [B, M+1]} — the reference log-probs (may be null
     *                    for a reference-free variant)
     * @param beta        the reward temperature
     * @param labelSmoothing ε for the sigmoid surrogate (0 disables it)
     * @return a scalar loss
     */
    public static Tensor mcPoLoss(Tensor policyLogps, Tensor refLogps,
                                   double beta, double labelSmoothing) {
        if (policyLogps.dim() != 2) {
            throw new IllegalArgumentException(
                    "policyLogps must be [B, M+1], got dim=" + policyLogps.dim());
        }
        long m = policyLogps.size(1);
        if (m < 2) {
            throw new IllegalArgumentException(
                    "MC-PO needs at least one candidate besides the preferred completion");
        }
        // The rewards of all candidates.
        Tensor rewards = (refLogps != null && refLogps.defined())
                ? policyLogps.sub(refLogps)
                : policyLogps;
        // The hard negative: the candidate with the highest reward among
        // indices 1..M-1 (index 0 is the preferred completion).
        Tensor candidateRewards = rewards.slice(1, new org.bytedeco.pytorch.LongOptional(1L),
                new org.bytedeco.pytorch.LongOptional(m), 1);
        Tensor hardIdx = candidateRewards.argmax(
                new org.bytedeco.pytorch.LongOptional(1L), /*keepdim=*/true);
        // Shift the candidate-local index back into the full row. The offset
        // MUST be added with an integer tensor: `add(Scalar)` would promote the
        // Long index to Float and `gather` would then reject it.
        Tensor offset = org.bytedeco.pytorch.global.torch.full(
                new long[]{hardIdx.size(0), 1L},
                new Scalar(1.0),
                new org.bytedeco.pytorch.TensorOptions(
                        org.bytedeco.pytorch.global.torch.ScalarType.Long));
        hardIdx = hardIdx.add(offset);
        // Gather the chosen and rejected log-probs.
        Tensor pC = gatherAlongDim(policyLogps, 0L);       // index 0 of each row
        Tensor pR = gatherIndex(policyLogps, hardIdx);
        Tensor rC = refLogps != null && refLogps.defined()
                ? gatherAlongDim(refLogps, 0L) : null;
        Tensor rR = refLogps != null && refLogps.defined()
                ? gatherIndex(refLogps, hardIdx) : null;

        // The DPO-style sigmoid surrogate on the selected pair.
        Tensor logits = pC.sub(pR);
        if (rC != null) {
            logits = logits.sub(rC.sub(rR));
        }
        logits = logits.mul(new Scalar(beta));
        if (labelSmoothing > 0.0) {
            Tensor pos = logits.sigmoid().log();
            Tensor neg = logits.neg().sigmoid().log();
            return pos.mul(new Scalar(-(1.0 - labelSmoothing)))
                    .add(neg.mul(new Scalar(-labelSmoothing)))
                    .mean();
        }
        return logits.sigmoid().log().neg().mean();
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /** Gathers a fixed column out of a {@code [B, M]} tensor. */
    private static Tensor gatherAlongDim(Tensor t, long index) {
        Tensor idx = org.bytedeco.pytorch.global.torch.full(
                new long[]{t.size(0), 1L},
                new Scalar((double) index),
                new org.bytedeco.pytorch.TensorOptions(org.bytedeco.pytorch.global.torch.ScalarType.Long));
        return org.bytedeco.pytorch.global.torch.gather(t, /*dim=*/1L, idx).squeeze(1);
    }

    /** Gathers a per-row column, where {@code idx} is {@code [B, 1]}. */
    private static Tensor gatherIndex(Tensor t, Tensor idx) {
        return org.bytedeco.pytorch.global.torch.gather(t, /*dim=*/1L, idx).squeeze(1);
    }
}
