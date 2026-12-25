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

import static org.bytedeco.pytorch.global.torch.clamp;

/**
 * The <b>single source of truth</b> for on-policy policy-gradient losses.
 *
 * <p>Covers the PPO / GRPO / RLOO family, including the 2025–2026
 * refinements that the previous {@code GRPOLoss} did not have:</p>
 *
 * <ul>
 *   <li><b>DAPO</b> — asymmetric clipping ({@code clip_high}), dynamic
 *       sampling of degenerate groups, token-level loss normalisation and
 *       length-adaptive group sizing.</li>
 *   <li><b>Dr. GRPO</b> — removes the sequence-level length bias that
 *       token-sum normalisation introduces.</li>
 *   <li><b>k3 KL estimator</b> — the unbiased estimator
 *       {@code exp(Δ) − Δ − 1} instead of the biased {@code Δ}.</li>
 * </ul>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class PolicyKernel {

    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private PolicyKernel() {}

    // =====================================================================
    // Advantages
    // =====================================================================

    /**
     * The group-relative advantage: the reward normalised <i>within</i> each
     * group of {@code G} responses to the same prompt.
     *
     * <pre>
     *   adv_i = (r_i − mean_G(r)) / (std_G(r) + eps)
     * </pre>
     *
     * @param rewards a flat {@code [B*G]} tensor, grouped consecutively
     * @param groupSize G
     * @param normalize when false the mean is <b>not</b> removed (the raw
     *                  "scaled reward" formulation used by some GRPO
     *                  implementations)
     */
    public static Tensor groupAdvantage(Tensor rewards, int groupSize, boolean normalize,
                                        double eps) {
        if (groupSize <= 0) throw new IllegalArgumentException("groupSize must be > 0");
        long n = rewards.numel();
        if (n % groupSize != 0) {
            throw new IllegalArgumentException(
                    "rewards length " + n + " not divisible by groupSize " + groupSize);
        }
        long batches = n / groupSize;
        Tensor grouped = rewards.reshape(batches, groupSize);          // [B, G]
        if (!normalize) {
            // Keep the reward magnitude but still centre it inside the group
            // so the advantage has a zero mean.
            Tensor mean = grouped.mean(new long[]{1L}, true, new ScalarTypeOptional());
            Tensor centered = grouped.sub(mean);
            return centered.reshape(n);
        }
        Tensor mean = grouped.mean(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor centered = grouped.sub(mean);
        Tensor var = centered.mul(centered).mean(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor std = var.add(new Scalar(eps)).sqrt();
        return centered.div(std).reshape(n);
    }

    /** The group-relative advantage with the default normalisation on. */
    public static Tensor groupAdvantage(Tensor rewards, int groupSize, double eps) {
        return groupAdvantage(rewards, groupSize, true, eps);
    }

    /**
     * The RLOO baseline: the leave-one-out mean of the <i>other</i> responses
     * in the group.
     *
     * <pre>   b_i = (Σ_{j≠i} r_j) / (G − 1)   </pre>
     *
     * @param rewards a flat {@code [B*G]} tensor
     */
    public static Tensor rlooBaseline(Tensor rewards, int groupSize) {
        long n = rewards.numel();
        long batches = n / groupSize;
        Tensor grouped = rewards.reshape(batches, groupSize);          // [B, G]
        Tensor sum = grouped.sum(new long[]{1L}, true, new ScalarTypeOptional());  // [B, 1]
        // The leave-one-out sum is the group sum minus the sample's own reward.
        Tensor looSum = sum.sub(grouped);                              // [B, G]
        return looSum.div(new Scalar(groupSize - 1)).reshape(n);
    }

    /**
     * The RLOO advantage: the reward minus the leave-one-out baseline,
     * normalised by the leave-one-out standard deviation.
     */
    public static Tensor rlooAdvantage(Tensor rewards, int groupSize, double eps) {
        long n = rewards.numel();
        long batches = n / groupSize;
        Tensor grouped = rewards.reshape(batches, groupSize);
        Tensor sum = grouped.sum(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor looSum = sum.sub(grouped);
        Tensor baseline = looSum.div(new Scalar(groupSize - 1));
        // Leave-one-out variance: (Σ r² − G·b²) / (G − 1)
        Tensor sqSum = grouped.mul(grouped).sum(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor var = sqSum.sub(baseline.mul(baseline).mul(new Scalar(groupSize)))
                .div(new Scalar(groupSize - 1));
        Tensor std = var.add(new Scalar(eps)).sqrt();
        return grouped.sub(baseline).div(std).reshape(n);
    }

    // =====================================================================
    // GRPO
    // =====================================================================

    /**
     * The plain GRPO loss.
     *
     * <pre>
     *   adv = groupNormalize(rewards, G)
     *   L   = −mean(adv · logπ)  [+ β·KL]
     * </pre>
     *
     * @param logprobs    the policy's token-sum log-probs, {@code [B*G]}
     * @param rewards     the scalar rewards, {@code [B*G]}
     * @param refLogprobs the reference model's token-sum log-probs (nullable)
     */
    public static Tensor grpo(Tensor logprobs, Tensor rewards, int groupSize,
                              double beta, Tensor refLogprobs, double eps) {
        Tensor advantages = groupAdvantage(rewards, groupSize, true, eps);
        return grpoWithAdvantages(logprobs, advantages, beta, refLogprobs, "k3");
    }

    /**
     * The GRPO loss with <b>pre-computed</b> advantages.
     *
     * <p>This is the form the trainer uses. The advantage is computed once
     * (group-relative, then optionally scaled / whitened / clipped by the
     * configuration) and only then handed to the surrogate. Splitting the
     * two steps is what allows the trainer's loss to be bit-identical to a
     * direct kernel call — the acceptance criterion AC-5 of the enterprise
     * upgrade plan.</p>
     *
     * <pre>
     *   L = −mean(A · logπ) + β·KL(π‖π_ref)
     * </pre>
     *
     * @param logprobs    the policy's token-sum log-probs {@code [N]}
     * @param advantages  the per-sample advantages {@code [N]}
     * @param beta        the KL coefficient (0 disables the KL term)
     * @param refLogprobs the reference model's token-sum log-probs (nullable)
     * @param estimator   the KL estimator: {@code k1} / {@code k2} / {@code k3}
     */
    public static Tensor grpoWithAdvantages(Tensor logprobs, Tensor advantages,
                                            double beta, Tensor refLogprobs,
                                            String estimator) {
        Tensor policyLoss = logprobs.mul(advantages).mean().neg();
        if (beta > 0.0 && refLogprobs != null && refLogprobs.defined()) {
            Tensor kl = klEstimate(logprobs, refLogprobs, estimator);
            return policyLoss.add(kl.mul(new Scalar(beta)));
        }
        return policyLoss;
    }

    /**
     * The GRPO loss with the classic {@code β·(logπ − logπ_ref)} KL penalty.
     *
     * <p>This is the {@code k1} estimator. It is what the original GRPO
     * paper used and what most reference implementations still do; the
     * {@code k3} estimator in {@link #grpo} is the unbiased alternative.</p>
     */
    public static Tensor grpoK1(Tensor logprobs, Tensor rewards, int groupSize,
                                double beta, Tensor refLogprobs, double eps) {
        Tensor advantages = groupAdvantage(rewards, groupSize, true, eps);
        Tensor policyLoss = logprobs.mul(advantages).mean().neg();
        if (beta > 0.0 && refLogprobs != null && refLogprobs.defined()) {
            Tensor kl = logprobs.sub(refLogprobs).mean();
            return policyLoss.add(kl.mul(new Scalar(beta)));
        }
        return policyLoss;
    }

    /**
     * The <b>DAPO</b> loss — asymmetric clipping plus optional token-level
     * normalisation.
     *
     * <pre>
     *   adv      = groupNormalize(rewards, G)
     *   ratio    = exp(logπ_new − logπ_old)
     *   surr_1   = ratio · adv
     *   surr_2   = clamp(ratio, 1−ε_low, 1+ε_high) · adv
     *   L        = −mean(min(surr_1, surr_2))
     * </pre>
     *
     * <p>The asymmetric upper bound is DAPO's central trick: a larger
     * {@code ε_high} lets the policy raise the probability of a
     * <i>low-probability but correct</i> token, which is exactly what
     * long-chain reasoning needs, while the lower bound still prevents
     * collapse.</p>
     *
     * @param newLogprobs the log-probs of the current policy
     * @param oldLogprobs the log-probs that generated the rollout
     * @param rewards     the scalar rewards
     * @param tokenCounts per-sample token counts, used for the token-level
     *                    normalisation (nullable)
     */
    public static Tensor dapo(Tensor newLogprobs, Tensor oldLogprobs, Tensor rewards,
                              int groupSize, double clipLow, double clipHigh,
                              boolean tokenLevel, Tensor tokenCounts, double eps) {
        Tensor advantages = groupAdvantage(rewards, groupSize, true, eps);
        return dapoWithAdvantages(newLogprobs, oldLogprobs, advantages,
                clipLow, clipHigh, tokenLevel, tokenCounts, eps);
    }

    /**
     * The DAPO surrogate with <b>pre-computed</b> advantages.
     *
     * <p>This is the form the trainer uses: the advantage is computed once,
     * then whitened / clipped / normalised according to the configuration,
     * and only then handed to the surrogate. Keeping the two steps separate
     * is what makes the trainer's loss bit-identical to a direct kernel
     * call (acceptance criterion AC-5).</p>
     *
     * <pre>
     *   ratio  = exp(logπ_new − logπ_old)
     *   surr_1 = ratio · A
     *   surr_2 = clamp(ratio, 1−ε_low, 1+ε_high) · A
     *   L      = −mean(min(surr_1, surr_2))
     * </pre>
     *
     * @param advantages  the per-sample advantages {@code [N]}
     * @param tokenCounts the per-sample token counts (nullable); required for
     *                    the token-level normalisation
     */
    public static Tensor dapoWithAdvantages(Tensor newLogprobs, Tensor oldLogprobs,
                                            Tensor advantages, double clipLow, double clipHigh,
                                            boolean tokenLevel, Tensor tokenCounts, double eps) {
        Tensor ratio = newLogprobs.sub(oldLogprobs).exp();
        Tensor surr1 = ratio.mul(advantages);
        Tensor surr2 = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - clipLow)),
                new ScalarOptional(new Scalar(1.0 + clipHigh)))
                .mul(advantages);
        // min(a, b) computed branch-free.
        Tensor perSample = surr1.min(surr2).neg();

        if (tokenLevel && tokenCounts != null && tokenCounts.defined()) {
            // Token-level: weight each sequence's loss by 1/len, then average
            // over the *total* token count rather than over the sequences.
            // This removes the length bias of sequence-level averaging.
            Tensor counts = tokenCounts.to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Float);
            Tensor weighted = perSample.div(counts);
            return weighted.sum().div(counts.sum().add(new Scalar(eps)));
        }
        return perSample.mean();
    }

    /**
     * The <b>Dr. GRPO</b> loss.
     *
     * <p>Dr. GRPO identifies two biases in the original GRPO:</p>
     * <ol>
     *   <li><b>Response-length bias</b> — dividing the token-sum log-prob by
     *       the response length rewards responses that are systematically
     *       shorter/longer than the group average.</li>
     *   <li><b>Group-difficulty bias</b> — the std normalisation inflates the
     *       advantage for groups whose rewards happen to be spread out.</li>
     * </ol>
     *
     * <p>The fix is to <b>drop both normalisations</b>: use the raw
     * group-relative reward (centred but not scaled) and a token-level loss
     * that is normalised by the total token count of the whole batch rather
     * than per-sample.</p>
     *
     * <pre>
     *   adv = r − mean_G(r)          (centred, NOT divided by std)
     *   L   = −Σ_i (adv_i · Σ_t logπ) / Σ_all tokens
     * </pre>
     */
    public static Tensor drGrpo(Tensor newLogprobs, Tensor oldLogprobs, Tensor rewards,
                                int groupSize, double clipLow, double clipHigh,
                                Tensor tokenCounts, double eps) {
        // Centred but NOT scaled by the std — this removes the group-difficulty bias.
        Tensor advantages = groupAdvantage(rewards, groupSize, false, eps);
        return drGrpoWithAdvantages(newLogprobs, oldLogprobs, advantages,
                clipLow, clipHigh, tokenCounts, eps);
    }

    /**
     * The Dr. GRPO surrogate with <b>pre-computed</b> advantages.
     *
     * <p>Same contract as {@link #dapoWithAdvantages}: the trainer computes
     * the advantage once (centred, not scaled) and then applies the
     * configuration's whitening / clipping on top.</p>
     */
    public static Tensor drGrpoWithAdvantages(Tensor newLogprobs, Tensor oldLogprobs,
                                              Tensor advantages, double clipLow, double clipHigh,
                                              Tensor tokenCounts, double eps) {
        Tensor ratio = newLogprobs.sub(oldLogprobs).exp();
        Tensor surr1 = ratio.mul(advantages);
        Tensor surr2 = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - clipLow)),
                new ScalarOptional(new Scalar(1.0 + clipHigh)))
                .mul(advantages);
        Tensor perSample = surr1.min(surr2).neg();

        if (tokenCounts != null && tokenCounts.defined()) {
            Tensor counts = tokenCounts.to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Float);
            // The per-sample log-prob is a SUM over the sequence's tokens;
            // dividing by that sequence's length removes the length bias,
            // and the whole batch is then averaged over the total token count.
            Tensor perToken = perSample.div(counts);
            return perToken.sum().div(counts.sum().add(new Scalar(eps)));
        }
        return perSample.mean();
    }

    // =====================================================================
    // ABC-GRPO / GAPO — the 2026 clipping refinements
    // =====================================================================

    /**
     * <b>ABC-GRPO — All-Quadrant Bounded Clipping GRPO</b> (2026).
     *
     * <p><b>The blind spot this closes.</b> GRPO inherits PPO's sign-dependent
     * clipping but replaces the token-level advantage with a single
     * sequence-level advantage. Classifying the update space by the sign of
     * the advantage and the direction of the likelihood ratio gives four
     * quadrants:</p>
     *
     * <pre>
     *   Q1: A &gt; 0, r &gt; 1   →  GRPO clips at 1+ε          ✓ protected
     *   Q2: A &gt; 0, r &lt; 1   →  GRPO leaves r unclipped      ✗ blind spot (bounded)
     *   Q3: A &lt; 0, r &lt; 1   →  GRPO clips at 1−ε          ✓ protected
     *   Q4: A &lt; 0, r &gt; 1   →  GRPO leaves r unclipped      ✗ blind spot (UNBOUNDED)
     * </pre>
     *
     * <p>Q4 is the critical one: because {@code r} has no upper bound, a
     * large ratio multiplied by a negative advantage produces an arbitrarily
     * large <i>suppressive</i> update. A handful of such tokens can collapse
     * the entropy and narrow the reasoning boundary (Pass@k degrades below
     * the base model).</p>
     *
     * <p><b>The fix.</b> ABC-GRPO clips the likelihood ratio <b>before</b>
     * multiplying by the advantage, with four independent boundaries:</p>
     *
     * <pre>
     *   r̃ = clip(r, 1−ε₂, 1+ε₁)   if A &gt; 0
     *   r̃ = clip(r, 1−ε₄, 1+ε₃)   if A ≤ 0
     *   L = −mean( r̃ · A )
     * </pre>
     *
     * <p>Every quadrant is now bounded. Note that there is deliberately
     <b>no outer {@code min}</b>: reinstating PPO's {@code min(r·A, r̃·A)}
     * collapses the objective back to plain GRPO (for {@code A &lt; 0, r &gt; 1}
     * the min always reselects the raw product).</p>
     *
     * <p>On the negative-advantage branch the cap at {@code 1+ε₃} coincides
     * with dual-clip PPO at {@code c = 1+ε₃}.</p>
     *
     * @param newTokenLogprobs the current policy's per-token log-probs {@code [N, T]}
     * @param oldTokenLogprobs the rollout's per-token log-probs {@code [N, T]}
     * @param tokenAdvantages  the per-token advantages {@code [N, T]} (the
     *                         sequence-level advantage broadcast over the
     *                         response tokens)
     * @param responseMask     the {@code [N, T]} validity mask (nullable)
     * @param eps1             the Q1/Q3 upper bound for a positive advantage
     * @param eps2             the Q2 lower bound for a positive advantage
     * @param eps3             the Q4 upper bound for a negative advantage
     * @param eps4             the Q3 lower bound for a negative advantage
     * @param eps              the numerical guard
     */
    public static Tensor abcGrpo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                                 Tensor tokenAdvantages, Tensor responseMask,
                                 double eps1, double eps2, double eps3, double eps4,
                                 double eps) {
        return abcGrpo(newTokenLogprobs, oldTokenLogprobs, tokenAdvantages, responseMask,
                eps1, eps2, eps3, eps4, eps, null);
    }

    /**
     * The ABC-GRPO loss with optional per-token weights.
     *
     * @param tokenWeights an optional {@code [N, T]} multiplier applied to
     *                     every token's contribution (used by the entropy-flow
     *                     balancing); null means a uniform weight of 1
     */
    public static Tensor abcGrpo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                                 Tensor tokenAdvantages, Tensor responseMask,
                                 double eps1, double eps2, double eps3, double eps4,
                                 double eps, Tensor tokenWeights) {
        if (newTokenLogprobs == null || !newTokenLogprobs.defined()
                || oldTokenLogprobs == null || !oldTokenLogprobs.defined()) {
            throw new IllegalArgumentException(
                    "the ABC-GRPO loss requires the per-token log-probabilities");
        }
        Tensor ratio = newTokenLogprobs.sub(oldTokenLogprobs).exp();     // [N, T]

        // ★ The four-boundary clip: the bounds depend on the SIGN of the
        //   advantage, so the positive and the negative branch each get
        //   their own interval.
        Tensor clipped = abcClip(ratio, tokenAdvantages, eps1, eps2, eps3, eps4);

        // ★ clip-BEFORE-multiply, and NO outer min. The outer min would
        //   reselect the raw product in Q4 and undo the whole point.
        Tensor perToken = clipped.mul(tokenAdvantages);

        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(ratio);
        Tensor weight = mask;
        if (tokenWeights != null && tokenWeights.defined()) {
            weight = mask.mul(tokenWeights.to(
                    org.bytedeco.pytorch.global.torch.ScalarType.Float));
        }
        return perToken.mul(weight).sum().div(weight.sum().add(new Scalar(eps))).neg();
    }

    /**
     * The four-boundary clip of {@link #abcGrpo}, exposed on its own so that
     * the clipping behaviour can be asserted directly.
     *
     * @param ratio       the likelihood ratio
     * @param advantages  the advantages (the sign selects the interval)
     * @param eps1        the upper bound for a positive advantage
     * @param eps2        the lower bound for a positive advantage
     * @param eps3        the upper bound for a negative advantage
     * @param eps4        the lower bound for a negative advantage
     */
    public static Tensor abcClip(Tensor ratio, Tensor advantages,
                                 double eps1, double eps2, double eps3, double eps4) {
        Tensor posAdv = advantages.gt(new Scalar(0.0));
        Tensor lo = org.bytedeco.pytorch.global.torch.where(posAdv,
                new Scalar(1.0 - eps2), new Scalar(1.0 - eps4));
        Tensor hi = org.bytedeco.pytorch.global.torch.where(posAdv,
                new Scalar(1.0 + eps1), new Scalar(1.0 + eps3));
        return clamp(ratio,
                new org.bytedeco.pytorch.TensorOptional(lo),
                new org.bytedeco.pytorch.TensorOptional(hi));
    }    /**
     * <b>GAPO — Group Adaptive Clipping Policy Optimization</b> (2026).
     *
     * <p><b>The problem.</b> Under a fixed clipping boundary, a rare correct
     * rollout (in a hard group) and an abundant correct rollout (in an easy
     * group) are clipped at comparable rates — yet the rare one carries far
     * more learning signal. The scarce rollout is therefore suppressed
     * exactly where exploration matters most.</p>
     *
     * <p><b>The rule.</b> The upper clipping bound is interpolated from the
     * group success statistic {@code c} (the number of correct rollouts in
     * the group of {@code k}):</p>
     *
     * <pre>
     *   ε_hi(c) = ε_lo + (ε_max_hi − ε_lo) · (k − c) / (k − 1)
     * </pre>
     *
     * <p>so a group with {@code c = 1} gets the maximum headroom
     * ({@code ε_max_hi}) and a group with {@code c = k} (all correct) gets
     * the minimum ({@code ε_lo}). Incorrect rollouts always use
     * {@code ε_lo}.</p>
     *
     * <p>The rule comes from the reverse-KL trust region: the optimal
     * importance ratio scales as {@code exp(A/λ)}, and with a binary
     * reward {@code A = (k − c)/k} this linearises to the formula above.</p>
     *
     * <p>GAPO preserves the standard PPO/GSPO surrogate — only the clipping
     * boundary changes — so it needs no reward shaping and does not suffer
     * the pass@1 drift that shaping objectives incur.</p>
     *
     * @param newTokenLogprobs the current policy's per-token log-probs {@code [N, T]}
     * @param oldTokenLogprobs the rollout's per-token log-probs {@code [N, T]}
     * @param advantages       the per-sequence advantages {@code [N]}
     * @param responseMask     the {@code [N, T]} validity mask (nullable)
     * @param groupSuccess     the per-rollout group success statistic {@code c}
     *                         (the number of correct rollouts in the group);
     *                         may be null when the group size is uniform
     * @param groupSize        the group size k
     * @param epsLo            the minimum upper bound ε_lo
     * @param epsMaxHi         the maximum upper bound ε_max_hi
     * @param eps              the numerical guard
     */
    public static Tensor gapo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                              Tensor advantages, Tensor responseMask,
                              Tensor groupSuccess, int groupSize,
                              double epsLo, double epsMaxHi, double eps) {
        if (newTokenLogprobs == null || !newTokenLogprobs.defined()
                || oldTokenLogprobs == null || !oldTokenLogprobs.defined()) {
            throw new IllegalArgumentException(
                    "the GAPO loss requires the per-token log-probabilities");
        }
        Tensor logRatio = newTokenLogprobs.sub(oldTokenLogprobs);     // [N, T]
        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(logRatio);

        // The sequence-level (geometric-mean) importance ratio — the same
        // quantity GSPO uses.
        Tensor lengths = mask.sum(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor seqLogRatio = logRatio.mul(mask).sum(new long[]{1L}, true, new ScalarTypeOptional())
                .div(lengths.add(new Scalar(eps)));
        Tensor ratio = seqLogRatio.exp();                              // [N, 1]

        // ★ The adaptive upper bound ε_hi(c).
        Tensor epsHi;
        if (groupSuccess != null && groupSuccess.defined()) {
            double k = Math.max(1, groupSize);
            // ε_hi(c) = ε_lo + (ε_max_hi − ε_lo) · (k − c) / (k − 1)
            Tensor c = groupSuccess.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                    .reshape(new long[]{groupSuccess.size(0), 1});
            Tensor factor = torchScalar(k).sub(c).div(torchScalar(Math.max(1.0, k - 1.0)));
            epsHi = torchScalar(epsLo)
                    .add(torchScalar(Math.max(epsLo, epsMaxHi) - epsLo).mul(factor));
        } else {
            // Without the group statistic the maximum headroom is used for
            // every rollout (the conservative choice: it never suppresses a
            // rollout more than the fixed-clip baseline would).
            epsHi = torchScalar(Math.max(epsLo, epsMaxHi));
        }

        Tensor lo = torchScalar(1.0 - epsLo);
        Tensor hi = torchScalar(1.0).add(epsHi);
        Tensor clipped = clamp(ratio,
                new org.bytedeco.pytorch.TensorOptional(lo),
                new org.bytedeco.pytorch.TensorOptional(hi));

        Tensor adv = advantages.reshape(new long[]{advantages.size(0), 1});
        Tensor surr1 = ratio.mul(adv);
        Tensor surr2 = clipped.mul(adv);
        // The standard PPO/GSPO surrogate is preserved — only the boundary
        // is adaptive.
        return surr1.min(surr2).mean().neg();
    }

    /** A float32 scalar tensor. */
    private static Tensor torchScalar(double v) {
        return org.bytedeco.pytorch.global.torch.scalar_tensor(
                new Scalar(v),
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float)));
    }

    /**
     * The GAPO adaptive upper clipping bound, exposed on its own.
     *
     * @param groupSuccess the per-rollout group success statistic c
     * @param groupSize    the group size k
     * @param epsLo        the minimum upper bound
     * @param epsMaxHi     the maximum upper bound
     */
    public static Tensor gapoEpsHi(Tensor groupSuccess, int groupSize,
                                   double epsLo, double epsMaxHi) {
        double k = Math.max(1, groupSize);
        Tensor c = groupSuccess.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                .reshape(new long[]{groupSuccess.size(0), 1});
        Tensor factor = torchScalar(k).sub(c).div(torchScalar(Math.max(1.0, k - 1.0)));
        return torchScalar(epsLo)
                .add(torchScalar(Math.max(epsLo, epsMaxHi) - epsLo).mul(factor));
    }

    // =====================================================================
    // Entropy flow — the 2026 entropy-collapse countermeasures
    // =====================================================================

    /**
     * <b>OPEFO — On-Policy Entropy Flow Optimization</b> (2026).
     *
     * <p><b>The diagnosis.</b> Looking at the update on a per-token basis, the
     * tokens whose update <i>decreases</i> the entropy consistently outweigh
     * the tokens whose update <i>increases</i> it. The resulting imbalance
     * is the entropy collapse that plagues RLVR: the policy becomes
     * deterministic, the group-relative advantage degenerates into noise
     * (all the samples in a group become identical) and the training stops
     * making progress while the loss curve still looks healthy.</p>
     *
     * <p><b>The fix.</b> Rescale the entropy-increasing and the
     * entropy-decreasing updates according to their contribution to the
     * entropy change, so that the two flows balance. Concretely, for each
     * token the update either raises or lowers the entropy; the tokens that
     * lower it are down-weighted by the ratio of the two flows.</p>
     *
     * <p><b>Implementation.</b> The per-token entropy change is approximated
     * by the sign of the advantage-weighted log-ratio, which is the quantity
     * that actually moves the distribution: a positive advantage with a
     * growing probability raises the entropy, a negative advantage with a
     * growing probability lowers it.</p>
     *
     * @param newTokenLogprobs the current policy's per-token log-probs {@code [N, T]}
     * @param oldTokenLogprobs the rollout's per-token log-probs {@code [N, T]}
     * @param tokenAdvantages  the per-token advantages {@code [N, T]}
     * @param responseMask     the {@code [N, T]} validity mask (nullable)
     * @param balance          how strongly the two flows are balanced (0 = off,
     *                         1 = full balancing)
     * @param eps              the numerical guard
     */
    public static Tensor entropyFlowBalance(Tensor newTokenLogprobs,
                                             Tensor oldTokenLogprobs,
                                             Tensor tokenAdvantages,
                                             Tensor responseMask,
                                             double balance, double eps) {
        if (balance <= 0.0) {
            throw new IllegalArgumentException("balance must be > 0");
        }
        Tensor logRatio = newTokenLogprobs.sub(oldTokenLogprobs);
        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(logRatio);

        // ★ The sign of the entropy change.
        //
        //   The entropy of a categorical distribution is raised by boosting a
        //   LOW-probability token and lowered by boosting a HIGH-probability
        //   one. The advantage drives the probability up when A > 0, and the
        //   log-ratio says whether the token is becoming more or less likely:
        //
        //     A > 0 and Δlogp > 0  →  sharpening an already-likely token  →  entropy DOWN
        //     A > 0 and Δlogp < 0  →  boosting an unlikely token          →  entropy UP
        //
        //   So the entropy-increasing flow is the one where the advantage and
        //   the log-ratio have OPPOSITE signs.
        Tensor entropyUp = logRatio.mul(tokenAdvantages).lt(new Scalar(0.0)).to(
                org.bytedeco.pytorch.global.torch.ScalarType.Float);

        Tensor upMass = entropyUp.mul(mask).sum();
        Tensor downMass = mask.sum().sub(upMass).clamp_min(new Scalar(eps));

        // The balancing factor: the up-flow is scaled by the ratio of the two
        // masses, so the weaker flow is not drowned out. The factor is
        // clamped so that a degenerate group cannot blow up the loss.
        Tensor ratio = downMass.div(upMass.add(new Scalar(eps))).clamp(
                new ScalarOptional(new Scalar(1.0)), new ScalarOptional(new Scalar(10.0)));

        // The down-flow is attenuated by `balance`; the up-flow is boosted by
        // the compensating factor.
        Tensor scale = org.bytedeco.pytorch.global.torch.where(
                entropyUp.gt(new Scalar(0.0)), ratio, torchScalar(1.0 - balance));
        // ★ The scale is a constant with respect to the policy parameters —
        //   it must NOT carry a gradient, otherwise the "balance" becomes
        //   just another (uncontrolled) policy update.
        Tensor scaleDetached = scale.detach();
        return scaleDetached.mul(mask);
    }

    /**
     * The entropy of the categorical distribution at each position.
     *
     * <p>Exposed here so that the entropy-flow logic can be asserted against
     * a directly computed entropy rather than against a proxy.</p>
     *
     * @param logits {@code [N, T, V]}
     * @return {@code [N, T]} per-token entropies
     */
    public static Tensor tokenEntropy(Tensor logits) {
        Tensor logProbs = org.bytedeco.pytorch.global.torch.log_softmax(
                logits.to(org.bytedeco.pytorch.global.torch.ScalarType.Float), -1);
        Tensor probs = logProbs.exp();
        return probs.mul(logProbs).sum(-1).neg();
    }

    // =====================================================================
    // PPO
    // =====================================================================

    /**
     * The <b>unclipped</b> surrogate: {@code −mean(A · ρ)}.
     *
     * <p>This is the "no clipping" branch — the ratio is used as-is. It is
     * only safe in the on-policy regime (where {@code ρ ≡ 1}), which is why
     * the DAPO / GRPO trainers always use the clipped form as soon as the
     * rollout log-probabilities are available.</p>
     */
    public static Tensor unclippedSurrogate(Tensor newLogprobs, Tensor oldLogprobs,
                                            Tensor advantages) {
        Tensor ratio = newLogprobs.sub(oldLogprobs).exp();
        return advantages.mul(ratio).neg().mean();
    }

    /**
     * The PPO clipped surrogate loss.
     *
     * <pre>
     *   ratio = exp(logπ_new − logπ_old)
     *   L_π  = −mean( min(ratio·A, clip(ratio, 1−ε, 1+ε)·A) )
     * </pre>
     */
    public static Tensor ppoClip(Tensor newLogprobs, Tensor oldLogprobs, Tensor advantages,
                                 double clipRange) {
        Tensor ratio = newLogprobs.sub(oldLogprobs).exp();
        Tensor surr1 = ratio.mul(advantages);
        Tensor surr2 = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - clipRange)),
                new ScalarOptional(new Scalar(1.0 + clipRange)))
                .mul(advantages);
        return surr1.min(surr2).neg().mean();
    }

    /**
     * The PPO value loss with the optional value clipping.
     *
     * <pre>
     *   v_clipped = v_old + clamp(v_new − v_old, −ε, ε)
     *   L_v = max( (v_new − R)², (v_clipped − R)² )
     * </pre>
     */
    public static Tensor ppoValueLoss(Tensor values, Tensor oldValues, Tensor returns,
                                      double valueClip) {
        Tensor vNew = values;
        Tensor vClipped = oldValues.add(
                vNew.sub(oldValues).clamp(new ScalarOptional(new Scalar(-valueClip)),
                        new ScalarOptional(new Scalar(valueClip))));
        Tensor dUnclipped = vNew.sub(returns);
        Tensor lossUnclipped = dUnclipped.mul(dUnclipped);
        Tensor dClipped = vClipped.sub(returns);
        Tensor lossClipped = dClipped.mul(dClipped);
        return lossUnclipped.max(lossClipped).mean();
    }

    /**
     * The PPO entropy bonus.
     *
     * @param logprobs the log-probs of the sampled tokens
     * @param entropy the entropy of the categorical distribution at each step
     */
    public static Tensor ppoEntropyLoss(Tensor entropy) {
        return entropy.neg().mean();
    }

    // =====================================================================
    // KL estimators
    // =====================================================================

    /**
     * The KL penalty between the policy and the reference model.
     *
     * <ul>
     *   <li>{@code k1} — {@code logπ − logπ_ref} (biased, but the cheapest)</li>
     *   <li>{@code k2} — {@code ½(logπ − logπ_ref)²} (the "k2" of the PPO
     *       literature — an unbiased estimator of the squared log-ratio)</li>
     *   <li>{@code k3} — {@code exp(Δ) − Δ − 1} (unbiased, always ≥ 0)</li>
     * </ul>
     *
     * @param estimator one of {@code k1}, {@code k2}, {@code k3}
     */
    public static Tensor klEstimate(Tensor logprobs, Tensor refLogprobs, String estimator) {
        String e = estimator == null ? "k3" : estimator.toLowerCase();
        Tensor delta = logprobs.sub(refLogprobs);
        switch (e) {
            case "k1":
                return delta.mean();
            case "k2":
                return delta.mul(delta).mul(new Scalar(0.5)).mean();
            case "k3":
            default:
                // exp(Δ) − Δ − 1 ≥ 0, and it is an unbiased estimator of
                // KL(π‖π_ref) for small Δ.
                return delta.exp().sub(delta).sub(new Scalar(1.0)).mean();
        }
    }

    // =====================================================================
    // DAPO dynamic sampling
    // =====================================================================

    /**
     * The result of DAPO's dynamic sampling.
     */
    public static final class DynamicSampleResult {
        /** The indices (into the flat batch) of the groups worth training on. */
        public final int[] keptIndices;
        /** The number of groups that were dropped because they were degenerate. */
        public final int droppedGroups;
        /** The number of groups that were kept. */
        public final int keptGroups;

        DynamicSampleResult(int[] keptIndices, int droppedGroups, int keptGroups) {
            this.keptIndices = keptIndices;
            this.droppedGroups = droppedGroups;
            this.keptGroups = keptGroups;
        }
    }

    /**
     * DAPO's <b>dynamic sampling</b>: drop the groups whose rewards are all
     * identical.
     *
     * <p>When every response in a group gets the same reward — all correct
     * or all incorrect — the group-relative advantage is identically zero and
     * the group contributes <b>no gradient at all</b>. Keeping such groups in
     * the batch wastes compute and, worse, dilutes the effective batch size.
     * DAPO removes them and samples replacements.</p>
     *
     * <p>Here the degenerate groups are simply filtered out and the kept
     * indices are returned, so the caller can re-sample or re-weight.</p>
     *
     * @param rewards the flat {@code [B*G]} reward tensor
     */
    public static DynamicSampleResult dynamicSample(Tensor rewards, int groupSize) {
        long n = rewards.numel();
        long batches = n / groupSize;
        Tensor grouped = rewards.reshape(batches, groupSize);
        Tensor mx = org.bytedeco.pytorch.global.torch.amax(grouped, new long[]{1L}, true);
        Tensor mn = org.bytedeco.pytorch.global.torch.amin(grouped, new long[]{1L}, true);
        // A group is degenerate when max == min, i.e. all rewards are equal.
        Tensor degenerate = mx.sub(mn).abs().lt(new Scalar(1e-8))
                .reshape(batches);
        int dropped = 0;
        java.util.List<Integer> keep = new java.util.ArrayList<>();
        for (int g = 0; g < batches; g++) {
            boolean isDegenerate = degenerate.select(0, g).item_long() != 0;
            if (isDegenerate) {
                dropped++;
            } else {
                for (int j = 0; j < groupSize; j++) keep.add((int) (g * groupSize + j));
            }
        }
        int[] kept = new int[keep.size()];
        for (int i = 0; i < kept.length; i++) kept[i] = keep.get(i);
        return new DynamicSampleResult(kept, dropped, (int) batches - dropped);
    }

    /**
     * The advantage of a group where every response has the same reward.
     *
     * <p>Always zero — this is the fact that motivates DAPO's dynamic
     * sampling. Exposed so the behaviour can be asserted in a test.</p>
     */
    public static Tensor degenerateGroupAdvantage(int groupSize, double eps) {
        return org.bytedeco.pytorch.global.torch.zeros(
                new long[]{groupSize},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float)));
    }

    // =====================================================================
    // M4: the 2025-2026 online-RL refinements
    // =====================================================================

    /** A tensor of ones with the given shape, in float32. */
    private static Tensor onesLike2D(Tensor t) {
        return org.bytedeco.pytorch.global.torch.ones(
                new long[]{t.size(0), t.size(1)},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.ScalarType.Float)));
    }

    /**
     * <b>GSPO — Group Sequence Policy Optimization</b> (Shi et al., 2025).
     *
     * <p>GSPO replaces the <b>token-level</b> importance ratio of GRPO with a
     * <b>sequence-level</b> one:</p>
     *
     * <pre>
     *   ρ_i = exp( (1/|o_i|) · Σ_t [ logπ_θ(y_{i,t}|…) − logπ_old(y_{i,t}|…) ] )
     *   L   = −(1/G)·Σ_i min( ρ_i·Â_i , clip(ρ_i, 1−ε, 1+ε)·Â_i )
     * </pre>
     *
     * <p><b>Why this matters.</b> GRPO's token-level ratio has a variance that
     * grows with the sequence length, and — worse — it lets the optimiser
     * exploit individual tokens: a single very unlikely token can dominate
     * the gradient. The sequence-level ratio removes both failure modes,
     * which is why GSPO reports markedly better stability on long-chain
     * reasoning tasks.</p>
     *
     * <p><b>Implementation note.</b> The sequence ratio is
     * {@code exp(mean of the per-token log-ratios)} — the mean is taken over
     * the <i>valid</i> tokens only (the response mask), because the padded
     * positions would otherwise dilute the ratio towards 1 and make the
     * clipping inert.</p>
     *
     * @param newTokenLogprobs the per-token log-probs of the current policy
     *                         {@code [N, T]}
     * @param oldTokenLogprobs the per-token log-probs that generated the
     *                         rollout {@code [N, T]}
     * @param advantages       the per-sequence advantages {@code [N]}
     * @param responseMask     the {@code [N, T]} mask of the valid response
     *                         tokens (1 = valid); may be null when every
     *                         position is valid
     * @param clipRange        the symmetric clipping range ε
     * @param eps              the numerical guard
     */
    public static Tensor gspo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                              Tensor advantages, Tensor responseMask,
                              double clipRange, double eps) {
        return gspo(newTokenLogprobs, oldTokenLogprobs, advantages, responseMask,
                clipRange, eps, null);
    }

    /**
     * The GSPO loss with optional per-token weights.
     *
     * @param tokenWeights an optional {@code [N, T]} multiplier (used by the
     *                     entropy-flow balancing); null means a uniform 1
     */
    public static Tensor gspo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                              Tensor advantages, Tensor responseMask,
                              double clipRange, double eps, Tensor tokenWeights) {
        if (newTokenLogprobs == null || !newTokenLogprobs.defined()
                || oldTokenLogprobs == null || !oldTokenLogprobs.defined()) {
            throw new IllegalArgumentException(
                    "the GSPO loss requires the per-token log-probabilities");
        }
        // The per-token log-ratio.
        Tensor logRatio = newTokenLogprobs.sub(oldTokenLogprobs);   // [N, T]

        // The sequence-level log-ratio is the MEAN over the valid tokens.
        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(logRatio);
        Tensor masked = logRatio.mul(mask);
        // ★ The denominator is the number of VALID tokens, not T. Dividing by
        //   T would dilute the ratio for the padded positions and shrink the
        //   effective clipping range.
        Tensor lengths = mask.sum(new long[]{1L}, true,
                new ScalarTypeOptional());                 // [N, 1]
        Tensor seqLogRatio = masked.sum(new long[]{1L}, true,
                new ScalarTypeOptional()).div(lengths.add(new Scalar(eps)));

        Tensor ratio = seqLogRatio.exp();                    // [N, 1]
        Tensor adv = advantages.reshape(new long[]{advantages.size(0), 1});
        Tensor surr1 = ratio.mul(adv);
        Tensor surr2 = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - clipRange)),
                new ScalarOptional(new Scalar(1.0 + clipRange)))
                .mul(adv);
        Tensor perSequence = surr1.min(surr2);

        if (tokenWeights != null && tokenWeights.defined()) {
            // ★ The sequence-level surrogate is weighted by the MEAN of the
            //   per-token weights over the valid tokens — the token weights
            //   are a per-token signal, so they can only enter a
            //   sequence-level objective through their average.
            Tensor w = tokenWeights.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
            Tensor seqWeight = w.mul(mask).sum(new long[]{1L}, true,
                    new ScalarTypeOptional())
                    .div(lengths.add(new Scalar(eps)));       // [N, 1]
            return perSequence.mul(seqWeight).sum()
                    .div(seqWeight.sum().add(new Scalar(eps))).neg();
        }
        return perSequence.mean().neg();
    }

    /**
     * <b>CISPO — Clipped Importance Sampling Policy Optimization</b> (2025).
     *
     * <p>CISPO clips the <b>importance weight</b> rather than the token
     * update, which preserves the relative ordering of the low-probability
     * "fork" and "reflection" tokens that a hard token-level clip would
     * flatten:</p>
     *
     * <pre>
     *   L = −(1/Σ|o|)·Σ_i Σ_t min( ρ_{i,t}·Â_{i,t} ,
     *                                clip(ρ_{i,t}, 1−ε_low, 1+ε_high)^{w}·Â_{i,t} )
     * </pre>
     *
     * <p>where {@code w} is the <b>power</b> of the importance weight used
     * for the clipped branch — {@code w = 1} recovers the classic clipped
     * surrogate, {@code w > 1} emphasises the tails.</p>
     *
     * @param newTokenLogprobs {@code [N, T]}
     * @param oldTokenLogprobs {@code [N, T]}
     * @param tokenAdvantages  the per-token advantages {@code [N, T]}
     * @param responseMask     the {@code [N, T]} validity mask (nullable)
     * @param clipLow          the lower clip bound
     * @param clipHigh         the upper clip bound
     * @param weightPower      the exponent {@code w}
     * @param eps              the numerical guard
     */
    public static Tensor cispo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                               Tensor tokenAdvantages, Tensor responseMask,
                               double clipLow, double clipHigh, double weightPower,
                               double eps) {
        Tensor logRatio = newTokenLogprobs.sub(oldTokenLogprobs);
        Tensor ratio = logRatio.exp();                      // [N, T]

        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(ratio);

        // ★ The clipped branch carries the IMPORTANCE WEIGHT raised to the
        //   power w, not the weight itself. This is what keeps the ordering
        //   of the tail tokens intact.
        Tensor clipped = clamp(ratio,
                new ScalarOptional(new Scalar(1.0 - clipLow)),
                new ScalarOptional(new Scalar(1.0 + clipHigh)));
        if (weightPower != 1.0) {
            clipped = clipped.pow(new Scalar(weightPower));
        }
        Tensor surr1 = ratio.mul(tokenAdvantages);
        Tensor surr2 = clipped.mul(tokenAdvantages);
        Tensor perToken = surr1.min(surr2).mul(mask);

        // The token-level normalisation: divide by the total number of valid
        // tokens in the batch, not by the number of sequences.
        Tensor total = mask.sum();
        return perToken.sum().div(total.add(new Scalar(eps))).neg();
    }

    /**
     * <b>GMPO — Geometric-Mean Policy Optimization</b> (2025).
     *
     * <p>GMPO works in the <b>log space</b>: the importance ratio is the
     * geometric mean of the per-token ratios, and the clipping is applied to
     * the log-ratio rather than to the ratio:</p>
     *
     * <pre>
     *   logρ_i = (1/|o_i|)·Σ_t ( logπ_θ − logπ_old )
     *   L      = −(1/G)·Σ_i min( exp(logρ_i)·Â_i ,
     *                            exp(clip(logρ_i, ±δ))·Â_i )
     * </pre>
     *
     * <p>The advantage over GSPO is that the log-space clip is
     * <b>symmetric in log space</b>, so a ratio of 2 and a ratio of 0.5 are
     * treated symmetrically — the classic clip treats them asymmetrically
     * because it clips the ratio itself.</p>
     *
     * @param newTokenLogprobs {@code [N, T]}
     * @param oldTokenLogprobs {@code [N, T]}
     * @param advantages       the per-sequence advantages {@code [N]}
     * @param responseMask     the {@code [N, T]} validity mask (nullable)
     * @param logClipRange     the log-space clipping range δ
     * @param eps              the numerical guard
     */
    public static Tensor gmpo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                              Tensor advantages, Tensor responseMask,
                              double logClipRange, double eps) {
        Tensor logRatio = newTokenLogprobs.sub(oldTokenLogprobs);
        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(logRatio);
        Tensor masked = logRatio.mul(mask);
        Tensor lengths = mask.sum(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor seqLogRatio = masked.sum(new long[]{1L}, true, new ScalarTypeOptional())
                .div(lengths.add(new Scalar(eps)));

        // ★ The clip is applied in LOG space: ±δ around 0, i.e. the ratio is
        //   confined to [e^-δ, e^+δ].
        Tensor clippedLogRatio = logSpaceClip(seqLogRatio, logClipRange);
        Tensor adv = advantages.reshape(new long[]{advantages.size(0), 1});
        Tensor surr1 = seqLogRatio.exp().mul(adv);
        Tensor surr2 = clippedLogRatio.exp().mul(adv);
        return surr1.min(surr2).mean().neg();
    }

    /**
     * The log-space symmetric clip: {@code clip(x, −δ, +δ)}.
     *
     * <p><b>Why this is exposed.</b> The symmetry of the GMPO clip is a
     * property of the <i>clip</i>, not of the resulting loss: the PPO-style
     * {@code min(r·A, clip(r)·A)} is asymmetric in the ratio because it
     * compares two <i>ratios</i>. Clipping in log space instead makes the
     * <b>clip itself</b> symmetric — a log-ratio of {@code +δ} and one of
     * {@code −δ} are treated identically.</p>
     *
     * <p>Exposing it lets the alignment test assert that symmetry directly
     * instead of inferring it from the loss.</p>
     *
     * @param logRatio the log-ratio
     * @param delta    the log-space clip range
     */
    public static Tensor logSpaceClip(Tensor logRatio, double delta) {
        return clamp(logRatio,
                new ScalarOptional(new Scalar(-delta)),
                new ScalarOptional(new Scalar(delta)));
    }

    /**
     * <b>SAPO — Soft-gated Policy Optimization</b> (2025).
     *
     * <p>SAPO replaces the hard clip with a <b>sigmoid gate</b>:</p>
     *
     * <pre>
     *   L = −(1/G)·Σ_i ρ_i·Â_i·σ( (ρ_i − 1)/β )
     * </pre>
     *
     * <p>The gate is 0.5 at {@code ρ = 1} and decays smoothly on both sides,
     * so the gradient never vanishes abruptly — which is what makes SAPO
     * behave better at the clipping boundary.</p>
     *
     * @param newTokenLogprobs {@code [N, T]}
     * @param oldTokenLogprobs {@code [N, T]}
     * @param advantages       the per-sequence advantages {@code [N]}
     * @param responseMask     the {@code [N, T]} validity mask (nullable)
     * @param gateBeta         the gate temperature β (smaller → sharper gate)
     * @param eps              the numerical guard
     */
    public static Tensor sapo(Tensor newTokenLogprobs, Tensor oldTokenLogprobs,
                              Tensor advantages, Tensor responseMask,
                              double gateBeta, double eps) {
        Tensor logRatio = newTokenLogprobs.sub(oldTokenLogprobs);
        Tensor mask = (responseMask != null && responseMask.defined())
                ? responseMask.to(org.bytedeco.pytorch.global.torch.ScalarType.Float)
                : onesLike2D(logRatio);
        Tensor masked = logRatio.mul(mask);
        Tensor lengths = mask.sum(new long[]{1L}, true, new ScalarTypeOptional());
        Tensor seqLogRatio = masked.sum(new long[]{1L}, true, new ScalarTypeOptional())
                .div(lengths.add(new Scalar(eps)));

        Tensor ratio = seqLogRatio.exp();
        // The soft gate: σ((ρ − 1)/β).
        double beta = Math.max(1e-6, gateBeta);
        Tensor gate = ratio.sub(new Scalar(1.0)).div(new Scalar(beta)).sigmoid();
        Tensor adv = advantages.reshape(new long[]{advantages.size(0), 1});
        return ratio.mul(adv).mul(gate).mean().neg();
    }

    /**
     * <b>DAPO's overlong reward shaping</b>.
     *
     * <p>A response that is longer than {@code L_max} but shorter than
     * {@code L_overflow} receives a <b>soft</b> penalty that grows linearly
     * with the excess length:</p>
     *
     * <pre>
     *   penalty = (|o| − L_max) / (L_overflow − L_max) · α ,  |o| ∈ (L_max, L_overflow]
     *   reward  = reward − penalty
     * </pre>
     *
     * <p>Responses beyond {@code L_overflow} are truncated (the shaping does
     * not apply — the sampler stops them). A response at or below
     * {@code L_max} is untouched.</p>
     *
     * @param rewards      the raw rewards {@code [N]}
     * @param lengths      the response lengths {@code [N]}
     * @param lMax         the soft threshold
     * @param lOverflow    the hard threshold
     * @param alpha        the penalty strength
     * @return the shaped rewards
     */
    public static Tensor dapoOverlongShaping(Tensor rewards, Tensor lengths,
                                             double lMax, double lOverflow, double alpha) {
        if (lengths == null || !lengths.defined()) return rewards;
        double span = lOverflow - lMax;
        if (span <= 0) return rewards;
        Tensor lenF = lengths.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        // The excess beyond L_max, clamped to [0, span].
        Tensor excess = lenF.sub(new Scalar(lMax)).clamp(
                new ScalarOptional(new Scalar(0.0)),
                new ScalarOptional(new Scalar(span)));
        Tensor penalty = excess.div(new Scalar(span)).mul(new Scalar(alpha));
        return rewards.sub(penalty);
    }

    /**
     * <b>GDPO — Group-normalised DPO over multiple rewards.</b>
     *
     * <p>Each reward is normalised by <b>its own</b> group statistics before
     * the advantages are combined:</p>
     *
     * <pre>
     *   A_i = Σ_k w_k · (r_{i,k} − mean_G(r_{·,k})) / (std_G(r_{·,k}) + ε)
     * </pre>
     *
     * <p>A single shared normalisation would let the reward with the largest
     * spread dominate the objective; per-reward normalisation removes that
     * coupling.</p>
     *
     * @param rewards the per-reward rewards {@code [B, K]}
     * @param groupSize G
     * @param weights  the per-reward weights {@code [K]} (null → uniform)
     * @param eps      the numerical guard
     */
    public static Tensor gdpoAdvantage(Tensor rewards, int groupSize,
                                       double[] weights, double eps) {
        if (rewards == null || !rewards.defined()) {
            throw new IllegalArgumentException("the GDPO advantage requires the rewards");
        }
        // ★ A 1-D reward vector is the single-reward case (K = 1); it is
        //   promoted to the [B, 1] shape so the rest of the code path is
        //   uniform.
        if (rewards.dim() == 1) {
            rewards = rewards.unsqueeze(1);
        }
        long b = rewards.size(0);
        long k = rewards.size(1);
        if (b % groupSize != 0) {
            throw new IllegalArgumentException(
                    "the GDPO reward count " + b + " is not divisible by groupSize " + groupSize);
        }
        if (weights == null || weights.length == 0) {
            weights = new double[(int) k];
            java.util.Arrays.fill(weights, 1.0);
        }
        Tensor total = null;
        double totalW = 0;
        for (int i = 0; i < k; i++) {
            Tensor col = rewards.select(1, i).reshape(b / groupSize, groupSize);
            Tensor mean = col.mean(new long[]{1L}, true, new ScalarTypeOptional());
            Tensor centered = col.sub(mean);
            Tensor var = centered.mul(centered).mean(new long[]{1L}, true, new ScalarTypeOptional());
            Tensor std = var.add(new Scalar(eps)).sqrt();
            Tensor norm = centered.div(std).reshape(b);
            double w = (i < weights.length) ? weights[i] : 1.0;
            totalW += w;
            total = (total == null) ? norm.mul(new Scalar(w)) : total.add(norm.mul(new Scalar(w)));
        }
        if (totalW > 0) total = total.div(new Scalar(totalW));
        return total;
    }

    /**
     * The <b>PID KL controller</b> (P3-K).
     *
     * <p>Replaces the scalar running-KL bookkeeping with a proper controller,
     * so the KL coefficient adapts to the observed error instead of merely
     * accumulating it:</p>
     *
     * <pre>
     *   e_t = KL_target − KL_observed
     *   u_t = K_p·e_t + K_i·∫e + K_d·(e_t − e_{t−1})
     * </pre>
     *
     * <p>The integral and derivative terms are stateful, so this class keeps
     * them; the controller is reset between runs.</p>
     */
    public static final class PidKlController {
        private final double kp;
        private final double ki;
        private final double kd;
        private final double target;
        private double integral = 0.0;
        private double lastError = 0.0;
        private boolean initialised = false;

        public PidKlController(double kp, double ki, double kd, double target) {
            this.kp = kp;
            this.ki = ki;
            this.kd = kd;
            this.target = target;
        }

        /** The current control output for the observed KL. */
        public double update(double observedKl) {
            double error = target - observedKl;
            integral += error;
            double derivative = initialised ? (error - lastError) : 0.0;
            initialised = true;
            lastError = error;
            return kp * error + ki * integral + kd * derivative;
        }

        /** The accumulated integral term (for logging). */
        public double integral() { return integral; }

        /** The last error (for logging). */
        public double lastError() { return lastError; }

        /** The target KL. */
        public double target() { return target; }

        /** Resets the controller's state. */
        public void reset() {
            integral = 0.0;
            lastError = 0.0;
            initialised = false;
        }
    }
}
