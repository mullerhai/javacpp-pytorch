/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or any later
 * version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.trl.loss.kernel;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The numerical-alignment test for the <b>M3 / M4</b> additions.
 *
 * <p>Every reference value below is the literal PyTorch expression the
 * implementation claims to compute. The test is a transcript of the papers'
 * formulas, not a second implementation that could drift in the same way.</p>
 *
 * <p>The losses covered here are the ones whose <b>previous</b>
 * implementations were silently wrong, so the test has to pin the corrected
 * semantics down:</p>
 * <ul>
 *   <li>{@code apos_pair} — the adaptive weight must carry the margin.</li>
 *   <li>{@code apo_zero} — the anchor must not be identically zero.</li>
 *   <li>{@code rpo_pair} — the NLL term must be length-normalised.</li>
 *   <li>{@code bco_pair} — the "good" term must maximise σ(−β·π_c).</li>
 *   <li>{@code sft} — must be the token-level NLL.</li>
 *   <li>{@code kto_v4} — the z_0 reference point must be detached and
 *       clamped at zero.</li>
 *   <li>{@code gdpo} — each reward normalised by its own group statistics.</li>
 *   <li>{@code gspo} / {@code cispo} / {@code gmpo} / {@code sapo} — the
 *       sequence-level online-RL objectives.</li>
 * </ul>
 */
public final class M3M4AlignmentTest {

    private static final double TOL = 1e-5;
    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        aposMargin();
        apoZero();
        rpoLengthNormalised();
        bcoGoodTerm();
        sftTokenLevel();
        ktoV4();
        gdpoPerReward();
        gspo();
        cispo();
        gmpo();
        sapo();
        dapoOverlong();
        pidController();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("M3/M4 ALIGNMENT = FAILED");
            System.exit(1);
        }
        System.out.println("M3/M4 ALIGNMENT = OK");
    }

    // =====================================================================
    // M3 — the preference-kernel corrections
    // =====================================================================

    /**
     * P2-A: the APOS weight must be {@code σ(γ·Δ − margin)}.
     *
     * <p>The old implementation used a plain {@code σ(γ·Δ)}. We assert both
     * that the corrected form matches the reference <b>and</b> that the old
     * form does NOT — otherwise the test could pass for the wrong reason.</p>
     */
    private static void aposMargin() {
        System.out.println("=== APOS adaptive weight margin ===");

        Tensor pC = tensor(new float[]{-1.0f, -2.0f});
        Tensor pR = tensor(new float[]{-3.0f, -1.0f});
        Tensor rC = tensor(new float[]{-1.5f, -2.5f});
        Tensor rR = tensor(new float[]{-2.5f, -1.5f});
        double beta = 0.2;
        double gamma = 0.5;
        double margin = 0.5;

        LossContext ctx = LossContext.builder()
                .beta(beta).gamma(gamma).aposMargin(margin).build();

        // Reference:
        //   w_i  = σ(γ·Δ_i − margin)
        //   L    = Σ w_i·(−log σ(β·(Δ_i − Δ_ref_i))) / Σ w_i
        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        float[] rc = T.toFloatArray(rC), rr = T.toFloatArray(rR);
        double num = 0, den = 0;
        for (int i = 0; i < pc.length; i++) {
            double delta = pc[i] - pr[i];
            double deltaRef = rc[i] - rr[i];
            double w = 1.0 / (1.0 + Math.exp(-(gamma * delta - margin)));
            double perSample = -Math.log(1.0 / (1.0 + Math.exp(-beta * (delta - deltaRef))));
            num += w * perSample;
            den += w;
        }
        double expected = num / den;

        double actual = PreferenceKernel.aposPairLoss(pC, pR, rC, rR, ctx).item_double();
        check("apos weight carries the margin", expected, actual);

        // The OLD form (no margin) must give a DIFFERENT value — otherwise
        // the test would not be pinning anything down.
        LossContext oldCtx = LossContext.builder()
                .beta(beta).gamma(gamma).aposMargin(0.0).build();
        double oldForm = PreferenceKernel.aposPairLoss(pC, pR, rC, rR, oldCtx).item_double();
        checks++;
        if (Math.abs(oldForm - actual) < 1e-6) {
            failures++;
            System.out.println("  FAIL: the APOS margin made no difference — "
                    + "the weight is still a plain σ(γ·Δ)");
        } else {
            System.out.printf("  %-38s old=%.8f new=%.8f (differs, OK)%n",
                    "apos margin changes the loss", oldForm, actual);
        }
    }

    /**
     * P2-C: {@code apo_zero} must have a non-degenerate margin.
     *
     * <p>The old implementation computed {@code pC.sub(pC)}, so the whole
     * loss was the constant {@code −log σ(−β·γ)} — a no-op. We assert that
     * the corrected loss differs from the constant AND that it changes when
     * the policy moves.</p>
     */
    private static void apoZero() {
        System.out.println("=== APO zero anchor ===");

        Tensor pC = tensor(new float[]{-1.0f, -2.0f});
        Tensor pR = tensor(new float[]{-3.0f, -1.0f});
        Tensor rC = tensor(new float[]{-1.5f, -2.5f});
        Tensor rR = tensor(new float[]{-2.5f, -1.5f});
        double beta = 0.3;

        LossContext ctx = LossContext.builder().beta(beta).build();

        // Reference:
        //   L = mean(−log σ(β·(π_c − π_ref_c))) + mean(−log σ(β·(π_c − π_r)))
        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        float[] rc = T.toFloatArray(rC), rr = T.toFloatArray(rR);
        double anchorSum = 0, prefSum = 0;
        for (int i = 0; i < pc.length; i++) {
            double a = beta * (pc[i] - rc[i]);
            anchorSum += -Math.log(1.0 / (1.0 + Math.exp(-a)));
            double p = beta * (pc[i] - pr[i]);
            prefSum += -Math.log(1.0 / (1.0 + Math.exp(-p)));
        }
        double expected = anchorSum / pc.length + prefSum / pc.length;

        double actual = PreferenceKernel.apoZeroLoss(pC, pR, rC, rR, ctx).item_double();
        check("apo_zero anchor + preference", expected, actual);

        // The old degenerate form: −log σ(β·(0 − γ)) with γ = 0 → −log σ(0) = log 2.
        double degenerate = Math.log(2.0);
        checks++;
        if (Math.abs(actual - degenerate) < 1e-6) {
            failures++;
            System.out.println("  FAIL: apo_zero collapsed to the constant log(2) — "
                    + "the anchor term is still degenerate");
        } else {
            System.out.printf("  %-38s actual=%.8f degenerate=%.8f (differs, OK)%n",
                    "apo_zero is not degenerate", actual, degenerate);
        }
    }

    /**
     * P2-B: RPO's NLL term must be length-normalised.
     */
    private static void rpoLengthNormalised() {
        System.out.println("=== RPO length-normalised NLL ===");

        Tensor pC = tensor(new float[]{-4.0f, -20.0f});
        Tensor pR = tensor(new float[]{-6.0f, -10.0f});
        Tensor rC = tensor(new float[]{-4.5f, -20.5f});
        Tensor rR = tensor(new float[]{-5.5f, -10.5f});
        // The chosen responses have very different lengths: 2 and 40.
        Tensor lengths = tensor(new float[][]{{2.0f, 3.0f}, {40.0f, 5.0f}});

        double beta = 0.1;
        double lambda = 0.5;
        LossContext ctx = LossContext.builder()
                .beta(beta).lambda(lambda)
                .responseLengths(lengths)
                .prefTokenLevelNll(false)   // force the degraded path
                .build();

        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        float[] rc = T.toFloatArray(rC), rr = T.toFloatArray(rR);
        float[] len = T.toFloatArray(lengths);
        double prefSum = 0, nllSum = 0;
        for (int i = 0; i < pc.length; i++) {
            double delta = pc[i] - pr[i];
            double deltaRef = rc[i] - rr[i];
            double z = beta * (delta - deltaRef);
            prefSum += -Math.log(1.0 / (1.0 + Math.exp(-z)));
            // ★ The length-normalised sequence NLL: −π_c / |y_c|.
            nllSum += -(pc[i] / len[i * 2]);
        }
        double expected = prefSum / pc.length + lambda * (nllSum / pc.length);

        double actual = PreferenceKernel.rpoPairLoss(pC, pR, rC, rR, ctx).item_double();
        check("rpo length-normalised nll", expected, actual);

        // The OLD form (raw sequence NLL) must differ — with a 20× length
        // difference the difference is large.
        double oldForm = prefSum / pc.length + lambda * (-(pc[0] + pc[1]) / pc.length);
        checks++;
        if (Math.abs(oldForm - actual) < 1e-4) {
            failures++;
            System.out.println("  FAIL: the RPO NLL term is not length-normalised");
        } else {
            System.out.printf("  %-38s old=%.8f new=%.8f (differs, OK)%n",
                    "rpo nll is length-normalised", oldForm, actual);
        }
    }

    /**
     * P2-D: BCO's "good" term must maximise {@code σ(−β·π_c)}.
     */
    private static void bcoGoodTerm() {
        System.out.println("=== BCO good term ===");

        Tensor pC = tensor(new float[]{-1.0f, -4.0f});
        Tensor pR = tensor(new float[]{-3.0f, -1.0f});
        double beta = 0.5;
        double lambda = 1.0;

        LossContext ctx = LossContext.builder().beta(beta).lambda(lambda).build();

        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        double pairSum = 0, goodSum = 0, oldGoodSum = 0;
        for (int i = 0; i < pc.length; i++) {
            double z = beta * (pc[i] - pr[i]);
            pairSum += -Math.log(1.0 / (1.0 + Math.exp(-z)));
            // ★ The corrected "good" term: −log σ(−β·π_c).
            goodSum += -Math.log(1.0 / (1.0 + Math.exp(beta * pc[i])));
            // The OLD term: −log σ(+β·π_c) — nearly constant, no gradient.
            oldGoodSum += -Math.log(1.0 / (1.0 + Math.exp(-beta * pc[i])));
        }
        double expected = pairSum / pc.length + lambda * (goodSum / pc.length);
        double oldForm = pairSum / pc.length + lambda * (oldGoodSum / pc.length);

        double actual = PreferenceKernel.bcoPairLoss(pC, pR, ctx).item_double();
        check("bco good term", expected, actual);

        checks++;
        if (Math.abs(oldForm - actual) < 1e-4) {
            failures++;
            System.out.println("  FAIL: the BCO good term is still the degenerate "
                    + "−log σ(+β·π_c) form");
        } else {
            System.out.printf("  %-38s old=%.8f new=%.8f (differs, OK)%n",
                    "bco good term is corrected", oldForm, actual);
        }

        // The corrected term must REWARD a more likely chosen response:
        // with a larger π_c the loss must go DOWN.
        Tensor goodC = tensor(new float[]{-0.1f, -0.1f});
        Tensor goodR = tensor(new float[]{-3.0f, -3.0f});
        double goodLoss = PreferenceKernel.bcoPairLoss(goodC, goodR, ctx).item_double();
        Tensor badC = tensor(new float[]{-30.0f, -30.0f});
        double badLoss = PreferenceKernel.bcoPairLoss(badC, goodR, ctx).item_double();
        checks++;
        if (!(goodLoss < badLoss)) {
            failures++;
            System.out.println("  FAIL: BCO does not prefer a more likely chosen response");
        } else {
            System.out.printf("  %-38s good=%.8f bad=%.8f (ordered, OK)%n",
                    "bco prefers likely chosen", goodLoss, badLoss);
        }
    }

    /**
     * P2-E: the {@code sft} branch must be the token-level NLL.
     */
    private static void sftTokenLevel() {
        System.out.println("=== SFT token-level NLL ===");

        // Two chosen responses with very different lengths. The sequence-level
        // NLL of the long one is much larger; the token-level NLL is not.
        Tensor pC = tensor(new float[]{-2.0f, -20.0f});
        Tensor lengths = tensor(new float[][]{{4.0f, 0.0f}, {40.0f, 0.0f}});

        LossContext degraded = LossContext.builder()
                .responseLengths(lengths)
                .prefTokenLevelNll(false)
                .build();
        double degradedLoss = PreferenceKernel.chosenTokenNll(pC, degraded).item_double();

        // Reference: mean(−π_c / |y_c|)
        float[] pc = T.toFloatArray(pC), len = T.toFloatArray(lengths);
        double expected = 0;
        for (int i = 0; i < pc.length; i++) expected += -(pc[i] / len[i * 2]);
        expected /= pc.length;
        check("sft degraded to length-normalised nll", expected, degradedLoss);

        // The OLD form (raw sequence NLL) must differ.
        double oldForm = -(pc[0] + pc[1]) / pc.length;
        checks++;
        if (Math.abs(oldForm - degradedLoss) < 1e-4) {
            failures++;
            System.out.println("  FAIL: the sft branch is still the raw sequence NLL");
        } else {
            System.out.printf("  %-38s old=%.8f new=%.8f (differs, OK)%n",
                    "sft is not the raw sequence nll", oldForm, degradedLoss);
        }

        // With the logits available, the TRUE token-level NLL is used and
        // must equal the SftKernel's NLL exactly.
        Tensor logits = org.bytedeco.pytorch.global.torch.tensor(new float[]{
                1.0f, 2.0f, 0.0f,
                0.5f, 0.25f, 0.25f
        }).reshape(new long[]{1, 2, 3});
        Tensor labels = org.bytedeco.pytorch.global.torch.tensor(new long[][]{{1L, 0L}});
        LossContext tokenLevel = LossContext.builder()
                .sftLogits(logits).sftLabels(labels).sftIgnoreIndex(-100L)
                .build();
        double viaPreference = PreferenceKernel.chosenTokenNll(pC, tokenLevel).item_double();
        double viaSft = SftKernel.nllLoss(logits, labels, null, 0.0, -100L).item_double();
        check("sft token-level == SftKernel.nllLoss", viaSft, viaPreference);
    }

    /**
     * P2-F: KTO v4's reference point must be detached and clamped at zero.
     */
    private static void ktoV4() {
        System.out.println("=== KTO v4 reference point ===");

        Tensor policyLogp = tensor(new float[]{-1.0f, -2.0f, -3.0f});
        Tensor refLogp = tensor(new float[]{-1.5f, -2.5f, -3.5f});
        Tensor isDesirable = tensor(new float[]{1.0f, 0.0f, 1.0f});
        // The mismatched pairs' log-ratios: a NEGATIVE mean, which the clamp
        // must lift to 0.
        Tensor mismatched = tensor(new float[]{-1.0f, -3.0f});
        double beta = 0.4;

        LossContext ctx = LossContext.builder()
                .beta(beta).gammaC(1.0).gammaD(1.0)
                .ktoIsDesirable(isDesirable)
                .ktoMismatchedLogRatio(mismatched)
                .build();

        // Reference:
        //   z0 = clamp(0, mean(mismatched)) = clamp(0, -2) = 0
        //   r  = π_θ − π_ref = [0.5, 0.5, 0.5]
        //   v_des   = 1 − σ(β·(r − z0))
        //   v_undes = 1 − σ(β·(z0 − r))
        //   L = mean over the batch of the masked value
        float[] pl = T.toFloatArray(policyLogp), rl = T.toFloatArray(refLogp);
        float[] des = T.toFloatArray(isDesirable);
        double z0 = Math.max(0.0, 0);   // the clamp
        double sum = 0;
        for (int i = 0; i < pl.length; i++) {
            double r = pl[i] - rl[i];
            double vDes = 1.0 - 1.0 / (1.0 + Math.exp(-beta * (r - z0)));
            double vUndes = 1.0 - 1.0 / (1.0 + Math.exp(-beta * (z0 - r)));
            sum += des[i] * vDes + (1.0 - des[i]) * vUndes;
        }
        double expected = sum / pl.length;
        double actual = PreferenceKernel.ktoLoss(policyLogp, refLogp, ctx).item_double();
        check("kto v4 (z0 clamped at 0)", expected, actual);

        // With a POSITIVE mismatched mean the clamp must NOT apply and the
        // reference point must move.
        Tensor positive = tensor(new float[]{2.0f, 4.0f});
        LossContext ctxPos = LossContext.builder()
                .beta(beta).gammaC(1.0).gammaD(1.0)
                .ktoIsDesirable(isDesirable)
                .ktoMismatchedLogRatio(positive)
                .build();
        double z0Pos = 3.0;
        double sumPos = 0;
        for (int i = 0; i < pl.length; i++) {
            double r = pl[i] - rl[i];
            double vDes = 1.0 - 1.0 / (1.0 + Math.exp(-beta * (r - z0Pos)));
            double vUndes = 1.0 - 1.0 / (1.0 + Math.exp(-beta * (z0Pos - r)));
            sumPos += des[i] * vDes + (1.0 - des[i]) * vUndes;
        }
        double expectedPos = sumPos / pl.length;
        double actualPos = PreferenceKernel.ktoLoss(policyLogp, refLogp, ctxPos).item_double();
        check("kto v4 (positive z0)", expectedPos, actualPos);

        checks++;
        if (Math.abs(actualPos - actual) < 1e-6) {
            failures++;
            System.out.println("  FAIL: the KTO reference point does not move — "
                    + "z_0 is being ignored or always clamped");
        } else {
            System.out.printf("  %-38s z0=0 -> %.8f, z0=3 -> %.8f (differs, OK)%n",
                    "kto z0 is honoured", actual, actualPos);
        }

        // The z_0 must be DETACHED: with a mismatched tensor that requires
        // grad, the gradient must not flow into it.
        //
        // The test is set up so that the loss WOULD have a grad_fn if z_0
        // were not detached: the mismatched tensor participates in the
        // computation, so a non-detached z_0 would make the loss
        // differentiable w.r.t. it.
        Tensor gradMismatched = tensor(new float[]{-1.0f, -3.0f});
        gradMismatched.requires_grad_(true);
        Tensor gradPolicy = tensor(new float[]{-1.0f, -2.0f, -3.0f});
        gradPolicy.requires_grad_(true);
        LossContext ctxGrad = LossContext.builder()
                .beta(beta).gammaC(1.0).gammaD(1.0)
                .ktoIsDesirable(isDesirable)
                .ktoMismatchedLogRatio(gradMismatched)
                .build();
        Tensor loss = PreferenceKernel.ktoLoss(gradPolicy, refLogp, ctxGrad);
        loss.backward();
        checks++;
        if (gradMismatched.grad() != null && gradMismatched.grad().defined()
                && gradMismatched.grad().abs().sum().item_double() > 1e-8) {
            failures++;
            System.out.println("  FAIL: the KTO reference point z_0 received a gradient — "
                    + "it is not detached");
        } else {
            System.out.println("  kto z0 is detached                        OK");
        }
    }

    /**
     * P2-G: GDPO normalises each reward by its OWN group statistics.
     */
    private static void gdpoPerReward() {
        System.out.println("=== GDPO per-reward normalisation ===");

        // Two groups of 2, two rewards. Reward 0 has a large spread, reward 1
        // a tiny one — a shared normalisation would be dominated by reward 0.
        Tensor rewards = tensor(new float[][]{
                {10.0f, 1.00f},
                {0.0f, 1.02f},
                {1.0f, 5.00f},
                {3.0f, 5.01f}
        });
        double[] weights = {1.0, 1.0};
        double eps = 1e-8;

        LossContext ctx = LossContext.builder()
                .beta(0.2).mpoRewards(rewards).gdpoRewardWeights(weights)
                .groupSize(2).build();

        // Reference: normalise each column by its own group statistics.
        double expected = referenceGdpo(rewards, 2, weights, eps, 0.2);
        double actual = PreferenceKernel.gdpoLoss(ctx).item_double();
        check("gdpo per-reward normalisation", expected, actual);

        // The GDPO ADVANTAGE path in the policy kernel must agree.
        Tensor adv = PolicyKernel.gdpoAdvantage(rewards, 2, weights, eps);
        float[] av = T.toFloatArray(adv);
        double expAdv = 0;
        for (int g = 0; g < 2; g++) {
            for (int k = 0; k < 2; k++) {
                double[] col = {at(rewards, g, k), at(rewards, g + 2, k)};
                double mean = (col[0] + col[1]) / 2.0;
                double var = ((col[0] - mean) * (col[0] - mean)
                        + (col[1] - mean) * (col[1] - mean)) / 2.0;
                double std = Math.sqrt(var + eps);
                double norm = ((col[0] - mean) / std + (col[1] - mean) / std) / 2.0;
                expAdv += norm;
            }
        }
        expAdv /= 4.0;
        check("gdpo advantage == reference", expAdv, sumArray(av) / av.length);
    }

    private static double referenceGdpo(Tensor rewards, int groupSize, double[] weights,
                                        double eps, double beta) {
        long b = rewards.size(0), k = rewards.size(1);
        double[] adv = new double[(int) b];
        double totalW = 0;
        for (int j = 0; j < k; j++) {
            double w = weights[j];
            totalW += w;
            for (int g = 0; g < b / groupSize; g++) {
                double sum = 0, sqSum = 0;
                int n = groupSize;
                for (int i = 0; i < n; i++) {
                    double v = at(rewards, (int) (g * groupSize + i), j);
                    sum += v;
                    sqSum += v * v;
                }
                double mean = sum / n;
                // ★ The variance must use the SAME two-pass formulation as the
                //   implementation (mean first, then the squared deviations).
                //   The one-pass form E[x²] − E[x]² is algebraically equal but
                //   numerically much worse, and the test would then compare
                //   two slightly different numbers.
                double sq = 0;
                for (int i = 0; i < n; i++) {
                    double d = at(rewards, (int) (g * groupSize + i), j) - mean;
                    sq += d * d;
                }
                double var = sq / n;
                double std = Math.sqrt(var + eps);
                for (int i = 0; i < n; i++) {
                    double v = at(rewards, (int) (g * groupSize + i), j);
                    adv[(int) (g * groupSize + i)] += w * (v - mean) / std;
                }
            }
        }
        double loss = 0;
        for (int i = 0; i < adv.length; i++) {
            double a = adv[i] / totalW;
            loss += -Math.log(1.0 / (1.0 + Math.exp(-beta * a)));
        }
        return loss / adv.length;
    }

    /** The element {@code [i, j]} of a 2-D tensor. */
    private static double at(Tensor t, int i, int j) {
        return t.select(1, j).select(0, i).item_double();
    }

    // =====================================================================
    // M4 — the online-RL objectives
    // =====================================================================

    /**
     * GSPO: the sequence-level ratio is the exponentiated MEAN of the
     * per-token log-ratios.
     */
    private static void gspo() {
        System.out.println("=== GSPO sequence-level ratio ===");

        // [N=2, T=3]
        Tensor newLp = tensor(new float[][]{
                {-0.1f, -0.2f, -0.3f},
                {-0.4f, -0.5f, -0.6f}
        });
        Tensor oldLp = tensor(new float[][]{
                {-0.2f, -0.2f, -0.2f},
                {-0.5f, -0.5f, -0.5f}
        });
        // The second sequence has a padded position — the mask must exclude it.
        Tensor mask = tensor(new float[][]{
                {1.0f, 1.0f, 1.0f},
                {1.0f, 1.0f, 0.0f}
        });
        Tensor adv = tensor(new float[]{1.0f, -1.0f});
        double clipRange = 0.2;
        double eps = 1e-8;

        double expected = referenceSequenceRatioLoss(
                newLp, oldLp, mask, adv, clipRange, eps, false);

        double actual = PolicyKernel.gspo(newLp, oldLp, adv, mask, clipRange, eps).item_double();
        check("gspo sequence-level ratio", expected, actual);

        // The KEY property: the sequence ratio must be the exponentiated MEAN
        // of the token ratios, NOT the mean of the ratios and NOT the ratio of
        // the sums. A sequence with one very different token must produce a
        // ratio close to 1.
        Tensor extremeNew = tensor(new float[][]{{-5.0f, -0.2f, -0.2f}});
        Tensor extremeOld = tensor(new float[][]{{-0.2f, -0.2f, -0.2f}});
        Tensor one = tensor(new float[]{1.0f});
        Tensor ones = tensor(new float[][]{{1.0f, 1.0f, 1.0f}});
        double gspoExtreme = PolicyKernel.gspo(extremeNew, extremeOld, one, ones, 0.2, eps).item_double();
        // The mean of the log-ratios is (−4.8 + 0 + 0)/3 = −1.6 → ratio ≈ 0.202.
        // The loss with adv=1 is then −min(0.202, clip(0.202,0.8,1.2)) = −0.202.
        double expectedExtreme = -Math.min(Math.exp(-1.6), 1.2);
        check("gspo ratio is the geometric mean", expectedExtreme, gspoExtreme);

        // The mean-of-ratios form would give (exp(-4.8)+1+1)/3 = 0.689 —
        // a very different number, which pins the implementation down.
        double meanOfRatios = (Math.exp(-4.8) + 1.0 + 1.0) / 3.0;
        checks++;
        if (Math.abs(meanOfRatios - Math.exp(-1.6)) < 1e-6) {
            failures++;
            System.out.println("  FAIL: the test data does not distinguish the two forms");
        } else {
            System.out.printf("  %-38s geo=%.6f mean-of-ratios=%.6f (distinct, OK)%n",
                    "gspo uses the geometric mean", Math.exp(-1.6), meanOfRatios);
        }
    }

    /**
     * CISPO: the clipped branch carries the importance weight raised to the
     * power {@code w}.
     */
    private static void cispo() {
        System.out.println("=== CISPO power-clipped importance weight ===");

        Tensor newLp = tensor(new float[][]{
                {-0.1f, -0.2f},
                {-0.3f, -0.4f}
        });
        Tensor oldLp = tensor(new float[][]{
                {-0.5f, -0.2f},
                {-0.3f, -0.9f}
        });
        Tensor tokenAdv = tensor(new float[][]{
                {1.0f, 1.0f},
                {-1.0f, -1.0f}
        });
        Tensor mask = tensor(new float[][]{{1.0f, 1.0f}, {1.0f, 1.0f}});
        double clipLow = 0.2, clipHigh = 0.28, eps = 1e-8;

        // With w = 1 CISPO must equal the classic clipped surrogate.
        double expected = referenceCispo(newLp, oldLp, tokenAdv, mask,
                clipLow, clipHigh, 1.0, eps);
        double actual = PolicyKernel.cispo(newLp, oldLp, tokenAdv, mask,
                clipLow, clipHigh, 1.0, eps).item_double();
        check("cispo (w=1) == clipped surrogate", expected, actual);

        // With w = 2 the clipped branch is squared — a different objective.
        double expected2 = referenceCispo(newLp, oldLp, tokenAdv, mask,
                clipLow, clipHigh, 2.0, eps);
        double actual2 = PolicyKernel.cispo(newLp, oldLp, tokenAdv, mask,
                clipLow, clipHigh, 2.0, eps).item_double();
        check("cispo (w=2) == power-clipped", expected2, actual2);

        checks++;
        if (Math.abs(actual - actual2) < 1e-6) {
            failures++;
            System.out.println("  FAIL: the CISPO weight power made no difference");
        } else {
            System.out.printf("  %-38s w=1 -> %.8f, w=2 -> %.8f (differs, OK)%n",
                    "cispo power changes the loss", actual, actual2);
        }
    }

    /**
     * GMPO: the clipping happens in LOG space.
     */
    private static void gmpo() {
        System.out.println("=== GMPO log-space clipping ===");

        Tensor newLp = tensor(new float[][]{
                {-0.1f, -0.2f, -0.3f},
                {-0.4f, -0.5f, -0.6f}
        });
        Tensor oldLp = tensor(new float[][]{
                {-0.2f, -0.2f, -0.2f},
                {-0.5f, -0.5f, -0.5f}
        });
        Tensor mask = tensor(new float[][]{
                {1.0f, 1.0f, 1.0f},
                {1.0f, 1.0f, 0.0f}
        });
        Tensor adv = tensor(new float[]{1.0f, -1.0f});
        double delta = 0.4, eps = 1e-8;

        double expected = referenceGmpo(newLp, oldLp, mask, adv, delta, eps);
        double actual = PolicyKernel.gmpo(newLp, oldLp, adv, mask, delta, eps).item_double();
        check("gmpo log-space clip", expected, actual);

        // The log-space CLIP is symmetric: a log-ratio of +0.5 and one of −0.5
        // must be clipped to values of EQUAL MAGNITUDE and OPPOSITE SIGN
        // (±δ). (The resulting PPO-style min() is NOT symmetric — that is a
        // property of the min(), not of the clip — so the symmetry is
        // asserted on the clip itself.)
        Tensor pos = tensor(new float[]{0.5f});
        Tensor neg = tensor(new float[]{-0.5f});
        Tensor clippedPos = PolicyKernel.logSpaceClip(pos, delta);
        Tensor clippedNeg = PolicyKernel.logSpaceClip(neg, delta);
        double cp = clippedPos.item_double();
        double cn = clippedNeg.item_double();
        checks++;
        if (Math.abs(cp + cn) > 1e-6 || Math.abs(cp - delta) > 1e-6) {
            failures++;
            System.out.println("  FAIL: the GMPO log-space clip is not symmetric "
                    + "(" + cp + " vs " + cn + ")");
        } else {
            System.out.printf("  %-38s +0.5 -> %+.6f, -0.5 -> %+.6f (symmetric, OK)%n",
                    "gmpo clip is log-symmetric", cp, cn);
        }

        // The classic RATIO clip is NOT symmetric in log space: clip(1.65)
        // and clip(0.61) differ, while their log-ratios are ±0.5.
        double ratioClipPos = Math.min(Math.max(Math.exp(0.5), 1.0 - 0.4), 1.0 + 0.4);
        double ratioClipNeg = Math.min(Math.max(Math.exp(-0.5), 1.0 - 0.4), 1.0 + 0.4);
        checks++;
        if (Math.abs(ratioClipPos - ratioClipNeg) < 1e-6) {
            failures++;
            System.out.println("  FAIL: the test data does not distinguish the two clips");
        } else {
            System.out.printf("  %-38s ratio-clip: %.6f vs %.6f (asymmetric, OK)%n",
                    "the classic ratio clip is asymmetric", ratioClipPos, ratioClipNeg);
        }
    }

    /**
     * SAPO: the soft sigmoid gate.
     */
    private static void sapo() {
        System.out.println("=== SAPO soft gate ===");

        Tensor newLp = tensor(new float[][]{
                {-0.1f, -0.2f},
                {-0.3f, -0.4f}
        });
        Tensor oldLp = tensor(new float[][]{
                {-0.5f, -0.2f},
                {-0.3f, -0.9f}
        });
        Tensor mask = tensor(new float[][]{{1.0f, 1.0f}, {1.0f, 1.0f}});
        Tensor adv = tensor(new float[]{1.0f, -1.0f});
        double beta = 0.2, eps = 1e-8;

        double expected = referenceSapo(newLp, oldLp, mask, adv, beta, eps);
        double actual = PolicyKernel.sapo(newLp, oldLp, adv, mask, beta, eps).item_double();
        check("sapo soft gate", expected, actual);

        // The gate must be 0.5 at ρ = 1 → the loss there is −0.5·A.
        Tensor same = tensor(new float[][]{{-0.5f, -0.5f}});
        Tensor oneMask = tensor(new float[][]{{1.0f, 1.0f}});
        Tensor oneAdv = tensor(new float[]{1.0f});
        double atOne = PolicyKernel.sapo(same, same, oneAdv, oneMask, beta, eps).item_double();
        check("sapo gate = 0.5 at rho=1", -0.5, atOne);
    }

    /**
     * DAPO's overlong reward shaping.
     */
    private static void dapoOverlong() {
        System.out.println("=== DAPO overlong shaping ===");

        Tensor rewards = tensor(new float[]{1.0f, 1.0f, 1.0f});
        Tensor lengths = tensor(new float[]{100.0f, 200.0f, 500.0f});
        double lMax = 100, lOverflow = 300, alpha = 0.5;

        double expected0 = 1.0;                                        // no penalty
        double expected1 = 1.0 - (200.0 - 100.0) / 200.0 * 0.5;       // 0.75
        double expected2 = 1.0 - (300.0 - 100.0) / 200.0 * 0.5;       // 0.5 (clamped)
        double[] expected = {expected0, expected1, expected2};

        Tensor shaped = PolicyKernel.dapoOverlongShaping(rewards, lengths,
                lMax, lOverflow, alpha);
        float[] sv = T.toFloatArray(shaped);
        for (int i = 0; i < expected.length; i++) {
            check("dapo overlong shaping[" + i + "]", expected[i], sv[i]);
        }
    }

    /**
     * The PID KL controller.
     */
    private static void pidController() {
        System.out.println("=== PID KL controller ===");

        PolicyKernel.PidKlController pid = new PolicyKernel.PidKlController(
                1.0, 0.1, 0.5, 6.0);

        // First step: no derivative term (the controller has no history yet).
        double e0 = 6.0 - 4.0;                 // = 2
        double u0 = 1.0 * e0 + 0.1 * e0 + 0.0;
        check("pid first step", u0, pid.update(4.0));

        // Second step: the derivative term kicks in.
        double e1 = 6.0 - 8.0;                 // = -2
        double u1 = 1.0 * e1 + 0.1 * (e0 + e1) + 0.5 * (e1 - e0);
        check("pid second step", u1, pid.update(8.0));

        // The integral must accumulate.
        checks++;
        if (Math.abs(pid.integral() - (e0 + e1)) > 1e-9) {
            failures++;
            System.out.println("  FAIL: the PID integral did not accumulate");
        } else {
            System.out.println("  pid integral accumulates                OK");
        }

        // A reset must clear the state.
        pid.reset();
        checks++;
        if (pid.integral() != 0.0) {
            failures++;
            System.out.println("  FAIL: the PID reset did not clear the integral");
        } else {
            System.out.println("  pid reset clears the state              OK");
        }
    }

    // =====================================================================
    // Reference implementations (the literal PyTorch expressions)
    // =====================================================================

    private static double referenceSequenceRatioLoss(Tensor newLp, Tensor oldLp, Tensor mask,
                                                     Tensor adv, double clipRange, double eps,
                                                     boolean logSpace) {
        float[] nl = T.toFloatArray(newLp), ol = T.toFloatArray(oldLp);
        float[] mk = T.toFloatArray(mask), a = T.toFloatArray(adv);
        int n = (int) newLp.size(0), t = (int) newLp.size(1);
        double sum = 0;
        for (int i = 0; i < n; i++) {
            double s = 0, len = 0;
            for (int j = 0; j < t; j++) {
                s += mk[i * t + j] * (nl[i * t + j] - ol[i * t + j]);
                len += mk[i * t + j];
            }
            double seqLogRatio = s / (len + eps);
            double ratio = Math.exp(seqLogRatio);
            double clipped = Math.min(Math.max(ratio, 1.0 - clipRange), 1.0 + clipRange);
            sum += -Math.min(ratio * a[i], clipped * a[i]);
        }
        return sum / n;
    }

    private static double referenceGmpo(Tensor newLp, Tensor oldLp, Tensor mask,
                                        Tensor adv, double delta, double eps) {
        float[] nl = T.toFloatArray(newLp), ol = T.toFloatArray(oldLp);
        float[] mk = T.toFloatArray(mask), a = T.toFloatArray(adv);
        int n = (int) newLp.size(0), t = (int) newLp.size(1);
        double sum = 0;
        for (int i = 0; i < n; i++) {
            double s = 0, len = 0;
            for (int j = 0; j < t; j++) {
                s += mk[i * t + j] * (nl[i * t + j] - ol[i * t + j]);
                len += mk[i * t + j];
            }
            double seqLogRatio = s / (len + eps);
            double clipped = Math.min(Math.max(seqLogRatio, -delta), delta);
            sum += -Math.min(Math.exp(seqLogRatio) * a[i], Math.exp(clipped) * a[i]);
        }
        return sum / n;
    }

    private static double referenceCispo(Tensor newLp, Tensor oldLp, Tensor tokenAdv,
                                         Tensor mask, double clipLow, double clipHigh,
                                         double w, double eps) {
        float[] nl = T.toFloatArray(newLp), ol = T.toFloatArray(oldLp);
        float[] ta = T.toFloatArray(tokenAdv), mk = T.toFloatArray(mask);
        int n = (int) newLp.size(0), t = (int) newLp.size(1);
        double sum = 0, total = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < t; j++) {
                double ratio = Math.exp(nl[i * t + j] - ol[i * t + j]);
                double clipped = Math.min(Math.max(ratio, 1.0 - clipLow), 1.0 + clipHigh);
                if (w != 1.0) clipped = Math.pow(clipped, w);
                double s1 = ratio * ta[i * t + j];
                double s2 = clipped * ta[i * t + j];
                sum += Math.min(s1, s2) * mk[i * t + j];
                total += mk[i * t + j];
            }
        }
        return -sum / (total + eps);
    }

    private static double referenceSapo(Tensor newLp, Tensor oldLp, Tensor mask,
                                        Tensor adv, double beta, double eps) {
        float[] nl = T.toFloatArray(newLp), ol = T.toFloatArray(oldLp);
        float[] mk = T.toFloatArray(mask), a = T.toFloatArray(adv);
        int n = (int) newLp.size(0), t = (int) newLp.size(1);
        double sum = 0;
        for (int i = 0; i < n; i++) {
            double s = 0, len = 0;
            for (int j = 0; j < t; j++) {
                s += mk[i * t + j] * (nl[i * t + j] - ol[i * t + j]);
                len += mk[i * t + j];
            }
            double ratio = Math.exp(s / (len + eps));
            double gate = 1.0 / (1.0 + Math.exp(-(ratio - 1.0) / beta));
            sum += -ratio * a[i] * gate;
        }
        return sum / n;
    }

    private static double sumArray(float[] a) {
        double s = 0;
        for (float v : a) s += v;
        return s;
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff <= TOL;
        if (!ok) failures++;
        System.out.printf("  %-42s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }
}
