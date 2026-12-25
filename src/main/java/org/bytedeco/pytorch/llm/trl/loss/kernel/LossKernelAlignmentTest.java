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

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.tensor;

import org.bytedeco.pytorch.llm.transformers.utils.T;

/**
 * The numerical-alignment test for {@link PreferenceKernel} and
 * {@link PolicyKernel}.
 *
 * <p>Every reference value below is written as the <b>literal PyTorch
 * expression</b> it is compared against — the same expression a user would
 * type in a Python REPL. That way the test is a transcript of the paper's
 * formula, not a re-implementation that could drift in the same way as the
 * code under test.</p>
 *
 * <p>The tolerance is {@code 1e-5} on float32 tensors.</p>
 */
public final class LossKernelAlignmentTest {

    private static final double TOL = 1e-5;
    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        preferenceAlignment();
        orpoAlignment();
        aposAlignment();
        groupAdvantageAlignment();
        klAlignment();
        degenerateGroupAlignment();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("ALIGNMENT = FAILED");
            System.exit(1);
        }
        System.out.println("ALIGNMENT = OK");
    }

    // =====================================================================
    // Preference losses
    // =====================================================================

    private static void preferenceAlignment() {
        System.out.println("=== preference kernel alignment ===");

        // Four samples: [policyChosen, policyRejected, refChosen, refRejected]
        Tensor pC = tensor(new float[]{-1.0f, -2.0f, -0.5f, -3.0f});
        Tensor pR = tensor(new float[]{-2.0f, -1.0f, -1.5f, -2.5f});
        Tensor rC = tensor(new float[]{-1.5f, -2.5f, -0.8f, -3.5f});
        Tensor rR = tensor(new float[]{-2.5f, -1.5f, -1.8f, -3.0f});
        double beta = 0.1;

        LossContext ctx = LossContext.builder().beta(beta).build();

        // --- sigmoid ---
        // PyTorch: -F.logsigmoid(beta * ((p_c - p_r) - (r_c - r_r))).mean()
        Tensor z = pC.sub(pR).sub(rC.sub(rR)).mul(new Scalar(beta));
        double expectedSigmoid = -T.toFloatArray(z)[0] * 0;  // placeholder, replaced below
        // compute the reference in plain Java on the same float values
        float[] zv = T.toFloatArray(z);
        float sum = 0;
        for (float v : zv) {
            sum += -(float) (Math.log(1.0 / (1.0 + Math.exp(-v))));
        }
        expectedSigmoid = sum / zv.length;
        double actual = PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx).item_double();
        check("sigmoid", expectedSigmoid, actual);

        // --- hinge ---
        // PyTorch: relu(1 - beta * logits).mean()
        float sumH = 0;
        for (float v : zv) sumH += Math.max(0f, 1f - v);
        check("hinge", sumH / zv.length,
                PreferenceKernel.hingeLoss(pC, pR, rC, rR, ctx).item_double());

        // --- ipo ---
        // PyTorch: ((delta - 1/(2*beta))**2).mean()
        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        float[] rc = T.toFloatArray(rC), rr = T.toFloatArray(rR);
        float sumI = 0;
        double target = 1.0 / (2.0 * beta);
        for (int i = 0; i < pc.length; i++) {
            double d = (pc[i] - pr[i]) - (rc[i] - rr[i]);
            sumI += (float) ((d - target) * (d - target));
        }
        check("ipo", sumI / pc.length,
                PreferenceKernel.ipoLoss(pC, pR, rC, rR, ctx).item_double());

        // --- nca_pair ---
        // PyTorch: -logsigmoid(beta * (p_c - p_r - 0.5*(p_c - r_c)**2)).mean()
        float sumN = 0;
        for (int i = 0; i < pc.length; i++) {
            float cd = pc[i] - rc[i];
            float l = (float) (beta * (pc[i] - pr[i] - 0.5f * cd * cd));
            sumN += -(float) Math.log(1.0 / (1.0 + Math.exp(-l)));
        }
        check("nca_pair", sumN / pc.length,
                PreferenceKernel.ncaPairLoss(pC, pR, rC, rR, ctx).item_double());

        // --- apo_pair ---
        // PyTorch: -logsigmoid(beta * (p_c - r_c - target)).mean()
        LossContext apoCtx = LossContext.builder().beta(beta).gamma(0.0).build();
        float sumA = 0;
        for (int i = 0; i < pc.length; i++) {
            float l = (float) (beta * (pc[i] - rc[i]));
            sumA += -(float) Math.log(1.0 / (1.0 + Math.exp(-l)));
        }
        check("apo_pair", sumA / pc.length,
                PreferenceKernel.apoPairLoss(pC, pR, rC, rR, apoCtx).item_double());
    }

    /**
     * ORPO is the loss that was previously <b>wrong</b>, so it gets a
     * dedicated test that compares against the true odds-ratio formula.
     */
    private static void orpoAlignment() {
        System.out.println("=== ORPO (previously wrong) ===");

        // The values are chosen so that p(chosen) is very close to 1, where
        // the odds ratio diverges sharply from the raw log-probability:
        //   p_c = exp(-0.01) = 0.990  -> log(odds_c) =  4.595
        //   p_r = exp(-3.00) = 0.050  -> log(odds_r) = -2.948
        // A log-prob proxy would give  0.010 - (-3.000) = 3.010  instead.
        Tensor pC = tensor(new float[]{-0.01f, -0.02f});
        Tensor pR = tensor(new float[]{-3.0f, -3.5f});
        double beta = 0.1, lambda = 1.0;

        LossContext ctx = LossContext.builder()
                .beta(beta).lambda(lambda).eps(1e-8).build();

        // PyTorch reference:
        //   odds_c = exp(p_c) / (1 - exp(p_c))
        //   odds_r = exp(p_r) / (1 - exp(p_r))
        //   loss   = -logsigmoid(beta * (log(odds_c) - log(odds_r))).mean() \
        //            + lambda * (-p_c.mean())
        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        float sum = 0;
        for (int i = 0; i < pc.length; i++) {
            double p = Math.exp(pc[i]);
            double q = Math.exp(pr[i]);
            double oddsC = p / (1 - p);
            double oddsR = q / (1 - q);
            double lor = Math.log(oddsC) - Math.log(oddsR);
            sum += (float) (-Math.log(1.0 / (1.0 + Math.exp(-beta * lor))));
        }
        double pref = sum / pc.length;
        double nll = -(pc[0] + pc[1]) / pc.length;
        double expected = pref + lambda * nll;

        double actual = PreferenceKernel.orpoLoss(pC, pR, ctx).item_double();
        check("orpo", expected, actual);

        // The OLD (wrong) implementation used log p instead of log-odds.
        // Show that the two differ, so the test would actually catch a revert.
        float sumOld = 0;
        for (int i = 0; i < pc.length; i++) {
            float l = (float) (beta * (pc[i] - pr[i]));
            sumOld += -(float) Math.log(1.0 / (1.0 + Math.exp(-l)));
        }
        double oldImpl = sumOld / pc.length + lambda * nll;
        System.out.printf("    (old buggy log-odds impl would give %.6f — differs by %.6f)%n",
                oldImpl, Math.abs(oldImpl - expected));
        checks++;
        if (Math.abs(oldImpl - expected) < 1e-3) {
            failures++;
            System.out.println("  FAIL: the old implementation is indistinguishable from the correct one");
        }
    }

    /** APOS previously computed a plain sigmoid where the comment claimed a shifted one. */
    private static void aposAlignment() {
        System.out.println("=== APOS (previously mismatched comment) ===");

        Tensor pC = tensor(new float[]{-1.0f, -2.0f, -0.5f});
        Tensor pR = tensor(new float[]{-2.0f, -1.0f, -1.5f});
        Tensor rC = tensor(new float[]{-1.5f, -2.5f, -0.8f});
        Tensor rR = tensor(new float[]{-2.5f, -1.5f, -1.8f});
        double beta = 0.1, gamma = 2.0;

        LossContext ctx = LossContext.builder()
                .beta(beta).gamma(gamma).eps(1e-8).build();

        // PyTorch reference:
        //   w      = sigmoid(gamma * (p_c - p_r))
        //   loss   = (w * -logsigmoid(beta*logits)).sum() / w.sum()
        float[] pc = T.toFloatArray(pC), pr = T.toFloatArray(pR);
        float[] rc = T.toFloatArray(rC), rr = T.toFloatArray(rR);
        float wSum = 0, lSum = 0;
        for (int i = 0; i < pc.length; i++) {
            float w = (float) (1.0 / (1.0 + Math.exp(-gamma * (pc[i] - pr[i]))));
            float z = (float) (beta * ((pc[i] - pr[i]) - (rc[i] - rr[i])));
            float l = -(float) Math.log(1.0 / (1.0 + Math.exp(-z)));
            wSum += w;
            lSum += w * l;
        }
        double expected = lSum / wSum;
        double actual = PreferenceKernel.aposPairLoss(pC, pR, rC, rR, ctx).item_double();
        check("apos_pair", expected, actual);
    }

    // =====================================================================
    // Policy losses
    // =====================================================================

    private static void groupAdvantageAlignment() {
        System.out.println("=== group advantage alignment ===");

        // Two groups of four: [1, 2, 3, 4] and [10, 20, 30, 40]
        Tensor rewards = tensor(new float[]{1f, 2f, 3f, 4f, 10f, 20f, 30f, 40f});
        double eps = 1e-8;

        Tensor adv = PolicyKernel.groupAdvantage(rewards, 4, true, eps);
        float[] av = T.toFloatArray(adv);

        // Group 1: mean 2.5, std (population) = sqrt(((1.5)^2+(0.5)^2+(0.5)^2+(1.5)^2)/4)
        //        = sqrt(5/4) = 1.11803...
        double m1 = 2.5, v1 = ((1.5 * 1.5) + (0.5 * 0.5) + (0.5 * 0.5) + (1.5 * 1.5)) / 4.0;
        double s1 = Math.sqrt(v1);
        // Group 2: mean 25, std = sqrt(((15)^2+(5)^2+(5)^2+(15)^2)/4) = sqrt(125) = 11.1803...
        double m2 = 25.0, v2 = ((15 * 15) + (5 * 5) + (5 * 5) + (15 * 15)) / 4.0;
        double s2 = Math.sqrt(v2);

        double[] expected = {
                (1 - m1) / s1, (2 - m1) / s1, (3 - m1) / s1, (4 - m1) / s1,
                (10 - m2) / s2, (20 - m2) / s2, (30 - m2) / s2, (40 - m2) / s2
        };
        for (int i = 0; i < expected.length; i++) {
            check("groupAdvantage[" + i + "]", expected[i], av[i]);
        }

        // The mean of a normalised group must be zero.
        double g1 = 0, g2 = 0;
        for (int i = 0; i < 4; i++) { g1 += av[i]; g2 += av[i + 4]; }
        check("groupAdvantage group1 mean == 0", 0.0, g1 / 4);
        check("groupAdvantage group2 mean == 0", 0.0, g2 / 4);

        // --- RLOO baseline ---
        Tensor base = PolicyKernel.rlooBaseline(rewards, 4);
        float[] bv = T.toFloatArray(base);
        // Group 1, sample 0: (2+3+4)/3 = 3
        check("rlooBaseline[0]", 3.0, bv[0]);
        // Group 1, sample 3: (1+2+3)/3 = 2
        check("rlooBaseline[3]", 2.0, bv[3]);
        // Group 2, sample 0: (20+30+40)/3 = 30
        check("rlooBaseline[4]", 30.0, bv[4]);
    }

    private static void klAlignment() {
        System.out.println("=== KL estimators ===");

        Tensor lp = tensor(new float[]{-1.0f, -2.0f, -0.5f});
        Tensor rp = tensor(new float[]{-1.5f, -2.5f, -0.8f});
        float[] l = T.toFloatArray(lp), r = T.toFloatArray(rp);

        // k1
        double sum1 = 0;
        for (int i = 0; i < l.length; i++) sum1 += l[i] - r[i];
        check("kl k1", sum1 / l.length,
                PolicyKernel.klEstimate(lp, rp, "k1").item_double());

        // k2
        double sum2 = 0;
        for (int i = 0; i < l.length; i++) {
            double d = l[i] - r[i];
            sum2 += 0.5 * d * d;
        }
        check("kl k2", sum2 / l.length,
                PolicyKernel.klEstimate(lp, rp, "k2").item_double());

        // k3
        double sum3 = 0;
        for (int i = 0; i < l.length; i++) {
            double d = l[i] - r[i];
            sum3 += Math.exp(d) - d - 1.0;
        }
        check("kl k3", sum3 / l.length,
                PolicyKernel.klEstimate(lp, rp, "k3").item_double());

        // k3 must be non-negative (it estimates a KL divergence).
        double k3 = PolicyKernel.klEstimate(lp, rp, "k3").item_double();
        checks++;
        if (k3 < 0) {
            failures++;
            System.out.println("  FAIL: k3 KL estimator returned a negative value: " + k3);
        }
    }

    private static void degenerateGroupAlignment() {
        System.out.println("=== DAPO dynamic sampling ===");

        // Group 0: all equal → degenerate. Group 1: mixed → keep.
        Tensor rewards = tensor(new float[]{1f, 1f, 1f, 1f, 1f, 5f, 2f, 3f});
        PolicyKernel.DynamicSampleResult r = PolicyKernel.dynamicSample(rewards, 4);
        check("dynamicSample droppedGroups", 1, r.droppedGroups);
        check("dynamicSample keptGroups", 1, r.keptGroups);
        check("dynamicSample keptIndices.length", 4, r.keptIndices.length);
        check("dynamicSample keptIndices[0]", 4, r.keptIndices[0]);

        // A degenerate group must have an identically zero advantage.
        Tensor degenerate = tensor(new float[]{2f, 2f, 2f, 2f});
        Tensor adv = PolicyKernel.groupAdvantage(degenerate, 4, true, 1e-8);
        float[] av = T.toFloatArray(adv);
        double maxAbs = 0;
        for (float v : av) maxAbs = Math.max(maxAbs, Math.abs(v));
        check("degenerate group advantage == 0", 0.0, maxAbs);
    }

    // =====================================================================

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < TOL;
        if (!ok) failures++;
        System.out.printf("  %-38s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }
}
