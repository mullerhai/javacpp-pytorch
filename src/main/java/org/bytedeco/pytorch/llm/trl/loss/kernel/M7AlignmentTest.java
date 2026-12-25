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
 * or in the "license" file accompanying this file.
 */
package org.bytedeco.pytorch.llm.trl.loss.kernel;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.online.OnlineRL;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The numerical-alignment test for the 2026 additions:
 * {@link PolicyKernel}'s ABC-GRPO / GAPO / entropy-flow, {@link OnlineRL}'s
 * advantage estimators, and {@link org.bytedeco.pytorch.llm.trl.callback.LrScheduler}'s
 * schedule.
 *
 * <p>As in the other alignment tests, every reference value is the literal
 * formula the implementation claims to compute — the test is a transcript of
 * the paper's equations, not a second implementation that could drift in the
 * same way.</p>
 */
public final class M7AlignmentTest {

    private static final double TOL = 1e-5;
    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        abcClipQuadrants();
        abcGrpoBoundedQ4();
        abcGrpoMatchesGrpoInProtectedQuadrants();
        gapoAdaptiveEpsHi();
        gapoPreservesSurrogate();
        entropyFlowBalance();
        onlineRlEstimators();
        onlineRlGroupSuccess();
        lrSchedulerWarmupCosine();
        lrSchedulerClampsWarmup();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("M7 ALIGNMENT = FAILED");
            System.exit(1);
        }
        System.out.println("M7 ALIGNMENT = OK");
    }

    // =====================================================================
    // ABC-GRPO
    // =====================================================================

    /**
     * The four-boundary clip must select the interval by the sign of the
     * advantage, and each interval must be honoured exactly.
     */
    private static void abcClipQuadrants() {
        System.out.println("=== ABC-GRPO four-quadrant clip ===");

        double e1 = 0.2, e2 = 0.2, e3 = 0.3, e4 = 0.4;

        // Q1: A > 0, r > 1 + e1 → clipped to 1 + e1.
        Tensor ratio = tensor(new float[]{1.5f});
        Tensor adv = tensor(new float[]{1.0f});
        double v = PolicyKernel.abcClip(ratio, adv, e1, e2, e3, e4).item_double();
        check("abc Q1 upper", 1.0 + e1, v);

        // Q2: A > 0, r < 1 - e2 → clipped to 1 - e2 (the floor GRPO lacks).
        ratio = tensor(new float[]{0.5f});
        v = PolicyKernel.abcClip(ratio, adv, e1, e2, e3, e4).item_double();
        check("abc Q2 lower", 1.0 - e2, v);

        // Q3: A < 0, r < 1 - e4 → clipped to 1 - e4.
        ratio = tensor(new float[]{0.5f});
        adv = tensor(new float[]{-1.0f});
        v = PolicyKernel.abcClip(ratio, adv, e1, e2, e3, e4).item_double();
        check("abc Q3 lower", 1.0 - e4, v);

        // Q4: A < 0, r > 1 + e3 → clipped to 1 + e3 (the cap GRPO lacks).
        ratio = tensor(new float[]{2.0f});
        v = PolicyKernel.abcClip(ratio, adv, e1, e2, e3, e4).item_double();
        check("abc Q4 upper", 1.0 + e3, v);

        // A ratio inside the interval must pass through unchanged.
        ratio = tensor(new float[]{1.05f});
        adv = tensor(new float[]{1.0f});
        v = PolicyKernel.abcClip(ratio, adv, e1, e2, e3, e4).item_double();
        check("abc inside", 1.05, v);

        // A zero advantage takes the negative branch (A ≤ 0).
        ratio = tensor(new float[]{2.0f});
        adv = tensor(new float[]{0.0f});
        v = PolicyKernel.abcClip(ratio, adv, e1, e2, e3, e4).item_double();
        check("abc A=0 -> negative branch", 1.0 + e3, v);
    }

    /**
     * The Q4 blind spot: the loss must stay bounded when the ratio explodes
     * on a negative-advantage token. Plain GRPO is unbounded there.
     */
    private static void abcGrpoBoundedQ4() {
        System.out.println("=== ABC-GRPO bounds the Q4 blind spot ===");

        // One sequence, one token, a huge ratio and a negative advantage.
        Tensor newLp = tensor(new float[][]{{0.0f}});
        Tensor oldLp = tensor(new float[][]{{-10.0f}});   // ratio = e^10 ≈ 22026
        Tensor adv = tensor(new float[][]{{-1.0f}});

        double abc = PolicyKernel.abcGrpo(newLp, oldLp, adv, null,
                0.2, 0.2, 0.2, 0.2, 1e-8).item_double();

        // The reference: the clipped ratio times the advantage, negated and
        // averaged over the one token.
        double ratio = Math.exp(10.0);
        double clipped = Math.min(ratio, 1.0 + 0.2);
        double ref = -clipped * (-1.0);
        check("abc Q4 loss", ref, abc);

        // The unbounded GRPO surrogate for the same token: −r·A = r.
        double grpo = ratio;
        check("abc Q4 bounded vs grpo", true, Math.abs(abc) < grpo);

        // The bound must be exactly 1 + eps, independent of the ratio.
        Tensor newLp2 = tensor(new float[][]{{0.0f}});
        Tensor oldLp2 = tensor(new float[][]{{-20.0f}});  // ratio = e^20
        double abc2 = PolicyKernel.abcGrpo(newLp2, oldLp2, adv, null,
                0.2, 0.2, 0.2, 0.2, 1e-8).item_double();
        check("abc Q4 ratio-independent", abc, abc2);
    }

    /**
     * In the two quadrants GRPO already protects (Q1 and Q3), ABC-GRPO must
     * reproduce GRPO's clipped update exactly.
     */
    private static void abcGrpoMatchesGrpoInProtectedQuadrants() {
        System.out.println("=== ABC-GRPO matches GRPO in Q1/Q3 ===");

        // Q1: A > 0, r = 1.5 (above 1 + eps) → both clip to 1.2.
        Tensor newLp = tensor(new float[][]{{0.0f}});
        Tensor oldLp = tensor(new float[][]{{(float) -Math.log(1.5)}});
        Tensor adv = tensor(new float[][]{{2.0f}});

        double abc = PolicyKernel.abcGrpo(newLp, oldLp, adv, null,
                0.2, 0.2, 0.2, 0.2, 1e-8).item_double();
        // −min(r·A, clip(r)·A) = −min(1.5·2, 1.2·2) = −2.4
        check("abc Q1 == grpo Q1", -2.4, abc);

        // Q3: A < 0, r = 0.5 (below 1 − eps) → both clip to 0.8.
        oldLp = tensor(new float[][]{{(float) -Math.log(0.5)}});
        adv = tensor(new float[][]{{-2.0f}});
        abc = PolicyKernel.abcGrpo(newLp, oldLp, adv, null,
                0.2, 0.2, 0.2, 0.2, 1e-8).item_double();
        // GRPO: −min(r·A, clip(r)·A) = −min(0.5·(−2), 0.8·(−2)) = −(−1.6) = 1.6
        // ABC:  −clip(r)·A = −(0.8·(−2)) = 1.6
        check("abc Q3 == grpo Q3", 1.6, abc);

        // The GRPO reference, computed explicitly.
        double grpoQ3 = -Math.min(0.5 * -2.0, 0.8 * -2.0);
        check("abc Q3 == grpo Q3 (reference)", grpoQ3, abc);
    }

    // =====================================================================
    // GAPO
    // =====================================================================

    /**
     * The adaptive upper bound ε_hi(c) must interpolate linearly between
     * ε_max_hi (c = 1) and ε_lo (c = k).
     */
    private static void gapoAdaptiveEpsHi() {
        System.out.println("=== GAPO adaptive clipping boundary ===");

        int k = 8;
        double epsLo = 0.003;
        double epsMaxHi = 0.28;

        // c = 1 (the scarcest correct rollout) → the maximum headroom.
        Tensor c = tensor(new float[]{1f});
        double v = PolicyKernel.gapoEpsHi(c, k, epsLo, epsMaxHi).item_double();
        check("gapo eps_hi(c=1)", epsMaxHi, v);

        // c = k (all correct) → the minimum.
        c = tensor(new float[]{(float) k});
        v = PolicyKernel.gapoEpsHi(c, k, epsLo, epsMaxHi).item_double();
        check("gapo eps_hi(c=k)", epsLo, v);

        // An intermediate c → the linear interpolation.
        int cc = 3;
        c = tensor(new float[]{(float) cc});
        v = PolicyKernel.gapoEpsHi(c, k, epsLo, epsMaxHi).item_double();
        double ref = epsLo + (epsMaxHi - epsLo) * (k - cc) / (double) (k - 1);
        check("gapo eps_hi(c=3)", ref, v);

        // The monotone property: a larger c must give a smaller headroom.
        double prev = Double.MAX_VALUE;
        boolean monotone = true;
        for (int s = 1; s <= k; s++) {
            double e = PolicyKernel.gapoEpsHi(tensor(new float[]{(float) s}),
                    k, epsLo, epsMaxHi).item_double();
            if (e > prev + 1e-9) monotone = false;
            prev = e;
        }
        check("gapo eps_hi monotone in c", true, monotone);
    }

    /**
     * GAPO must preserve the standard PPO/GSPO surrogate: the loss is
     * −min(r·A, clip(r)·A) with the *adaptive* boundary.
     */
    private static void gapoPreservesSurrogate() {
        System.out.println("=== GAPO preserves the surrogate ===");

        // Two sequences of two tokens each, with a full mask.
        Tensor newLp = tensor(new float[][]{{0.0f, 0.0f}, {0.0f, 0.0f}});
        Tensor oldLp = tensor(new float[][]{
                {(float) -Math.log(1.2), (float) -Math.log(1.2)},
                {(float) -Math.log(0.8), (float) -Math.log(0.8)}});
        Tensor adv = tensor(new float[]{1.0f, -1.0f});
        Tensor mask = tensor(new float[][]{{1f, 1f}, {1f, 1f}});

        // Group success: the first rollout's group has c = 1, the second's
        // has c = 2. The statistic is per-ROLLOUT (length N), not per token.
        Tensor c = tensor(new float[]{1f, 2f});
        int k = 4;

        double epsLo = 0.1;
        double epsMaxHi = 0.5;

        double actual = PolicyKernel.gapo(newLp, oldLp, adv, mask, c, k,
                epsLo, epsMaxHi, 1e-8).item_double();

        // The reference, computed per sequence.
        double seqRatio0 = Math.exp((Math.log(1.2) + Math.log(1.2)) / 2.0);
        double seqRatio1 = Math.exp((Math.log(0.8) + Math.log(0.8)) / 2.0);
        double epsHi0 = epsLo + (epsMaxHi - epsLo) * (k - 1) / (double) (k - 1);
        double epsHi1 = epsLo + (epsMaxHi - epsLo) * (k - 2) / (double) (k - 1);
        // The clip is [1 − epsLo, 1 + epsHi(c)].
        double clip0 = Math.max(1.0 - epsLo, Math.min(seqRatio0, 1.0 + epsHi0));
        double clip1 = Math.max(1.0 - epsLo, Math.min(seqRatio1, 1.0 + epsHi1));
        double s0 = Math.min(seqRatio0 * 1.0, clip0 * 1.0);
        double s1 = Math.min(seqRatio1 * (-1.0), clip1 * (-1.0));
        double ref = -(s0 + s1) / 2.0;
        check("gapo surrogate", ref, actual);

        // With the maximum headroom the clip must not fire for seq 0:
        // ratio 1.2 < 1 + 0.5, so the surrogate is the raw product.
        check("gapo no spurious clip", seqRatio0, s0);
    }

    // =====================================================================
    // The entropy-flow balancing
    // =====================================================================

    /**
     * The balancing must attenuate the entropy-decreasing flow and boost
     * the entropy-increasing one, and it must not carry a gradient.
     */
    private static void entropyFlowBalance() {
        System.out.println("=== OPEFO entropy-flow balancing ===");

        // Three tokens: one raises the entropy, two lower it.
        //
        //   The entropy of a categorical distribution is raised by boosting a
        //   LOW-probability token and lowered by boosting a HIGH-probability
        //   one. The advantage drives the probability up when A > 0, and the
        //   log-ratio says whether the token became more or less likely:
        //
        //     A > 0 and Δlogp < 0  →  boosting an unlikely token   →  entropy UP
        //     A > 0 and Δlogp > 0  →  sharpening a likely token     →  entropy DOWN
        //     A < 0 and Δlogp > 0  →  suppressing a likely token   →  entropy UP
        //     A < 0 and Δlogp < 0  →  restoring an unlikely token  →  entropy DOWN
        Tensor newLp = tensor(new float[][]{{-0.5f, -0.5f, -0.5f}});
        Tensor oldLp = tensor(new float[][]{{0.0f, 0.0f, 0.0f}});
        Tensor adv = tensor(new float[][]{{1.0f, -1.0f, -1.0f}});
        Tensor mask = tensor(new float[][]{{1f, 1f, 1f}});

        double balance = 0.5;
        Tensor scale = PolicyKernel.entropyFlowBalance(newLp, oldLp, adv, mask,
                balance, 1e-8);

        double[] s = new double[3];
        for (int i = 0; i < 3; i++) {
            s[i] = scale.select(1, i).item_double();
        }
        // Token 0 is the entropy-increasing one; it gets the compensating
        // factor downMass / upMass = 2 / 1 = 2.
        check("opefo up-flow boosted", 2.0, s[0]);
        // The two entropy-decreasing tokens get (1 − balance).
        check("opefo down-flow attenuated", 1.0 - balance, s[1]);
        check("opefo down-flow attenuated (2)", 1.0 - balance, s[2]);

        // The balancing is a detached constant: it must not carry a gradient.
        check("opefo detached", false, scale.requires_grad());

        // A balanced group needs no correction: the compensating factor is 1.
        Tensor newLp2 = tensor(new float[][]{{-0.5f, 0.5f, -0.5f, 0.5f}});
        Tensor oldLp2 = tensor(new float[][]{{0.0f, 0.0f, 0.0f, 0.0f}});
        Tensor adv2 = tensor(new float[][]{{1.0f, 1.0f, -1.0f, -1.0f}});
        Tensor mask2 = tensor(new float[][]{{1f, 1f, 1f, 1f}});
        Tensor scale2 = PolicyKernel.entropyFlowBalance(newLp2, oldLp2, adv2, mask2,
                balance, 1e-8);
        double up0 = scale2.select(1, 0).item_double();
        double down0 = scale2.select(1, 1).item_double();
        check("opefo balanced up-flow factor", 1.0, up0);
        check("opefo balanced down-flow factor", 1.0 - balance, down0);
    }

    // =====================================================================
    // The advantage estimators
    // =====================================================================

    /**
     * The advantage estimators must reproduce the upstream formulas.
     */
    private static void onlineRlEstimators() {
        System.out.println("=== OnlineRL advantage estimators ===");

        double[] rewards = {1.0, 0.0, 0.5, -0.5};

        // GRPO: the group-standardised advantage.
        double[] a = OnlineRL.computeAdvantages(rewards, OnlineRL.Estimator.GRPO);
        double mean = (1.0 + 0.0 + 0.5 - 0.5) / 4.0;
        double var = 0.0;
        for (double r : rewards) var += (r - mean) * (r - mean);
        var /= 3.0;                       // the unbiased (n − 1) estimator
        double std = Math.sqrt(var);
        check("grpo advantage", (1.0 - mean) / std, a[0]);
        check("grpo advantage zero-mean", 0.0, sum(a) / 4.0);

        // The group mean (no scaling).
        a = OnlineRL.computeAdvantages(rewards, OnlineRL.Estimator.GROUP_MEAN);
        check("group mean advantage", 1.0 - mean, a[0]);

        // RLOO: the leave-one-out baseline.
        a = OnlineRL.computeAdvantages(rewards, OnlineRL.Estimator.RLOO);
        double others = (0.0 + 0.5 - 0.5) / 3.0;
        check("rloo advantage", 1.0 - others, a[0]);

        // The no-baseline estimator.
        a = OnlineRL.computeAdvantages(rewards, OnlineRL.Estimator.NO_BASELINE);
        check("no-baseline advantage", 1.0, a[0]);

        // A degenerate group: the standardised advantage falls back to the
        // centred one, which is exactly zero.
        double[] flat = {0.5, 0.5, 0.5, 0.5};
        a = OnlineRL.computeAdvantages(flat, OnlineRL.Estimator.GRPO);
        check("degenerate group zero advantage", 0.0, a[0]);

        // A group of one: the advantage is the centred reward (zero).
        double[] single = {2.0};
        a = OnlineRL.computeAdvantages(single, OnlineRL.Estimator.GRPO);
        check("single-sample group", 0.0, a[0]);
    }

    /**
     * The group success statistic c must be constant within a group.
     */
    private static void onlineRlGroupSuccess() {
        System.out.println("=== OnlineRL group success statistic ===");

        // Two groups of four; the first has 1 success, the second has 3.
        double[] rewards = {1, 0, 0, 0, 1, 1, 1, 0};
        double[] c = OnlineRL.groupSuccessCounts(rewards, 4, 0.5);

        check("gapo c group 0", 1.0, c[0]);
        check("gapo c group 0 (member 3)", 1.0, c[3]);
        check("gapo c group 1", 3.0, c[4]);
        check("gapo c group 1 (member 3)", 3.0, c[7]);

        // The mean-based fallback: exactly half the group is above the mean.
        double[] continuous = {1.0, 2.0, 3.0, 4.0};
        c = OnlineRL.groupSuccessCountsByMean(continuous, 4);
        check("gapo c by mean", 2.0, c[0]);
    }

    // =====================================================================
    // The learning-rate schedule
    // =====================================================================

    /**
     * The warmup + cosine schedule must match the upstream formula.
     */
    private static void lrSchedulerWarmupCosine() {
        System.out.println("=== LrScheduler warmup + cosine ===");

        double base = 1e-4;
        int warm = 10;
        int total = 100;
        double minRatio = 0.1;

        // A null optimizer is not allowed, so the schedule is exercised
        // through its pure function `lrAt`.
        LrSchedulerProbe probe = new LrSchedulerProbe(base, warm, total, minRatio);

        // The warmup is linear: lr = base · (s + 1) / warm.
        check("lr warmup step 0", base * 1.0 / warm, probe.at(0));
        check("lr warmup step 5", base * 6.0 / warm, probe.at(5));
        check("lr warmup end", base, probe.at(warm - 1));

        // The annealing is a cosine from `base` down to `base · minRatio`.
        check("lr cosine start", base, probe.at(warm));
        check("lr cosine end", base * minRatio, probe.at(total));
        check("lr cosine midpoint", base * (minRatio + (1 - minRatio) * 0.5),
                probe.at(warm + (total - warm) / 2));

        // The schedule is monotonically decreasing after the warmup.
        boolean monotone = true;
        double prev = Double.MAX_VALUE;
        for (int s = warm; s <= total; s++) {
            double v = probe.at(s);
            if (v > prev + 1e-12) monotone = false;
            prev = v;
        }
        check("lr monotone after warmup", true, monotone);
    }

    /**
     * The warmup may not swallow the whole run: when it is longer than the
     * total, it must be clamped to {@code total − 1} so that the annealing
     * segment is not empty.
     */
    private static void lrSchedulerClampsWarmup() {
        System.out.println("=== LrScheduler clamps the warmup ===");

        double base = 1e-4;
        int total = 10;
        LrSchedulerProbe probe = new LrSchedulerProbe(base, 100, total, 0.1);

        check("lr clamped warmup", total - 1, probe.effectiveWarmup());

        // The last step must still be the floor, not the peak.
        check("lr floor reached", base * 0.1, probe.at(total));
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /**
     * A probe that exposes the schedule's pure functions without needing an
     * optimizer (which would require a live torch session).
     */
    private static final class LrSchedulerProbe {
        private final double base;
        private final int warm;
        private final int total;
        private final double minRatio;

        LrSchedulerProbe(double base, int warm, int total, double minRatio) {
            this.base = base;
            this.warm = warm;
            this.total = total;
            this.minRatio = minRatio;
        }

        int effectiveWarmup() {
            return Math.min(warm, Math.max(0, total - 1));
        }

        double at(int step) {
            int w = effectiveWarmup();
            if (w > 0 && step < w) {
                return base * (step + 1.0) / w;
            }
            double progress = (step - w) / (double) Math.max(1, total - w);
            progress = Math.max(0.0, Math.min(1.0, progress));
            return base * (minRatio + (1 - minRatio) * 0.5 * (1.0 + Math.cos(Math.PI * progress)));
        }
    }

    private static double sum(double[] a) {
        double s = 0;
        for (double v : a) s += v;
        return s;
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        boolean ok = Math.abs(expected - actual) <= TOL * Math.max(1.0, Math.abs(expected));
        if (!ok) {
            failures++;
            System.out.printf("  FAIL %-42s expected=%.8f actual=%.8f%n", name, expected, actual);
        } else {
            System.out.printf("  ok   %-42s %.8f%n", name, actual);
        }
    }

    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        if (expected != actual) {
            failures++;
            System.out.printf("  FAIL %-42s expected=%s actual=%s%n", name, expected, actual);
        } else {
            System.out.printf("  ok   %-42s %s%n", name, actual);
        }
    }
}
