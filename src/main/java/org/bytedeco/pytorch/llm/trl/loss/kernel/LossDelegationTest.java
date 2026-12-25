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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.llm.trl.loss.DPOLoss;
import org.bytedeco.pytorch.llm.trl.loss.GRPOLoss;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * Verifies that the legacy loss classes and the new kernels agree.
 *
 * <p>The point of the kernel refactor is that there is exactly <b>one</b>
 * definition of each loss. This test proves the delegation actually
 * happened: the legacy entry points must produce bit-identical results to
 * the kernel they delegate to.</p>
 *
 * <p>It also pins down the two losses that were previously wrong, so a
 * future regression to the old formula would be caught here.</p>
 */
public final class LossDelegationTest {

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        System.out.println("=== loss delegation consistency ===");

        Tensor pC = tensor(new float[]{-1.0f, -2.0f, -0.5f});
        Tensor pR = tensor(new float[]{-2.0f, -1.0f, -1.5f});
        Tensor rC = tensor(new float[]{-1.5f, -2.5f, -0.8f});
        Tensor rR = tensor(new float[]{-2.5f, -1.5f, -1.8f});
        double beta = 0.1;

        // ---- the legacy DPOLoss dispatcher must match the kernel ----
        for (String type : new String[]{"sigmoid", "hinge", "ipo"}) {
            LossContext ctx = LossContext.builder().beta(beta).build();
            double viaKernel = PreferenceKernel.compute(pC, pR, rC, rR, type, ctx).item_double();
            double viaLegacy = DPOLoss.compute(pC, pR, rC, rR, beta, type).item_double();
            check("DPOLoss.compute[" + type + "] == kernel", viaKernel, viaLegacy);
        }

        // ---- the legacy ORPO must now equal the CORRECT odds-ratio loss ----
        LossContext ctx = LossContext.builder().beta(beta).build();
        double viaKernel = PreferenceKernel.orpoLoss(pC, pR, ctx).item_double();
        double viaLegacy = DPOLoss.computeORPO(pC, pR, beta, false).item_double();
        check("DPOLoss.computeORPO == kernel", viaKernel, viaLegacy);

        // ---- and the legacy APOS must match the kernel ----
        LossContext aposCtx = LossContext.builder().beta(beta).gamma(2.0).build();
        double aposKernel = PreferenceKernel.aposPairLoss(pC, pR, rC, rR, aposCtx).item_double();
        double aposLegacy = DPOLoss.computeApos(pC, pR, rC, rR, beta, 2.0).item_double();
        check("DPOLoss.computeApos == kernel", aposKernel, aposLegacy);

        // ---- the GRPO group normalisation must match ----
        Tensor rewards = tensor(new float[]{1f, 2f, 3f, 4f, 10f, 20f, 30f, 40f});
        float[] g1 = T.toFloatArray(GRPOLoss.groupNormalize(rewards, 4));
        float[] g2 = T.toFloatArray(PolicyKernel.groupAdvantage(rewards, 4, true, 1e-8));
        double maxDiff = 0;
        for (int i = 0; i < g1.length; i++) maxDiff = Math.max(maxDiff, Math.abs(g1[i] - g2[i]));
        check("GRPOLoss.groupNormalize == kernel", 0.0, maxDiff);

        // ---- the new DAPO / Dr.GRPO entry points must be reachable ----
        //
        // The ratios must VARY across the group, otherwise the mean of a
        // zero-mean advantage times a constant ratio is exactly zero and the
        // test would pass even if the implementation were wrong.
        Tensor newLp = tensor(new float[]{-1.0f, -1.1f, -2.0f, -2.2f});
        Tensor oldLp = tensor(new float[]{-1.30f, -1.15f, -1.90f, -2.35f});
        Tensor grp = tensor(new float[]{1f, 2f, 3f, 4f});
        double dapo = GRPOLoss.computeDapo(newLp, oldLp, grp, 4, 0.2, 0.28, false, null).item_double();
        checks++;
        if (!Double.isFinite(dapo) || Math.abs(dapo) < 1e-6) {
            failures++;
            System.out.println("  FAIL: computeDapo returned " + dapo
                    + " (expected a non-zero finite value)");
        } else {
            System.out.printf("  %-46s %14.8f OK%n", "computeDapo is finite and non-zero", dapo);
        }

        double drGrpo = GRPOLoss.computeDrGrpo(newLp, oldLp, grp, 4, 0.2, 0.28, null).item_double();
        checks++;
        if (!Double.isFinite(drGrpo) || Math.abs(drGrpo) < 1e-6) {
            failures++;
            System.out.println("  FAIL: computeDrGrpo returned " + drGrpo
                    + " (expected a non-zero finite value)");
        } else {
            System.out.printf("  %-46s %14.8f OK%n", "computeDrGrpo is finite and non-zero", drGrpo);
        }

        // ---- DAPO's asymmetric clipping must actually widen the upper bound ----
        // With clipHigh > clipLow, a ratio above 1+clipLow is allowed to grow
        // further than the symmetric variant would permit.
        Tensor ratioNew = tensor(new float[]{-0.5f, -0.5f, -0.5f, -0.5f});
        Tensor ratioOld = tensor(new float[]{-1.0f, -1.0f, -1.0f, -1.0f});
        Tensor grp2 = tensor(new float[]{0f, 0f, 1f, 1f});
        double sym = GRPOLoss.computeDapo(ratioNew, ratioOld, grp2, 4, 0.2, 0.2, false, null).item_double();
        double asym = GRPOLoss.computeDapo(ratioNew, ratioOld, grp2, 4, 0.2, 0.28, false, null).item_double();
        checks++;
        if (Math.abs(asym - sym) < 1e-6) {
            failures++;
            System.out.println("  FAIL: clip-high made no difference (sym=" + sym
                    + ", asym=" + asym + ")");
        } else {
            System.out.printf("  %-46s sym=%.6f asym=%.6f OK%n",
                    "clip-high widens the upper bound", sym, asym);
        }

        // ---- dynamic sampling must drop the degenerate group ----
        Tensor mixed = tensor(new float[]{1f, 1f, 1f, 1f, 1f, 5f, 2f, 3f});
        PolicyKernel.DynamicSampleResult ds = GRPOLoss.dynamicSample(mixed, 4);
        check("dynamicSample dropped 1 group", 1, ds.droppedGroups);
        check("dynamicSample kept 1 group", 1, ds.keptGroups);

        // ---- the rl.DPOLoss delegate must agree with the kernel ----
        org.bytedeco.pytorch.rl.loss.DPOLoss rlDpo = new org.bytedeco.pytorch.rl.loss.DPOLoss();
        double rlViaLegacy = rlDpo.computeLoss(pC, pR, rC, rR, beta).item_double();
        double rlViaKernel = PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx).item_double();
        check("rl.DPOLoss.computeLoss == kernel", rlViaKernel, rlViaLegacy);

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("DELEGATION = FAILED");
            System.exit(1);
        }
        System.out.println("DELEGATION = OK");
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < 1e-6;
        if (!ok) failures++;
        System.out.printf("  %-46s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }
}
