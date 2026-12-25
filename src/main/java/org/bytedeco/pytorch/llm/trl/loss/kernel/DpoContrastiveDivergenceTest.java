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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.config.DPOConfig;
import org.bytedeco.pytorch.llm.trl.loss.kernel.LossContext;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PreferenceKernel;

import java.util.LinkedHashMap;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * Verifies the DPOTrainer's contrastive-divergence wiring.
 *
 * <p>The trainer is a thin dispatcher over the kernels; the property under
 * test is that the CD objectives it exposes produce <b>exactly</b> the values
 * the kernels produce, so that the trainer can never silently fall back to a
 * different loss than the one the user asked for.</p>
 */
public final class DpoContrastiveDivergenceTest {

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        System.out.println("=== DPO trainer / contrastive divergence ===");

        // --- The loss types must be accepted by the config ---
        for (String type : new String[]{"rnce", "mcpo"}) {
            checks++;
            try {
                DPOConfig cfg = DPOConfig.builder().lossType(type).beta(0.1).build();
                boolean ok = type.equals(cfg.lossType());
                if (!ok) failures++;
                System.out.printf("  %-44s %-8s %s%n",
                        "lossType " + type + " is accepted", cfg.lossType(), ok ? "OK" : "*** FAIL ***");
            } catch (RuntimeException e) {
                failures++;
                System.out.println("  FAIL: lossType " + type + " was rejected: " + e.getMessage());
            }
        }

        // --- The kernel dispatcher must route the CD types ---
        Tensor pC = tensor(new float[]{-1.0f, -2.0f});
        Tensor pR = tensor(new float[]{-2.0f, -1.0f});
        Tensor rC = tensor(new float[]{-1.5f, -2.5f});
        Tensor rR = tensor(new float[]{-2.5f, -1.5f});
        double beta = 0.1;

        LossContext ctx = LossContext.builder().beta(beta).build();
        double dpo = PreferenceKernel.compute(pC, pR, rC, rR, "sigmoid", ctx).item_double();
        double rnce = PreferenceKernel.compute(pC, pR, rC, rR, "rnce", ctx).item_double();
        double mcpo = PreferenceKernel.compute(pC, pR, rC, rR, "mcpo", ctx).item_double();

        // With a single candidate, both CD objectives must equal the sigmoid
        // DPO loss exactly (the paper's central result).
        check("rnce (M=1) == DPO", dpo, rnce);
        check("mcpo (M=1) == DPO", dpo, mcpo);

        // --- The multi-candidate form must differ from the pair form ---
        // Build the [B, M+1] reward matrix by hand and verify the RNCE loss
        // against the closed-form expression.
        Tensor policy = tensor(new float[][]{
                {-1.0f, -2.0f, -2.5f},
                {-2.0f, -3.0f, -1.0f}
        });
        Tensor ref = tensor(new float[][]{
                {-1.5f, -2.5f, -3.0f},
                {-2.5f, -3.5f, -1.5f}
        });
        double multi = ContrastiveDivergenceKernel.rnceLossFromLogps(policy, ref, beta, 0L)
                .item_double();

        float[][] p = {{-1.0f, -2.0f, -2.5f}, {-2.0f, -3.0f, -1.0f}};
        float[][] rf = {{-1.5f, -2.5f, -3.0f}, {-2.5f, -3.5f, -1.5f}};
        double sum = 0;
        for (int i = 0; i < p.length; i++) {
            double[] rewards = new double[p[i].length];
            for (int j = 0; j < p[i].length; j++) rewards[j] = p[i][j] - rf[i][j];
            double max = -Double.MAX_VALUE;
            for (double v : rewards) max = Math.max(max, beta * v);
            double s = 0;
            for (double v : rewards) s += Math.exp(beta * v - max);
            sum += -beta * rewards[0] + (max + Math.log(s));
        }
        check("rnce (M=2) multi-candidate", sum / p.length, multi);

        // The multi-candidate loss must NOT equal the pair loss, otherwise the
        // extra candidates would be ignored.
        checks++;
        if (Math.abs(multi - dpo) < 1e-6) {
            failures++;
            System.out.println("  FAIL: the multi-candidate RNCE equals the pair DPO loss — "
                    + "the extra candidates are being ignored");
        } else {
            System.out.printf("  %-44s pair=%.8f multi=%.8f (differs, OK)%n",
                    "multi-candidate rnce differs from pair dpo", dpo, multi);
        }

        // --- The hard negative must be selected from the candidates ---
        // The rewards are policy − ref:
        //   idx0 (preferred) = -1.0 - (-1.5) = +0.5
        //   idx1 (rejected)  = -2.0 - (-1.0) = -1.0
        //   idx2 (candidate) = -2.5 - (-3.0) = +0.5
        // The MC Kernel must pick idx2 (the highest-reward *candidate*),
        // not idx1 (the rejected one) — this is the hard-negative mining.
        Tensor policy2 = tensor(new float[][]{{-1.0f, -2.0f, -2.5f}});
        Tensor ref2 = tensor(new float[][]{{-1.5f, -1.0f, -3.0f}});
        double mcpoHard = ContrastiveDivergenceKernel.mcPoLoss(policy2, ref2, beta, 0.0)
                .item_double();
        // Reference: z = beta * ((p_c - p_hard) - (r_c - r_hard)) with hard=2.
        double z = beta * ((-1.0f - (-2.5f)) - ((-1.5f) - (-3.0f)));
        double expected = -Math.log(1.0 / (1.0 + Math.exp(-z)));
        check("mcpo selects the hard negative", expected, mcpoHard);

        // The pair loss (which uses the rejected idx1) must be different.
        Tensor policy3 = tensor(new float[][]{{-1.0f, -2.0f, -2.5f}});
        Tensor ref3 = tensor(new float[][]{{-1.5f, -1.0f, -3.0f}});
        double dpoPair = PreferenceKernel.sigmoidLoss(
                tensor(new float[]{-1.0f}), tensor(new float[]{-2.0f}),
                tensor(new float[]{-1.5f}), tensor(new float[]{-1.0f}),
                LossContext.builder().beta(beta).build()).item_double();
        checks++;
        if (Math.abs(mcpoHard - dpoPair) < 1e-6) {
            failures++;
            System.out.println("  FAIL: MC-PO did not switch to the hard negative "
                    + "(hard=" + mcpoHard + ", pair=" + dpoPair + ")");
        } else {
            System.out.printf("  %-44s pair=%.8f hard=%.8f (differs, OK)%n",
                    "mcpo picks the hard negative over the pair", dpoPair, mcpoHard);
        }

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("DPO CD = FAILED");
            System.exit(1);
        }
        System.out.println("DPO CD = OK");
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < 1e-5;
        if (!ok) failures++;
        System.out.printf("  %-44s expected=%12.8f actual=%12.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }
}
