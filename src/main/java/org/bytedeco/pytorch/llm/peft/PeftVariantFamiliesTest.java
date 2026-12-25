/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation, subject to the conditions of the GNU General
 * Public License version 2 as published by the Free Software Foundation.
 */
package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.peft.tuners.adalora.AdaLoraLinear;
import org.bytedeco.pytorch.llm.peft.tuners.lycoris.LoHaLinear;
import org.bytedeco.pytorch.llm.peft.tuners.lycoris.LoKrLinear;
import org.bytedeco.pytorch.llm.peft.tuners.oft.OftLinear;
import org.bytedeco.pytorch.llm.peft.tuners.vera.VeraLinear;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import static org.bytedeco.pytorch.global.torch.randn;

/**
 * Verifies the mathematics of the PEFT variant families that were previously
 * broken or missing:
 *
 * <ol>
 *   <li><b>Lycoris (LoHa / LoKr)</b> — the layer's forward pass must equal
 *       {@code base(x) + x·ΔWᵀ} with the delta the family actually
 *       prescribes: the Hadamard product for LoHa, the Kronecker product for
 *       LoKr. Before the fix the layer had no forward at all.</li>
 *   <li><b>OFT</b> — the rotation must be <b>orthogonal</b>
 *       ({@code R·Rᵀ = I}) and the merged weight must equal the rotated
 *       weight. Before the fix the "rotation" was a placeholder with the
 *       wrong shape.</li>
 *   <li><b>VeRA</b> — the delta must be {@code (λ_b⊙B)(λ_d⊙A)}, and the
 *       adapter must be a no-op at initialisation.</li>
 *   <li><b>AdaLoRA</b> — the delta must be {@code B(E⊙A)}, and the adapter
 *       must be a no-op at initialisation.</li>
 *   <li><b>Merge / unmerge</b> — for every family, merging must produce the
 *       same output as the unmerged forward pass, and unmerging must restore
 *       the base weight exactly.</li>
 * </ol>
 */
public final class PeftVariantFamiliesTest {

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        loHaIsHadamardProduct();
        loHaForwardMatchesDelta();
        loKrIsKroneckerProduct();
        loKrForwardMatchesDelta();
        oftRotationIsOrthogonal();
        oftForwardMatchesRotatedWeight();
        oftMergeUnmergeRoundTrip();
        veraIsNoOpAtInit();
        veraDeltaOrientation();
        adaloraIsNoOpAtInit();
        adaloraDeltaUsesDiagonalScaling();
        mergeUnmergeRoundTripAllFamilies();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("PEFT VARIANT FAMILIES = FAILED");
            System.exit(1);
        }
        System.out.println("PEFT VARIANT FAMILIES = OK");
    }

    // =====================================================================
    // LoHa
    // =====================================================================

    /**
     * LoHa's delta must be the <b>Hadamard product</b> of two rank-r
     * factorisations: {@code ΔW = (W1a·W1b) ⊙ (W2a·W2b)}.
     */
    private static void loHaIsHadamardProduct() {
        System.out.println("=== LoHa: delta is a Hadamard product ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        LoHaLinear layer = new LoHaLinear(base, "test.loha");
        layer.updateLayer("d", r, (double) r, false, 0.0, false);

        // Give all four factors non-trivial values.
        Tensor w1a = ((LinearImpl) layer.hadaW1a().get("d")).weight();
        Tensor w1b = ((LinearImpl) layer.hadaW1b().get("d")).weight();
        Tensor w2a = ((LinearImpl) layer.hadaW2a().get("d")).weight();
        Tensor w2b = ((LinearImpl) layer.hadaW2b().get("d")).weight();
        copyNoGrad(w1a, randn(out, r));
        copyNoGrad(w1b, randn(r, in));
        copyNoGrad(w2a, randn(out, r));
        copyNoGrad(w2b, randn(r, in));

        Tensor delta = layer.computeDelta("d");
        Tensor h1 = org.bytedeco.pytorch.global.torch.mm(w1a, w1b);
        Tensor h2 = org.bytedeco.pytorch.global.torch.mm(w2a, w2b);
        Tensor expected = h1.mul(h2);   // scaling is α/r = 1 here

        check("LoHa delta == (W1a·W1b) ⊙ (W2a·W2b)", 0.0,
                maxAbsDiff(delta, expected), 1e-4);

        // The Hadamard product of two rank-r matrices must be FULL rank when
        // r >= 2 — this is LoHa's whole selling point. A plain LoRA would give
        // rank r; a Hadamard product does not.
        Tensor sv = org.bytedeco.pytorch.global.torch.linalg_matrix_rank(delta);
        double rank = sv.item_double();
        System.out.printf("    (Hadamard product numerical rank = %.0f, r = %d)%n", rank, r);
        checks++;
        if (rank < r) {
            failures++;
            System.out.println("  FAIL: the Hadamard product is rank-deficient — "
                    + "this is NOT LoHa");
        }
    }

    /** The forward pass must add exactly {@code x·ΔWᵀ}. */
    private static void loHaForwardMatchesDelta() {
        System.out.println("=== LoHa: forward == base + x·ΔWᵀ ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        LoHaLinear layer = new LoHaLinear(base, "test.loha.fwd");
        layer.updateLayer("d", r, (double) r, false, 0.0, false);
        Tensor w1a = ((LinearImpl) layer.hadaW1a().get("d")).weight();
        Tensor w1b = ((LinearImpl) layer.hadaW1b().get("d")).weight();
        Tensor w2a = ((LinearImpl) layer.hadaW2a().get("d")).weight();
        Tensor w2b = ((LinearImpl) layer.hadaW2b().get("d")).weight();
        copyNoGrad(w1a, randn(out, r));
        copyNoGrad(w1b, randn(r, in));
        copyNoGrad(w2a, randn(out, r));
        copyNoGrad(w2b, randn(r, in));

        Tensor x = randn(2, 3, in);
        Tensor delta = layer.computeDelta("d");
        Tensor expected = base.forward(x).add(
                org.bytedeco.pytorch.global.torch.matmul(x, delta.t()));
        check("LoHa forward == base + x·ΔWᵀ", 0.0,
                maxAbsDiff(layer.forward(x), expected), 1e-4);
    }

    // =====================================================================
    // LoKr
    // =====================================================================

    /**
     * LoKr's delta must be the <b>Kronecker product</b> of the two blocks:
     * {@code ΔW = (W1 ⊗ W2)}.
     */
    private static void loKrIsKroneckerProduct() {
        System.out.println("=== LoKr: delta is a Kronecker product ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        LoKrLinear layer = new LoKrLinear(base, "test.lokr");
        layer.updateLayerWithFactorisation("d", r, (double) r, false, false, false, -1);

        // The factorisation of 8 is (2,4) and of 6 is (2,3).
        long[] shape = layer.shape("d");
        check("LoKr shape[out_l]", 2.0, shape[0]);
        check("LoKr shape[out_k]", 4.0, shape[1]);
        check("LoKr shape[in_m]", 2.0, shape[2]);
        check("LoKr shape[in_n]", 3.0, shape[3]);

        Tensor w1 = layer.lokrW1().get("d");   // [out_l, in_m]
        Tensor w2 = layer.lokrW2().get("d");   // [out_k, in_n]
        copyNoGrad(w1, randn((int) shape[0], (int) shape[2]));
        copyNoGrad(w2, randn((int) shape[1], (int) shape[3]));

        Tensor delta = layer.computeDelta("d");
        Tensor expected = org.bytedeco.pytorch.global.torch.kron(w1, w2);
        check("LoKr delta == kron(W1, W2)", 0.0, maxAbsDiff(delta, expected), 1e-4);
        check("LoKr delta shape == base weight shape",
                (double) (out * in), (double) delta.numel());
    }

    private static void loKrForwardMatchesDelta() {
        System.out.println("=== LoKr: forward == base + x·ΔWᵀ ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        LoKrLinear layer = new LoKrLinear(base, "test.lokr.fwd");
        layer.updateLayerWithFactorisation("d", r, (double) r, false, false, false, -1);
        long[] shape = layer.shape("d");
        copyNoGrad(layer.lokrW1().get("d"), randn((int) shape[0], (int) shape[2]));
        copyNoGrad(layer.lokrW2().get("d"), randn((int) shape[1], (int) shape[3]));

        Tensor x = randn(2, 3, in);
        Tensor delta = layer.computeDelta("d");
        Tensor expected = base.forward(x).add(
                org.bytedeco.pytorch.global.torch.matmul(x, delta.t()));
        check("LoKr forward == base + x·ΔWᵀ", 0.0,
                maxAbsDiff(layer.forward(x), expected), 1e-4);
    }

    // =====================================================================
    // OFT
    // =====================================================================

    /**
     * The OFT rotation must be orthogonal: {@code R·Rᵀ = I}. This is the
     * property that makes OFT stable, and it is what the broken placeholder
     * implementation did not have.
     */
    private static void oftRotationIsOrthogonal() {
        System.out.println("=== OFT: rotation is orthogonal ===");

        int out = 8, in = 8;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        OftLinear layer = new OftLinear(base, "test.oft", 4, false);
        // 2 blocks of size 4 → in_features = 8.
        layer.updateLayer("d", 2, 1.0, 4, false, 6e-5, false);

        // Give the rotation parameter a non-trivial value.
        Tensor packed = layer.oftR().get("d");
        copyNoGrad(packed, randn(2, 6));   // 4·3/2 = 6 upper-triangle entries

        Tensor rot = layer.rotation("d");
        check("OFT rotation shape", (double) (in * in), (double) rot.numel());

        // R·Rᵀ must equal the identity.
        Tensor ident = org.bytedeco.pytorch.global.torch.eye(in);
        Tensor rr = org.bytedeco.pytorch.global.torch.mm(rot, rot.t());
        check("OFT R·Rᵀ == I", 0.0, maxAbsDiff(rr, ident), 1e-3);
    }

    /**
     * The OFT forward must equal the forward of the <b>rotated</b> weight:
     * {@code base(Rᵀ·x) == (W₀·Rᵀ)·x}.
     */
    private static void oftForwardMatchesRotatedWeight() {
        System.out.println("=== OFT: forward == rotated-weight forward ===");

        int out = 8, in = 8;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        OftLinear layer = new OftLinear(base, "test.oft.fwd", 4, false);
        layer.updateLayer("d", 2, 1.0, 4, false, 6e-5, false);
        copyNoGrad(layer.oftR().get("d"), randn(2, 6));

        Tensor rot = layer.rotation("d");
        Tensor x = randn(2, 3, in);

        Tensor viaLayer = layer.forward(x);

        // The equivalent: build a linear with the rotated weight.
        Tensor rotatedW = org.bytedeco.pytorch.global.torch.mm(base.weight(), rot.t());
        LinearImpl rotated = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(rotated.weight(), rotatedW);
        Tensor viaRotated = rotated.forward(x);

        check("OFT forward == rotated-weight forward", 0.0,
                maxAbsDiff(viaLayer, viaRotated), 1e-3);
    }

    /**
     * Merging must produce the rotated weight, and unmerging must restore the
     * original weight exactly.
     */
    private static void oftMergeUnmergeRoundTrip() {
        System.out.println("=== OFT: merge / unmerge round trip ===");

        int out = 8, in = 8;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        Tensor original = randn(out, in);
        copyNoGrad(base.weight(), original);

        OftLinear layer = new OftLinear(base, "test.oft.merge", 4, false);
        layer.updateLayer("d", 2, 1.0, 4, false, 6e-5, false);
        copyNoGrad(layer.oftR().get("d"), randn(2, 6));

        Tensor rot = layer.rotation("d");
        Tensor expectedMerged = org.bytedeco.pytorch.global.torch.mm(base.weight(), rot.t());

        layer.merge("d", false);
        check("OFT merged weight == W₀·Rᵀ", 0.0,
                maxAbsDiff(base.weight(), expectedMerged), 1e-3);

        layer.unmerge("d");
        check("OFT unmerge restores W₀", 0.0,
                maxAbsDiff(base.weight(), original), 1e-3);
    }

    // =====================================================================
    // VeRA
    // =====================================================================

    /**
     * VeRA starts with {@code λ_b = 0}, so the adapter must contribute
     * nothing at initialisation.
     */
    private static void veraIsNoOpAtInit() {
        System.out.println("=== VeRA: no-op at initialisation ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        VeraLinear layer = new VeraLinear(base, "test.vera", r, 0.1);
        Tensor a = randn(r, in);
        Tensor b = randn(out, r);
        a.set_requires_grad(false);
        b.set_requires_grad(false);
        layer.initialiseFrozenVectors(a, b);
        layer.updateLayer("d", (double) r);

        Tensor x = randn(2, 3, in);
        check("VeRA output == base output at init", 0.0,
                maxAbsDiff(layer.forward(x), base.forward(x)), 1e-5);

        // λ_b must be zero, λ_d must be d_initial.
        Tensor lambdaB = layer.veraLambdaB().get("d");
        Tensor lambdaD = layer.veraLambdaA().get("d");
        check("VeRA λ_b == 0 at init", 0.0, maxAbs(lambdaB), 1e-8);
        check("VeRA λ_d == d_initial", 0.1, maxAbs(lambdaD), 1e-6);
    }

    /**
     * The VeRA delta must be {@code (λ_b ⊙ B)·(λ_d ⊙ A)} — the {@code λ}
     * vectors scale the <b>rows</b> of their respective matrices.
     */
    private static void veraDeltaOrientation() {
        System.out.println("=== VeRA: delta orientation ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        VeraLinear layer = new VeraLinear(base, "test.vera.d", r, 0.1);
        Tensor a = randn(r, in);
        Tensor b = randn(out, r);
        a.set_requires_grad(false);
        b.set_requires_grad(false);
        layer.initialiseFrozenVectors(a, b);
        layer.updateLayer("d", (double) r);

        // Set λ_b to something non-zero so the delta is non-trivial.
        Tensor lambdaB = layer.veraLambdaB().get("d");
        copyNoGrad(lambdaB, org.bytedeco.pytorch.global.torch.ones(
                new long[]{out},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat()))));

        Tensor delta = layer.getDeltaWeight("d");
        Tensor lambdaD = layer.veraLambdaA().get("d");
        Tensor expected = org.bytedeco.pytorch.global.torch.mm(
                b.mul(lambdaB.reshape(new long[]{out, 1})),
                a.mul(lambdaD.reshape(new long[]{r, 1})));
        check("VeRA delta == (λ_b⊙B)·(λ_d⊙A)", 0.0, maxAbsDiff(delta, expected), 1e-4);
    }

    // =====================================================================
    // AdaLoRA
    // =====================================================================

    /** AdaLoRA starts with {@code B = 0} and {@code E = 1}, so it is a no-op. */
    private static void adaloraIsNoOpAtInit() {
        System.out.println("=== AdaLoRA: no-op at initialisation ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        AdaLoraLinear layer = new AdaLoraLinear(base, "test.adalora");
        layer.updateLayer("d", r, (double) r, 0.0);

        Tensor x = randn(2, 3, in);
        check("AdaLoRA output == base output at init", 0.0,
                maxAbsDiff(layer.forward(x), base.forward(x)), 1e-5);

        Tensor e = layer.loraE().get("d");
        check("AdaLoRA E == 1 at init", 1.0, maxAbs(e), 1e-6);
    }

    /** The AdaLoRA delta must be {@code B·(E ⊙ A)·s}. */
    private static void adaloraDeltaUsesDiagonalScaling() {
        System.out.println("=== AdaLoRA: delta uses the diagonal scaling ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        AdaLoraLinear layer = new AdaLoraLinear(base, "test.adalora.d");
        layer.updateLayer("d", r, (double) r, 0.0);

        Tensor aW = ((LinearImpl) layer.loraA().get("d")).weight();   // [r, in]
        Tensor bW = ((LinearImpl) layer.loraB().get("d")).weight();   // [out, r]
        copyNoGrad(aW, randn(r, in));
        copyNoGrad(bW, randn(out, r));
        Tensor e = layer.loraE().get("d");
        copyNoGrad(e, org.bytedeco.pytorch.global.torch.rand(
                new long[]{r},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat()))));

        double scaling = layer.scaling().get("d");
        Tensor expected = org.bytedeco.pytorch.global.torch.mm(bW, aW.mul(e.reshape(new long[]{r, 1})))
                .mul(new org.bytedeco.pytorch.Scalar(scaling));
        check("AdaLoRA delta == B·(E⊙A)·s", 0.0,
                maxAbsDiff(layer.getDeltaWeight("d"), expected), 1e-4);
    }

    // =====================================================================
    // merge / unmerge round trip for every family
    // =====================================================================

    /**
     * For every additive family, merging must produce the same output as the
     * unmerged forward pass, and unmerging must restore the base weight.
     */
    private static void mergeUnmergeRoundTripAllFamilies() {
        System.out.println("=== merge / unmerge round trip (all additive families) ===");

        int out = 8, in = 6, r = 4;

        // ---- LoHa ----
        {
            LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
            Tensor original = randn(out, in);
            copyNoGrad(base.weight(), original);
            LoHaLinear layer = new LoHaLinear(base, "m.loha");
            layer.updateLayer("d", r, (double) r, false, 0.0, false);
            copyNoGrad(((LinearImpl) layer.hadaW1a().get("d")).weight(), randn(out, r));
            copyNoGrad(((LinearImpl) layer.hadaW1b().get("d")).weight(), randn(r, in));
            copyNoGrad(((LinearImpl) layer.hadaW2a().get("d")).weight(), randn(out, r));
            copyNoGrad(((LinearImpl) layer.hadaW2b().get("d")).weight(), randn(r, in));

            Tensor x = randn(2, in);
            Tensor unmergedOut = layer.forward(x);
            layer.merge("d", false);
            Tensor mergedOut = base.forward(x);
            check("LoHa: merged output == unmerged output", 0.0,
                    maxAbsDiff(mergedOut, unmergedOut), 1e-3);
            layer.unmerge("d");
            check("LoHa: unmerge restores W₀", 0.0,
                    maxAbsDiff(base.weight(), original), 1e-4);
        }

        // ---- LoKr ----
        {
            LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
            Tensor original = randn(out, in);
            copyNoGrad(base.weight(), original);
            LoKrLinear layer = new LoKrLinear(base, "m.lokr");
            layer.updateLayerWithFactorisation("d", r, (double) r, false, false, false, -1);
            long[] s = layer.shape("d");
            copyNoGrad(layer.lokrW1().get("d"), randn((int) s[0], (int) s[2]));
            copyNoGrad(layer.lokrW2().get("d"), randn((int) s[1], (int) s[3]));

            Tensor x = randn(2, in);
            Tensor unmergedOut = layer.forward(x);
            layer.merge("d", false);
            Tensor mergedOut = base.forward(x);
            check("LoKr: merged output == unmerged output", 0.0,
                    maxAbsDiff(mergedOut, unmergedOut), 1e-3);
            layer.unmerge("d");
            check("LoKr: unmerge restores W₀", 0.0,
                    maxAbsDiff(base.weight(), original), 1e-4);
        }

        // ---- VeRA ----
        {
            LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
            Tensor original = randn(out, in);
            copyNoGrad(base.weight(), original);
            VeraLinear layer = new VeraLinear(base, "m.vera", r, 0.1);
            Tensor a = randn(r, in);
            Tensor b = randn(out, r);
            a.set_requires_grad(false);
            b.set_requires_grad(false);
            layer.initialiseFrozenVectors(a, b);
            layer.updateLayer("d", (double) r);
            copyNoGrad(layer.veraLambdaB().get("d"), org.bytedeco.pytorch.global.torch.ones(
                    new long[]{out},
                    new org.bytedeco.pytorch.TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                    org.bytedeco.pytorch.global.torch.kFloat()))));

            Tensor x = randn(2, in);
            Tensor unmergedOut = layer.forward(x);
            layer.merge("d", false);
            Tensor mergedOut = base.forward(x);
            check("VeRA: merged output == unmerged output", 0.0,
                    maxAbsDiff(mergedOut, unmergedOut), 1e-3);
            layer.unmerge("d");
            check("VeRA: unmerge restores W₀", 0.0,
                    maxAbsDiff(base.weight(), original), 1e-4);
        }

        // ---- AdaLoRA ----
        {
            LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
            Tensor original = randn(out, in);
            copyNoGrad(base.weight(), original);
            AdaLoraLinear layer = new AdaLoraLinear(base, "m.adalora");
            layer.updateLayer("d", r, (double) r, 0.0);
            copyNoGrad(((LinearImpl) layer.loraA().get("d")).weight(), randn(r, in));
            copyNoGrad(((LinearImpl) layer.loraB().get("d")).weight(), randn(out, r));

            Tensor x = randn(2, in);
            Tensor unmergedOut = layer.forward(x);
            layer.merge("d", false);
            Tensor mergedOut = base.forward(x);
            check("AdaLoRA: merged output == unmerged output", 0.0,
                    maxAbsDiff(mergedOut, unmergedOut), 1e-3);
            layer.unmerge("d");
            check("AdaLoRA: unmerge restores W₀", 0.0,
                    maxAbsDiff(base.weight(), original), 1e-4);
        }
    }

    // =====================================================================
    // helpers
    // =====================================================================

    private static void check(String name, double expected, double actual) {
        check(name, expected, actual, 1e-6);
    }

    private static void check(String name, double expected, double actual, double tol) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < tol;
        if (!ok) failures++;
        System.out.printf("  %-46s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }

    private static Tensor randn(int a, int b) {
        return org.bytedeco.pytorch.global.torch.randn(
                new long[]{a, b},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
    }

    private static Tensor randn(int a, int b, int c) {
        return org.bytedeco.pytorch.global.torch.randn(
                new long[]{a, b, c},
                new org.bytedeco.pytorch.TensorOptions()
                        .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(
                                org.bytedeco.pytorch.global.torch.kFloat())));
    }

    private static void copyNoGrad(Tensor dst, Tensor src) {
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            dst.copy_(src);
        }
    }

    private static double maxAbsDiff(Tensor a, Tensor b) {
        float[] fa = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(a);
        float[] fb = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(b);
        double m = 0;
        for (int i = 0; i < Math.min(fa.length, fb.length); i++) {
            m = Math.max(m, Math.abs(fa[i] - fb[i]));
        }
        return m;
    }

    private static double maxAbs(Tensor a) {
        float[] fa = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(a);
        double m = 0;
        for (float v : fa) m = Math.max(m, Math.abs(v));
        return m;
    }
}
