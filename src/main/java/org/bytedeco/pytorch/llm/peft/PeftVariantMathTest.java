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
package org.bytedeco.pytorch.llm.peft;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.peft.diagnostics.StabilityProbe;
import org.bytedeco.pytorch.llm.peft.tuners.lora.LoraLinear;
import org.bytedeco.pytorch.llm.peft.tuners.lora.LoraLayer;
import org.bytedeco.pytorch.llm.transformers.utils.T;
import org.bytedeco.pytorch.nn.modules.LinearImpl;
import org.bytedeco.pytorch.nn.options.LinearOptions;

import static org.bytedeco.pytorch.global.torch.randn;
import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * Verifies the PEFT variant mathematics.
 *
 * <p>Three properties are checked:</p>
 * <ol>
 *   <li><b>DoRA</b> — at initialisation (B = 0, m = ||W||_c) the DoRA layer
 *       must produce <i>exactly</i> the base layer's output. If it does not,
 *       the magnitude/direction decomposition is wrong.</li>
 *   <li><b>PiSSA</b> — after the SVD-based init, the adapter must capture the
 *       dominant component of the base weight: {@code ‖B·A − W‖} must be much
 *       smaller than {@code ‖W‖} for a full-rank adapter.</li>
 *   <li><b>Stability probe</b> — the {@code lr × α/√r} classification must
 *       place known configurations in the right risk bands.</li>
 * </ol>
 */
public final class PeftVariantMathTest {

    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        doraIdentityAtInit();
        deltaWeightShapeAndValue();
        doraDivergesFromLora();
        pissaCapturesDominantComponent();
        stabilityProbeBands();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("PEFT MATH = FAILED");
            System.exit(1);
        }
        System.out.println("PEFT MATH = OK");
    }

    // =====================================================================
    // DoRA
    // =====================================================================

    /**
     * With B initialised to zero and the magnitude vector initialised to
     * {@code ‖W‖_c}, the DoRA weight is
     *
     * <pre>
     *   W_dora = ‖W‖_c ⊙ (W + 0) / ‖W‖_c = W
     * </pre>
     *
     * so the layer must be <b>exactly</b> the identity on the base layer.
     */
    private static void doraIdentityAtInit() {
        System.out.println("=== DoRA: identity at initialisation ===");

        int out = 16, in = 12;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(true));
        Tensor w = randn(out, in);
        copyNoGrad(base.weight(), w);

        // The DoRA flag lives in the config, so the test uses a real
        // LoraConfig with useDora(true) — exactly the path production takes.
        LoraConfig doraCfg = LoraConfig.builder()
                .r(4)
                .alpha(8.0)
                .useDora(true)
                .targetModules(new String[]{"linear"})
                .build();
        LoraLinear layer = new LoraLinear(base, "test.dora");
        layer.updateLayer("d", 4, 8.0, false, 0.0, true,
                new LoraConfigBridge(doraCfg));
        check("useDora flag propagated", 1.0,
                (double) (Boolean.TRUE.equals(layer.useDora().get("d")) ? 1 : 0));
        Tensor magnitude = layer.loraMagnitudeVector().get("d");
        checks++; if (magnitude == null) { failures++; System.out.println("  FAIL: no magnitude vector"); }
        check("magnitude vector length", (double) out, magnitude.numel());

        // The magnitude must equal the column-wise L2 norm of W.
        double[] wv = toDouble(w);
        double[] mv = toDouble(magnitude);
        double maxDiff = 0;
        for (int i = 0; i < out; i++) {
            double sum = 0;
            for (int j = 0; j < in; j++) {
                double v = wv[i * in + j];
                sum += v * v;
            }
            maxDiff = Math.max(maxDiff, Math.abs(Math.sqrt(sum) - mv[i]));
        }
        check("magnitude == column-wise ||W||_c", 0.0, maxDiff, 1e-4);

        // B is zero-initialised, so the DoRA output must equal the base output.
        Tensor x = randn(2, 3, in);
        Tensor baseOut = base.forward(x);
        Tensor doraOut = layer.forward(x);
        check("DoRA output == base output at init", 0.0,
                maxAbsDiff(baseOut, doraOut), 1e-5);
    }

    /**
     * The adapter's additive delta must have the base weight's shape and must
     * agree with what the forward pass actually adds.
     *
     * <p>This probes the {@code getDeltaWeight} implementation, which is what
     * {@code merge()} and {@code unmerge()} rely on.</p>
     */
    private static void deltaWeightShapeAndValue() {
        System.out.println("=== delta weight: shape and value ===");

        int out = 8, in = 6, r = 4;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        LoraConfig cfg = LoraConfig.builder()
                .r(r).alpha((double) r)
                .targetModules(new String[]{"linear"})
                .build();
        LoraLinear layer = new LoraLinear(base, "test.delta");
        layer.updateLayer("d", r, (double) r, false, 0.0, false, new LoraConfigBridge(cfg));

        // Give A and B non-trivial values.
        Tensor aW = ((LinearImpl) layer.loraA().get("d")).weight();
        Tensor bW = ((LinearImpl) layer.loraB().get("d")).weight();
        copyNoGrad(aW, randn((int) aW.size(0), (int) aW.size(1)));
        copyNoGrad(bW, randn((int) bW.size(0), (int) bW.size(1)));

        Tensor delta = layer.getDeltaWeight("d");
        check("delta shape == base weight shape", (double) (out * in), (double) delta.numel());
        check("delta shape matches", 1.0,
                (double) (delta.size(0) == out && delta.size(1) == in ? 1 : 0));

        // The forward pass adds  x @ (delta)^T  (in the [out,in] layout).
        // Verify the delta numerically against the forward difference.
        Tensor x = randn(2, 3, in);
        Tensor withAdapter = layer.forward(x);

        // Temporarily compute what the plain base layer gives.
        LinearImpl bare = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(bare.weight(), base.weight());
        Tensor baseOnly = bare.forward(x);

        // The difference must equal x @ delta^T.
        Tensor expected = org.bytedeco.pytorch.global.torch.matmul(x, delta.t());
        check("forward difference == x @ delta^T", 0.0,
                maxAbsDiff(withAdapter.sub(baseOnly), expected), 1e-4);
    }

    /**
     * Once B is non-zero, DoRA must NOT equal plain LoRA — this is the check
     * that would have caught the old implementation, which ran the plain
     * LoRA path even when {@code useDora} was set.
     */
    private static void doraDivergesFromLora() {
        System.out.println("=== DoRA: differs from plain LoRA ===");

        int out = 8, in = 6;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        copyNoGrad(base.weight(), randn(out, in));

        LoraConfig doraCfg = LoraConfig.builder()
                .r(4).alpha(8.0).useDora(true)
                .targetModules(new String[]{"linear"})
                .build();
        LoraLinear dora = new LoraLinear(base, "test.dora2");
        dora.updateLayer("d", 4, 8.0, false, 0.0, true,
                new LoraConfigBridge(doraCfg));

        // Give B a non-zero value so the adapter actually contributes.
        Tensor bW = ((LinearImpl) dora.loraB().get("d")).weight();
        copyNoGrad(bW, randn(out, 4));

        Tensor x = randn(2, 3, in);
        Tensor doraOut = dora.forward(x);

        // The plain-LoRA reference: base(x) + x·(s·B·A)ᵀ
        Tensor aW = ((LinearImpl) dora.loraA().get("d")).weight();
        double scaling = dora.scaling().get("d");
        Tensor delta = org.bytedeco.pytorch.global.torch.mm(
                bW, aW).mul(new org.bytedeco.pytorch.Scalar(scaling));
        Tensor plainLoRA = base.forward(x).add(
                org.bytedeco.pytorch.global.torch.matmul(x, delta.t()));

        double diff = maxAbsDiff(doraOut, plainLoRA);
        System.out.printf("    (DoRA vs plain-LoRA max diff = %.6f)%n", diff);
        checks++;
        if (diff < 1e-4) {
            failures++;
            System.out.println("  FAIL: DoRA produced the same output as plain LoRA — "
                    + "the DoRA path is not being taken");
        }

        // But DoRA at a *non-zero* B must still be a valid linear map.
        checks++;
        boolean finite = true;
        for (float v : T.toFloatArray(doraOut)) {
            if (!Float.isFinite(v)) { finite = false; break; }
        }
        if (!finite) {
            failures++;
            System.out.println("  FAIL: DoRA produced a non-finite output");
        }
    }

    // =====================================================================
    // PiSSA
    // =====================================================================

    /**
     * PiSSA initialises the adapter from the dominant singular subspace, so
     * for a full-rank adapter {@code ‖B·A − W‖} must be far smaller than
     * {@code ‖W‖}.
     */
    private static void pissaCapturesDominantComponent() {
        System.out.println("=== PiSSA: captures the dominant component ===");

        int out = 16, in = 16;
        LinearImpl base = new LinearImpl(new LinearOptions(in, out).bias(false));
        Tensor w = randn(out, in);
        copyNoGrad(base.weight(), w);
        double originalNorm = frobeniusNorm(w);

        LoraLinear layer = new LoraLinear(base, "test.pissa");
        int r = 16;   // full rank → the adapter should capture everything
        layer.updateLayer("p", r, (double) r, false, 0.0, false, null);

        try {
            org.bytedeco.pytorch.llm.peft.tuners.lora.LoraInitVariants
                    .pissaInit(layer, "p", 0);
        } catch (Exception e) {
            failures++;
            checks++;
            System.out.println("  FAIL: pissaInit threw " + e);
            return;
        }

        Tensor aW = ((LinearImpl) layer.loraA().get("p")).weight();   // [r, in]
        Tensor bW = ((LinearImpl) layer.loraB().get("p")).weight();   // [out, r]
        double scaling = layer.scaling().get("p");
        Tensor delta = org.bytedeco.pytorch.global.torch.mm(bW, aW)
                .mul(new org.bytedeco.pytorch.Scalar(scaling));

        // The residual base weight is W − s·B·A; for a full-rank adapter with
        // scaling = 1 it should be ≈ 0.
        double residualNorm = frobeniusNorm(base.weight());
        System.out.printf("    (original ||W|| = %.4f, residual after PiSSA = %.4f)%n",
                originalNorm, residualNorm);
        check("PiSSA residual << original norm", 0.0,
                residualNorm / originalNorm, 0.1);

        // And the adapter must reconstruct the original weight.
        double reconErr = frobeniusNorm(delta.sub(w)) / originalNorm;
        check("PiSSA reconstructs W", 0.0, reconErr, 0.1);
    }

    // =====================================================================
    // Stability probe
    // =====================================================================

    private static void stabilityProbeBands() {
        System.out.println("=== stability probe (lr x alpha/sqrt(r)) ===");

        // SAFE: 1e-4 * 8 / sqrt(16) = 2e-4
        StabilityProbe safe = new StabilityProbe(1e-4, 8.0, 16);
        check("safe effective lr", 2e-4, safe.effectiveAdapterLr(), 1e-12);
        check("safe risk", (double) StabilityProbe.Risk.SAFE.ordinal(),
                (double) safe.risk().ordinal());

        // CAUTION: 1e-3 * 8 / sqrt(16) = 2e-3 → that is HIGH.
        // 5e-4 * 8 / sqrt(16) = 1e-3 → HIGH (>= CAUTION_BOUNDARY)
        // 2e-4 * 8 / sqrt(16) = 4e-4 → SAFE
        // 4e-4 * 8 / sqrt(16) = 8e-4 → CAUTION
        StabilityProbe caution = new StabilityProbe(4e-4, 8.0, 16);
        check("caution effective lr", 8e-4, caution.effectiveAdapterLr(), 1e-12);
        check("caution risk", (double) StabilityProbe.Risk.CAUTION.ordinal(),
                (double) caution.risk().ordinal());

        StabilityProbe high = new StabilityProbe(1e-3, 8.0, 16);
        check("high risk", (double) StabilityProbe.Risk.HIGH.ordinal(),
                (double) high.risk().ordinal());

        // The boundary is exactly at 5e-4 → SAFE is "< boundary".
        StabilityProbe atBoundary = new StabilityProbe(5e-4 / (8.0 / 4.0), 8.0, 16);
        check("at boundary is CAUTION", (double) StabilityProbe.Risk.CAUTION.ordinal(),
                (double) atBoundary.risk().ordinal());

        // worstCase: the effective lr is lr x alpha/sqrt(r), so the SMALLEST
        // rank has the HIGHEST effective lr and is therefore the riskiest.
        // lr = 1e-4, alpha = 16:
        //   r=4  -> 1e-4 * 16 / 2      = 8e-4   (CAUTION)
        //   r=16 -> 1e-4 * 16 / 4      = 4e-4   (SAFE)
        //   r=64 -> 1e-4 * 16 / 8      = 2e-4   (SAFE)
        StabilityProbe worst = StabilityProbe.worstCase(1e-4, 16.0, new int[]{4, 64, 16});
        check("worstCase uses the smallest rank", 4, (double) worst.rank());
        check("worstCase is the highest risk", (double) StabilityProbe.Risk.CAUTION.ordinal(),
                (double) worst.risk().ordinal());

        // safeLearningRateForAll must use the SMALLEST rank, so that every
        // module is inside the safe band.
        double safeLr = StabilityProbe.safeLearningRateForAll(8.0, new int[]{4, 64, 16});
        StabilityProbe check1 = new StabilityProbe(safeLr, 8.0, 4);
        check("safeLearningRateForAll is safe for the smallest rank",
                (double) StabilityProbe.Risk.SAFE.ordinal(),
                (double) check1.risk().ordinal());
        // ...and it must ALSO be safe for the larger ranks (trivially true,
        // since a larger rank lowers the effective lr).
        StabilityProbe check2 = new StabilityProbe(safeLr, 8.0, 64);
        check("safeLearningRateForAll is safe for the largest rank",
                (double) StabilityProbe.Risk.SAFE.ordinal(),
                (double) check2.risk().ordinal());

        // The report must mention the key numbers.
        String report = safe.report();
        checks++;
        if (!report.contains("effective lr x a/sqrt(r)") || !report.contains("SAFE")) {
            failures++;
            System.out.println("  FAIL: the stability report is missing key fields:\n" + report);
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

    /** A copy that bypasses autograd's leaf-variable check. */
    private static void copyNoGrad(Tensor dst, Tensor src) {
        try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
            dst.copy_(src);
        }
    }

    private static double[] toDouble(Tensor t) {
        float[] f = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(t);
        double[] d = new double[f.length];
        for (int i = 0; i < f.length; i++) d[i] = f[i];
        return d;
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

    private static double frobeniusNorm(Tensor t) {
        float[] f = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(t);
        double s = 0;
        for (float v : f) s += (double) v * v;
        return Math.sqrt(s);
    }

    /**
     * A minimal {@link LoraLayer.LoraConfigBackref} over a real
     * {@link LoraConfig}, so the test drives the same code path production
     * does.
     */
    static final class LoraConfigBridge implements LoraLayer.LoraConfigBackref {
        private final LoraConfig cfg;
        LoraConfigBridge(LoraConfig cfg) { this.cfg = cfg; }

        @Override public int effectiveRank(String moduleName) { return cfg.r(); }
        @Override public double effectiveAlpha(String moduleName) { return cfg.alpha(); }
        @Override public String initLoraWeights() { return cfg.initLoraWeights(); }
        @Override public boolean useDora() { return cfg.useDora(); }
        @Override public boolean useRslora() { return cfg.useRslora(); }
        @Override public boolean fanInFanOut() { return cfg.fanInFanOut(); }
        @Override public boolean loraBias() { return cfg.loraBias() != 0; }
        @Override public LoraConfig.LoftQConfig loftqConfig() { return null; }
        @Override public LoraConfig.EvaConfig evaConfig() { return null; }
        @Override public LoraConfig.CordaConfig cordaConfig() { return null; }
        @Override public LoraConfig.LoraGAConfig loraGaConfig() { return null; }
        @Override public LoraConfig.BdLoraConfig bdLoraConfig() { return null; }
        @Override public LoraConfig.ArrowConfig arrowConfig() { return null; }
        @Override public LoraConfig.VeloraConfig veloraConfig() { return null; }
        @Override public LoraConfig.MontecloraConfig montecloraConfig() { return null; }
        @Override public boolean isAllLinear() { return false; }
    }
}
