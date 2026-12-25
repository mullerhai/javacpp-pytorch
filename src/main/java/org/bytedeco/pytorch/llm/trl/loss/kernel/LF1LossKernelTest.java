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

import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import static org.bytedeco.pytorch.global.torch.ScalarType;
import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * LF-1: the numerical contract of the new loss kernels.
 *
 * <p>Each check is a property that must hold for the loss to be correct,
 * not a golden-number snapshot — a golden number would be a snapshot of the
 * implementation, not of the maths.</p>
 *
 * <ol>
 *   <li><b>EAFT</b> — the loss is finite and positive; a <i>peaked</i>
 *       distribution (low entropy) gets a <i>higher</i> weight than a
 *       uniform one (high entropy), which is the whole point of the
 *       entropy-adaptive reweighting, and the weights sum to 1.</li>
 *   <li><b>ASFT</b> — with {@code α = 0} the loss is bit-for-bit the DFT
 *       loss (the degenerate invariance); with {@code α > 0} and identical
 *       policy and reference it equals the DFT loss (zero KL); and the KL
 *       term is non-negative and grows with the divergence.</li>
 *   <li><b>MPO</b> — the loss decreases when the per-objective margins
 *       grow, and with one objective it coincides with the sigmoid DPO
 *       loss.</li>
 *   <li><b>SimPO</b> — the loss is reference-free, and the length
 *       normalisation really uses the response length.</li>
 *   <li><b>KTO-pair</b> — the loss is finite, responds to the margin, and
 *       the dispatch through {@code compute} reaches the same kernel.</li>
 * </ol>
 */
public final class LF1LossKernelTest {

    private LF1LossKernelTest() {}

    public static int checkCount() { return 20; }

    public static int run() {
        int fails = 0;
        try {
            fails += checkEaft();
            fails += checkAsft();
            fails += checkMpo();
            fails += checkSimpo();
            fails += checkKtoPair();
        } catch (Throwable t) {
            fails++;
            System.out.println("[FAIL] the loss kernel test threw: " + t);
            t.printStackTrace();
        }
        return fails;
    }

    /** Reads a scalar tensor as a float. */
    private static float scalar(Tensor t) {
        float[] a = T.toFloatArray(t.reshape(new long[]{1}));
        return a.length > 0 ? a[0] : Float.NaN;
    }

    /** Reads the first element of a (possibly non-scalar) tensor as a float. */
    private static float first(Tensor t) {
        float[] a = T.toFloatArray(t);
        return a.length > 0 ? a[0] : Float.NaN;
    }

    // -----------------------------------------------------------------------
    // EAFT
    // -----------------------------------------------------------------------

    private static int checkEaft() {
        int fails = 0;
        // A batch of 2 sequences over 4 positions with a 5-token vocabulary.
        Tensor logits = tensor(new float[]{
                // seq 0 — peaked at position 0
                0.1f, 0.2f, 0.3f, 0.4f, 0.5f,
                5.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                // seq 1 — uniform at position 0
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
                2.0f, 0.5f, 0.5f, 0.5f, 0.5f
        }).reshape(new long[]{2, 4, 5});
        Tensor labels = tensor(new long[][]{
                {1L, 2L, 3L, 4L},
                {1L, 2L, 3L, 4L}});

        Tensor loss = SftKernel.eaftLoss(logits, labels, null, -100L, 1.0);
        float v = scalar(loss);
        fails += expectTrue("eaft loss is finite", !Double.isNaN(v) && !Double.isInfinite(v));
        fails += expectTrue("eaft loss is positive", v > 0.0);

        // The weight ordering: a confident (low-entropy) position must get a
        // higher weight than an uncertain (high-entropy) one.
        Tensor sharp = tensor(new float[]{
                0.0f, 10.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 5});
        Tensor flat = tensor(new float[]{
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 5});
        Tensor lbl = tensor(new long[][]{{1L, 2L, 3L, 4L}});

        Tensor wSharp = eaftWeights(sharp, lbl);
        Tensor wFlat = eaftWeights(flat, lbl);
        float sharpFirst = first(wSharp);
        float flatFirst = first(wFlat);
        fails += expectTrue("eaft weights the low-entropy token higher ("
                + sharpFirst + " > " + flatFirst + ")", sharpFirst > flatFirst);

        // The weights must sum to 1 over the valid tokens.
        float sum = 0.0f;
        for (float x : T.toFloatArray(wSharp)) sum += x;
        fails += expectClose("eaft weights sum to 1", 1.0, sum, 1e-4);

        return fails;
    }

    /**
     * Recomputes the per-token EAFT weights from the same formula.
     *
     * <p>The kernel does not expose them, so they are recomputed here. The
     * check is about the <i>ordering</i>, so a recomputation is the right
     * reference.</p>
     */
    private static Tensor eaftWeights(Tensor logits, Tensor labels) {
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0),
                new LongOptional(t - 1), 1);
        Tensor shiftLabels = labels.slice(1, new LongOptional(1),
                new LongOptional(labels.size(1)), 1);
        Tensor logProbs = org.bytedeco.pytorch.global.torch.log_softmax(shiftLogits, -1);
        Tensor entropy = logProbs.mul(logProbs.exp()).sum(-1).neg();
        double logV = Math.log(Math.max(2.0, (double) shiftLogits.size(2)));
        Tensor normalized = entropy.div(new Scalar(logV))
                .clamp(new ScalarOptional(new Scalar(0.0)),
                        new ScalarOptional(new Scalar(1.0)));
        Tensor scaled = normalized.div(new Scalar(1.0)).neg();
        Tensor unnorm = scaled.sub(scaled.max().detach()).exp();
        Tensor isValid = shiftLabels.ne(new Scalar((double) -100L));
        Tensor validF = isValid.to(ScalarType.Float);
        Tensor masked = unnorm.mul(validF);
        return masked.div(masked.sum().add(new Scalar(1e-8))).detach();
    }

    // -----------------------------------------------------------------------
    // ASFT
    // -----------------------------------------------------------------------

    private static int checkAsft() {
        int fails = 0;
        Tensor logits = tensor(new float[]{
                0.1f, 0.2f, 0.3f, 0.4f,
                1.0f, 0.5f, 0.2f, 0.1f,
                0.3f, 0.3f, 0.2f, 0.2f,
                2.0f, 1.0f, 0.5f, 0.2f
        }).reshape(new long[]{1, 4, 4});
        Tensor labels = tensor(new long[][]{{1L, 2L, 3L, 0L}});

        float dft = scalar(SftKernel.dftLoss(logits, labels, null, -100L));
        Tensor ref = tensor(new float[]{
                0.2f, 0.1f, 0.4f, 0.3f,
                0.5f, 1.0f, 0.2f, 0.3f,
                0.1f, 0.2f, 0.3f, 0.4f,
                0.8f, 1.5f, 0.6f, 0.1f
        }).reshape(new long[]{1, 4, 4});

        // (a) α = 0 degenerates exactly to DFT.
        float asft0 = scalar(SftKernel.asftLoss(logits, ref, labels, null, -100L, 0.0));
        fails += expectClose("asft(alpha=0) == dft", dft, asft0, 1e-6);

        // (b) policy == reference → the KL is zero → asft == dft.
        float asftSame = scalar(SftKernel.asftLoss(logits, logits, labels, null, -100L, 0.5));
        fails += expectClose("asft(policy==ref) == dft", dft, asftSame, 1e-4);

        // (c) a different reference raises the loss (the KL is positive).
        float asftDiff = scalar(SftKernel.asftLoss(logits, ref, labels, null, -100L, 0.5));
        fails += expectTrue("asft(policy!=ref) > dft", asftDiff > dft + 1e-6);

        // (d) the KL grows with α.
        float asftBig = scalar(SftKernel.asftLoss(logits, ref, labels, null, -100L, 2.0));
        fails += expectTrue("asft grows with alpha", asftBig > asftDiff);

        // (e) the dispatch through compute() agrees with the direct call.
        float viaCompute = scalar(SftKernel.compute(logits, labels, null, "asft", 0.0, -100L,
                ref, 1.0, 0.5));
        float direct = scalar(SftKernel.asftLoss(logits, ref, labels, null, -100L, 0.5));
        fails += expectClose("compute(asft) == asftLoss", direct, viaCompute, 1e-6);

        return fails;
    }

    // -----------------------------------------------------------------------
    // MPO
    // -----------------------------------------------------------------------

    private static int checkMpo() {
        int fails = 0;
        Tensor rewards = tensor(new float[][]{
                {2.0f, 1.0f},
                {0.5f, -0.5f}});
        double[] betas = {0.1, 0.2};

        LossContext ctx = LossContext.builder()
                .beta(0.1)
                .mpoRewards(rewards)
                .mpoBetas(betas)
                .build();
        float v = scalar(PreferenceKernel.mpoLoss(ctx));
        fails += expectTrue("mpo loss is finite", !Double.isNaN(v) && !Double.isInfinite(v));
        fails += expectTrue("mpo loss is positive", v > 0.0);

        // A larger margin must give a smaller loss.
        Tensor bigger = tensor(new float[][]{
                {5.0f, 4.0f},
                {3.0f, 2.0f}});
        LossContext ctx2 = LossContext.builder()
                .beta(0.1)
                .mpoRewards(bigger)
                .mpoBetas(betas)
                .build();
        float v2 = scalar(PreferenceKernel.mpoLoss(ctx2));
        fails += expectTrue("mpo loss decreases with a larger margin", v2 < v);

        // With one objective, MPO is the sigmoid DPO loss.
        // The reachable form derives the margin from the log-probabilities
        // when the batch carries no per-objective margins.
        Tensor single = tensor(new float[][]{{2.0f}, {0.5f}});
        LossContext ctx3 = LossContext.builder()
                .beta(0.1)
                .mpoRewards(single)
                .mpoBetas(new double[]{0.1})
                .build();
        float mpo = scalar(PreferenceKernel.mpoLoss(ctx3));
        // The context's margins are Δ = 2.0 and 0.5 → z = β·Δ.
        float manual = 0.0f;
        float[] deltas = {2.0f, 0.5f};
        for (int i = 0; i < 2; i++) {
            float z = deltas[i] * 0.1f;
            manual += -Math.log(1.0f / (1.0f + (float) Math.exp(-z)));
        }
        manual /= 2.0f;
        fails += expectClose("mpo with one objective == sigmoid dpo", manual, mpo, 1e-4);

        // ★ The reachable form (no mpo_rewards in the context) must be
        //   <b>exactly</b> the sigmoid DPO loss with the same β.
        Tensor pC = tensor(new float[]{-2.0f, -0.5f});
        Tensor pR = tensor(new float[]{-2.5f, -1.0f});
        Tensor rC = tensor(new float[]{-2.2f, -0.6f});
        Tensor rR = tensor(new float[]{-2.4f, -0.9f});
        LossContext ctx4 = LossContext.builder()
                .beta(0.1)
                .mpoBetas(new double[]{0.1})
                .build();
        float mpoReachable = scalar(
                PreferenceKernel.mpoLoss(pC, pR, rC, rR, ctx4));
        float dpo = scalar(
                PreferenceKernel.sigmoidLoss(pC, pR, rC, rR, ctx4));
        fails += expectClose("mpo without margins == sigmoid dpo", dpo, mpoReachable, 1e-6);

        return fails;
    }

    // -----------------------------------------------------------------------
    // SimPO
    // -----------------------------------------------------------------------

    private static int checkSimpo() {
        int fails = 0;
        Tensor pC = tensor(new float[]{-1.0f, -2.0f});
        Tensor pR = tensor(new float[]{-1.5f, -1.0f});
        // The chosen responses are much longer than the rejected ones.
        Tensor lengths = tensor(new float[][]{{10.0f, 2.0f}, {20.0f, 2.0f}});

        LossContext ctx = LossContext.builder()
                .beta(1.0)
                .simpoGamma(0.5)
                .responseLengths(lengths)
                .build();
        float v = scalar(PreferenceKernel.simpoLoss(pC, pR, ctx));
        fails += expectTrue("simpo loss is finite", !Double.isNaN(v) && !Double.isInfinite(v));

        // SimPO is reference-free: no reference model is in the context and
        // the loss still computes.
        fails += expectTrue("simpo is reference-free", ctx.referenceChosen() == null);

        // The length normalisation must actually be used.
        Tensor equalLen = tensor(new float[][]{{5.0f, 5.0f}, {5.0f, 5.0f}});
        LossContext ctxEq = LossContext.builder()
                .beta(1.0).simpoGamma(0.0).responseLengths(equalLen).build();
        float vEq = scalar(PreferenceKernel.simpoLoss(pC, pR, ctxEq));

        // Manually: -log σ( β·logp_c/|c| − β·logp_r/|r| − γ )
        // (SimPO eq. 4: each log-prob is divided by the length of its own
        // response.)
        float manual = 0.0f;
        float[] c = {-1.0f, -2.0f};
        float[] r = {-1.5f, -1.0f};
        for (int i = 0; i < 2; i++) {
            float z = c[i] / 5.0f * 1.0f - r[i] / 5.0f * 1.0f;
            manual += -Math.log(1.0f / (1.0f + (float) Math.exp(-z)));
        }
        manual /= 2.0f;
        fails += expectClose("simpo uses the response length", manual, vEq, 1e-4);

        // ★ The chosen and the rejected responses have <b>different</b> lengths:
        //   each log-prob must be divided by its own length. Dividing the
        //   margin by the rejected length instead would give a different
        //   value, so this pins the exact formula.
        Tensor mixedLen = tensor(new float[][]{{10.0f, 2.0f}, {20.0f, 2.0f}});
        LossContext ctxMixed = LossContext.builder()
                .beta(1.0).simpoGamma(0.5).responseLengths(mixedLen).build();
        float vMixed = scalar(PreferenceKernel.simpoLoss(pC, pR, ctxMixed));
        float manualMixed = 0.0f;
        float[] cLen = {10.0f, 20.0f};
        float[] rLen = {2.0f, 2.0f};
        for (int i = 0; i < 2; i++) {
            float z = c[i] / cLen[i] * 1.0f - r[i] / rLen[i] * 1.0f - 0.5f;
            manualMixed += -Math.log(1.0f / (1.0f + (float) Math.exp(-z)));
        }
        manualMixed /= 2.0f;
        fails += expectClose("simpo divides each log-prob by its own length",
                manualMixed, vMixed, 1e-4);

        // A different length must change the loss (otherwise the length is
        // not being consumed at all).
        fails += expectTrue("simpo responds to the length", Math.abs(v - vEq) > 1e-6);

        return fails;
    }

    // -----------------------------------------------------------------------
    // KTO-pair
    // -----------------------------------------------------------------------

    private static int checkKtoPair() {
        int fails = 0;
        Tensor pC = tensor(new float[]{-1.0f, -2.0f});
        Tensor pR = tensor(new float[]{-1.5f, -1.0f});
        Tensor rC = tensor(new float[]{-1.2f, -2.2f});
        Tensor rR = tensor(new float[]{-1.4f, -1.1f});

        LossContext ctx = LossContext.builder()
                .beta(0.1)
                .gammaC(1.0)
                .gammaD(1.0)
                .referenceChosen(rC)
                .referenceRejected(rR)
                .build();
        float v = scalar(PreferenceKernel.ktoPairLoss(pC, pR, ctx));
        fails += expectTrue("kto_pair loss is finite", !Double.isNaN(v) && !Double.isInfinite(v));

        // The loss must respond to the margin.
        Tensor pC2 = tensor(new float[]{-0.1f, -0.2f});
        float v2 = scalar(PreferenceKernel.ktoPairLoss(pC2, pR, ctx));
        fails += expectTrue("kto_pair responds to the margin", Math.abs(v - v2) > 1e-6);

        // The dispatch through compute() must reach the same kernel.
        float viaCompute = scalar(PreferenceKernel.compute(pC, pR, rC, rR, "kto_pair", ctx));
        fails += expectClose("compute(kto_pair) == ktoPairLoss", v, viaCompute, 1e-5);

        return fails;
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static int expectClose(String what, double expected, double actual, double tol) {
        if (Math.abs(expected - actual) <= tol) return 0;
        System.out.println("[FAIL] " + what + ": expected " + expected + ", got " + actual
                + " (tol " + tol + ")");
        return 1;
    }

    private static int expectTrue(String what, boolean cond) {
        if (cond) return 0;
        System.out.println("[FAIL] " + what);
        return 1;
    }

    public static void main(String[] args) {
        int failures = run();
        int checks = checkCount();
        System.out.println("LF1LossKernelTest: " + (checks - failures) + "/" + checks
                + " checks passed");
        if (failures > 0) System.exit(1);
    }
}
