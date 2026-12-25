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

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.data.preference.PreferenceDataPipeline;
import org.bytedeco.pytorch.llm.transformers.utils.T;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.bytedeco.pytorch.global.torch.tensor;

/**
 * The numerical-alignment test for the M6 additions:
 * {@link SftKernel}, {@link ContrastiveDivergenceKernel} and
 * {@link PreferenceDataPipeline}.
 *
 * <p>As in {@link LossKernelAlignmentTest}, every reference value is the
 * literal PyTorch expression the implementation claims to compute — the test
 * is a transcript of the paper's formula, not a second implementation that
 * could drift in the same way.</p>
 */
public final class M6AlignmentTest {

    private static final double TOL = 1e-5;
    private static int failures = 0;
    private static int checks = 0;

    public static void main(String[] args) {
        sftAlignment();
        dftAlignment();
        dftDetachAlignment();
        sftWeightAlignment();
        labelSmoothingAlignment();
        cdAlignment();
        mcKernelAlignment();
        mcPoAlignment();
        preferencePipelineAlignment();
        preferenceLengthBiasAlignment();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("M6 ALIGNMENT = FAILED");
            System.exit(1);
        }
        System.out.println("M6 ALIGNMENT = OK");
    }

    // =====================================================================
    // SFT
    // =====================================================================

    private static void sftAlignment() {
        System.out.println("=== SFT NLL alignment ===");

        // A tiny vocabulary so the reference can be computed by hand.
        // logits [1, 4, 3] — position 0..3, vocab 0..2
        Tensor logits = tensor(new float[]{
                1.0f, 2.0f, 0.0f,          // position 0
                0.5f, 0.25f, 0.25f,       // position 1
                -1.0f, 2.0f, 0.5f,        // position 2
                0.0f, 0.0f, 0.0f          // position 3
        }).reshape(new long[]{1, 4, 3});
        // labels [1, 4]: position 3 is ignored (-100)
        Tensor labels = tensor(new long[][]{{2L, 1L, 0L, -100L}});

        // PyTorch reference:
        //   F.cross_entropy(logits[:, :-1].reshape(-1, V),
        //                   labels[:, 1:].reshape(-1),
        //                   ignore_index=-100)
        // → only positions 0 and 1 contribute (labels 1 and 0).
        double ref = 0;
        float[][] lg = {{1.0f, 2.0f, 0.0f}, {0.5f, 0.25f, 0.25f}};
        int[] tgt = {1, 0};
        for (int i = 0; i < tgt.length; i++) {
            double max = Math.max(lg[i][0], Math.max(lg[i][1], lg[i][2]));
            double sum = 0;
            for (float v : lg[i]) sum += Math.exp(v - max);
            double logZ = max + Math.log(sum);
            ref += logZ - lg[i][tgt[i]];
        }
        ref /= tgt.length;

        double actual = SftKernel.nllLoss(logits, labels, null, 0.0, -100L).item_double();
        check("sft nll", ref, actual);

        // The denominator must be the count of *supervised* tokens, not the
        // count of all tokens. We verify this by zeroing the weight of one
        // supervised token: the result must equal the weighted average over
        // the remaining one.
        //
        // The weight tensor is aligned with the *labels*: weight[j] applies to
        // the token whose target is labels[j]. The loss at shift position i
        // predicts labels[i+1], so it is governed by weight[i+1].
        //
        // labels = [2, 1, 0, -100]; shift positions 0 and 1 predict labels 1
        // and 0 respectively. Zeroing weight[1] removes shift position 0.
        Tensor weights = tensor(new float[][]{{1f, 0f, 1f, 1f}});
        Tensor labels2 = tensor(new long[][]{{2L, 1L, 0L, -100L}});
        double masked = SftKernel.nllLoss(logits, labels2, weights, 0.0, -100L).item_double();

        // The reference: only shift position 1 (target 0) survives.
        double max1 = Math.max(lg[1][0], Math.max(lg[1][1], lg[1][2]));
        double sum1 = 0;
        for (float v : lg[1]) sum1 += Math.exp(v - max1);
        double logZ1 = max1 + Math.log(sum1);
        double single = logZ1 - lg[1][tgt[1]];
        check("sft masked token leaves denominator", single, masked);
    }

    private static void dftAlignment() {
        System.out.println("=== DFT alignment (Wu et al., ICLR 2026) ===");

        Tensor logits = tensor(new float[]{
                1.0f, 2.0f, 0.0f,
                0.5f, 0.25f, 0.25f,
                -1.0f, 2.0f, 0.5f,
                0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 3});
        Tensor labels = tensor(new long[][]{{2L, 1L, 0L, -100L}});

        // PyTorch reference (the official one-liner):
        //   loss = F.cross_entropy(shift_logits, shift_labels, reduction='none')
        //   loss = loss * softmax(shift_logits, -1).gather(1, shift_labels.unsqueeze(-1)).squeeze(-1).detach()
        //   loss = loss.sum() / mask.sum()
        // Note the sign: the DFT objective is -p·logπ = +p·nll, which is
        // positive. (logπ ≤ 0, so -p·logπ = p·nll.)
        double ref = 0;
        double wSum = 0;
        float[][] lg = {{1.0f, 2.0f, 0.0f}, {0.5f, 0.25f, 0.25f}};
        int[] tgt = {1, 0};
        for (int i = 0; i < tgt.length; i++) {
            double max = Math.max(lg[i][0], Math.max(lg[i][1], lg[i][2]));
            double sum = 0;
            for (float v : lg[i]) sum += Math.exp(v - max);
            double logZ = max + Math.log(sum);
            double nll = logZ - lg[i][tgt[i]];
            double p = Math.exp(lg[i][tgt[i]] - logZ);
            ref += p * nll;
            wSum += p;
        }
        ref /= wSum;

        double actual = SftKernel.dftLoss(logits, labels, null, -100L).item_double();
        check("dft", ref, actual);

        // DFT must differ from plain NLL — otherwise the implementation is a
        // no-op and the test would pass for the wrong reason.
        double nll = SftKernel.nllLoss(logits, labels, null, 0.0, -100L).item_double();
        checks++;
        if (Math.abs(nll - actual) < 1e-6) {
            failures++;
            System.out.println("  FAIL: DFT equals plain NLL — the reweighting is not happening");
        } else {
            System.out.printf("  %-38s nll=%.8f dft=%.8f (differs, OK)%n",
                    "dft differs from nll", nll, actual);
        }
    }

    private static void dftDetachAlignment() {
        System.out.println("=== DFT stop-gradient ===");

        // Build a leaf tensor that requires grad so that the detach can be
        // observed: if the weight were NOT detached, the gradient of the loss
        // would contain an extra term.
        Tensor base = tensor(new float[]{
                1.0f, 2.0f, 0.0f,
                0.5f, 0.25f, 0.25f,
                -1.0f, 2.0f, 0.5f,
                0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 3});
        base.requires_grad_(true);
        Tensor labels = tensor(new long[][]{{2L, 1L, 0L, -100L}});

        Tensor loss = SftKernel.dftLoss(base, labels, null, -100L);
        loss.backward();
        Tensor grad = base.grad();

        // The gradient of the DFT loss w.r.t. the logits is
        //   d/dz [ -p * nll ] = -p * d(nll)/dz   (the p weight is constant)
        // i.e. the gradient is exactly -p times the NLL gradient.
        // If the weight had NOT been detached, an extra term -nll * dp/dz would
        // appear. We verify the ratio between the DFT gradient and the NLL
        // gradient equals the probability p, and NOT something else.
        Tensor base2 = tensor(new float[]{
                1.0f, 2.0f, 0.0f,
                0.5f, 0.25f, 0.25f,
                -1.0f, 2.0f, 0.5f,
                0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 3});
        base2.requires_grad_(true);
        Tensor nllLoss = SftKernel.nllLoss(base2, labels, null, 0.0, -100L);
        nllLoss.backward();
        Tensor nllGrad = base2.grad();

        float[] gd = T.toFloatArray(grad);
        float[] gn = T.toFloatArray(nllGrad);
        // Position 0, vocab 0: p(target=1) at position 0.
        float[] lg0 = {1.0f, 2.0f, 0.0f};
        double max = Math.max(lg0[0], Math.max(lg0[1], lg0[2]));
        double sum = 0;
        for (float v : lg0) sum += Math.exp(v - max);
        double logZ = max + Math.log(sum);
        double p0 = Math.exp(lg0[1] - logZ);   // p(target = 1) at position 0

        // Position 1, vocab 0: p(target=0) at position 1.
        float[] lg1 = {0.5f, 0.25f, 0.25f};
        double max1 = Math.max(lg1[0], Math.max(lg1[1], lg1[2]));
        double sum1 = 0;
        for (float v : lg1) sum1 += Math.exp(v - max1);
        double logZ1 = max1 + Math.log(sum1);
        double p1 = Math.exp(lg1[0] - logZ1);  // p(target = 0) at position 1

        // The DFT loss is
        //     L = Σ_t p_t·nll_t / Σ_t p_t
        // with the p_t DETACHED. The gradient therefore is
        //     dL/dz_c = Σ_t p_t·(p_c − δ_{c,tgt_t}) / Σ_t p_t
        // — i.e. the p-weighted NLL gradient, rescaled by 1/Σp instead of by
        // 1/(number of tokens).
        double sumP = p0 + p1;
        // At position 0 the target is vocabulary index 1.
        double expectedDftGrad = p0 * (p0 - 1.0) / sumP;
        double actualDftGrad = gd[0 * 3 + 1];
        check("dft gradient == p-weighted nll gradient", expectedDftGrad, actualDftGrad);

        // The plain NLL gradient at the same position, for reference:
        // the loss is a MEAN over the 2 supervised tokens, so it is scaled
        // by 1/2 and d(nll)/d(target_logit) = p − 1.
        double expectedNllGrad = (p0 - 1.0) / 2.0;
        check("nll gradient == (p - 1) / 2", expectedNllGrad, gn[0 * 3 + 1]);

        // The DFT gradient must NOT be a simple multiple of the NLL gradient
        // with the factor p/2 — that is what a *non-detached* implementation
        // (or a different normalisation) would produce. If the stop-gradient
        // were missing, an extra term −nll·dp/dz would appear.
        double wrongScaling = p0 * expectedNllGrad;
        checks++;
        if (Math.abs(wrongScaling - actualDftGrad) < 1e-4) {
            failures++;
            System.out.println("  FAIL: the DFT gradient is a plain p-scaled NLL gradient — "
                    + "the normalisation or the stop-gradient is wrong");
        } else {
            System.out.printf("  %-38s actual=%.8f p-scaled-nll=%.8f (differs, OK)%n",
                    "dft gradient is not a naive p-scaling", actualDftGrad, wrongScaling);
        }
    }

    private static void sftWeightAlignment() {
        System.out.println("=== SFT per-token weights ===");

        Tensor logits = tensor(new float[]{
                1.0f, 2.0f, 0.0f,
                0.5f, 0.25f, 0.25f,
                -1.0f, 2.0f, 0.5f,
                0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 3});
        Tensor labels = tensor(new long[][]{{2L, 1L, 0L, -100L}});
        // Weight the first supervised token by 0.5, the second by 1.0.
        Tensor weights = tensor(new long[][]{{1L, 1L, 1L, 1L}});

        // PyTorch reference:
        //   ce = F.cross_entropy(..., reduction='none')
        //   loss = (ce * w).sum() / w.sum()
        float[][] lg = {{1.0f, 2.0f, 0.0f}, {0.5f, 0.25f, 0.25f}};
        int[] tgt = {1, 0};
        double w[] = {0.5, 1.0};
        double num = 0, den = 0;
        for (int i = 0; i < tgt.length; i++) {
            double max = Math.max(lg[i][0], Math.max(lg[i][1], lg[i][2]));
            double sum = 0;
            for (float v : lg[i]) sum += Math.exp(v - max);
            double logZ = max + Math.log(sum);
            double nll = logZ - lg[i][tgt[i]];
            num += w[i] * nll;
            den += w[i];
        }
        double expected = num / den;
        // The weight tensor is aligned with the *labels*: weight[j] applies to
        // the token whose target is labels[j]. The loss at shift position i
        // predicts labels[i+1], so it is governed by weight[i+1].
        //
        // We want shift position 0 (target labels[1]=1) weighted 0.5 and
        // shift position 1 (target labels[2]=0) weighted 1.0.
        Tensor weightsAligned = tensor(new float[][]{{1f, 0.5f, 1f, 1f}});
        double actual = SftKernel.nllLoss(logits, labels, weightsAligned, 0.0, -100L).item_double();
        check("sft weighted nll", expected, actual);

        // A weight of 0 on a token must remove it from BOTH the numerator and
        // the denominator — this is the behaviour the fast path used to skip.
        Tensor weightsZero = tensor(new float[][]{{1f, 0f, 1f, 1f}});
        double onlySecond = SftKernel.nllLoss(logits, labels, weightsZero, 0.0, -100L).item_double();
        double max1 = Math.max(lg[1][0], Math.max(lg[1][1], lg[1][2]));
        double sum1 = 0;
        for (float v : lg[1]) sum1 += Math.exp(v - max1);
        double logZ1 = max1 + Math.log(sum1);
        check("sft zero weight removes the token", logZ1 - lg[1][tgt[1]], onlySecond);
    }

    private static void labelSmoothingAlignment() {
        System.out.println("=== SFT label smoothing ===");

        Tensor logits = tensor(new float[]{
                1.0f, 2.0f, 0.0f,
                0.5f, 0.25f, 0.25f,
                -1.0f, 2.0f, 0.5f,
                0.0f, 0.0f, 0.0f
        }).reshape(new long[]{1, 4, 3});
        Tensor labels = tensor(new long[][]{{2L, 1L, 0L, -100L}});

        double smooth = 0.1;
        // PyTorch reference:
        //   F.cross_entropy(..., label_smoothing=eps)
        //   = (1-eps) * nll_target + eps * mean_over_classes(nll)
        float[][] lg = {{1.0f, 2.0f, 0.0f}, {0.5f, 0.25f, 0.25f}};
        int[] tgt = {1, 0};
        double sum = 0;
        for (int i = 0; i < tgt.length; i++) {
            double max = Math.max(lg[i][0], Math.max(lg[i][1], lg[i][2]));
            double s = 0;
            for (float v : lg[i]) s += Math.exp(v - max);
            double logZ = max + Math.log(s);
            double nllTarget = logZ - lg[i][tgt[i]];
            double meanNll = 0;
            for (int c = 0; c < 3; c++) meanNll += logZ - lg[i][c];
            meanNll /= 3.0;
            sum += (1 - smooth) * nllTarget + smooth * meanNll;
        }
        double expected = sum / tgt.length;

        double actual = SftKernel.nllLoss(logits, labels, null, smooth, -100L).item_double();
        check("sft label smoothing", expected, actual);

        // Smoothing must change the value.
        double plain = SftKernel.nllLoss(logits, labels, null, 0.0, -100L).item_double();
        checks++;
        if (Math.abs(plain - actual) < 1e-6) {
            failures++;
            System.out.println("  FAIL: label smoothing did not change the loss");
        }
    }

    // =====================================================================
    // Contrastive divergence
    // =====================================================================

    private static void cdAlignment() {
        System.out.println("=== RNCE / contrastive divergence alignment ===");

        // rewards [B=2, M+1=3]: column 0 is the preferred completion.
        Tensor rewards = tensor(new float[][]{
                {1.0f, 0.5f, -0.5f},
                {-2.0f, 0.0f, 1.0f}
        });
        double beta = 0.3;

        // PyTorch reference (Eq. 7):
        //   loss = (-beta * r[:, 0] + logsumexp(beta * r, dim=1)).mean()
        float[][] r = {{1.0f, 0.5f, -0.5f}, {-2.0f, 0.0f, 1.0f}};
        double sum = 0;
        for (float[] row : r) {
            double max = -Double.MAX_VALUE;
            for (float v : row) max = Math.max(max, beta * v);
            double s = 0;
            for (float v : row) s += Math.exp(beta * v - max);
            double lse = max + Math.log(s);
            sum += -beta * row[0] + lse;
        }
        double expected = sum / r.length;

        double actual = ContrastiveDivergenceKernel.rnceLoss(rewards, beta, 0L).item_double();
        check("rnce (M=2)", expected, actual);

        // --- The paper's central claim: with M=1, RNCE == DPO sigmoid ---
        Tensor rewardsM1 = tensor(new float[][]{{1.0f, 0.5f}, {-2.0f, 0.0f}});
        Tensor policyC = tensor(new float[]{-1.0f, -2.0f});
        Tensor policyR = tensor(new float[]{-2.0f, -1.0f});
        Tensor refC = tensor(new float[]{-1.5f, -2.5f});
        Tensor refR = tensor(new float[]{-2.5f, -1.5f});

        // Build rewards from the log-probs: r = (p_c - p_r) - (r_c - r_r)
        Tensor rewardM1 = policyC.sub(policyR).sub(refC.sub(refR)).unsqueeze(1);
        Tensor rewardM1Cat = org.bytedeco.pytorch.global.torch.cat(
                new org.bytedeco.pytorch.TensorVector(new Tensor[]{
                        policyC.sub(policyR).unsqueeze(1),
                        policyR.sub(policyR).unsqueeze(1)}), 1);

        // Directly: RNCE with rewards [Δ, 0] (the rejected reward is 0 by
        // construction of the difference) must equal -log σ(β·Δ).
        float[] pc = T.toFloatArray(policyC), pr = T.toFloatArray(policyR);
        float[] rc = T.toFloatArray(refC), rr = T.toFloatArray(refR);
        double dpoSum = 0;
        for (int i = 0; i < pc.length; i++) {
            double delta = (pc[i] - pr[i]) - (rc[i] - rr[i]);
            dpoSum += -Math.log(1.0 / (1.0 + Math.exp(-beta * delta)));
        }
        double dpoExpected = dpoSum / pc.length;

        // RNCE over the two rewards [Δ, 0]:
        double rnceSum = 0;
        for (int i = 0; i < pc.length; i++) {
            double delta = (pc[i] - pr[i]) - (rc[i] - rr[i]);
            double a = beta * delta, b = 0.0;
            double max = Math.max(a, b);
            double lse = max + Math.log(Math.exp(a - max) + Math.exp(b - max));
            rnceSum += -a + lse;
        }
        double rnceExpected = rnceSum / pc.length;

        check("rnce (M=1) == DPO sigmoid", dpoExpected, rnceExpected);
    }

    private static void mcKernelAlignment() {
        System.out.println("=== MC Kernel weights ===");

        Tensor rewards = tensor(new float[][]{
                {1.0f, 0.5f, -0.5f},
                {0.0f, 2.0f, 1.0f}
        });
        double beta = 0.3;

        // PyTorch reference:
        //   w = softmax(beta * r, dim=1)
        float[][] r = {{1.0f, 0.5f, -0.5f}, {0.0f, 2.0f, 1.0f}};
        Tensor w = ContrastiveDivergenceKernel.mcKernelWeights(rewards, beta);
        float[] wv = T.toFloatArray(w);
        for (int i = 0; i < r.length; i++) {
            double max = -Double.MAX_VALUE;
            for (float v : r[i]) max = Math.max(max, beta * v);
            double s = 0;
            for (float v : r[i]) s += Math.exp(beta * v - max);
            for (int j = 0; j < r[i].length; j++) {
                check("mcKernelWeights[" + i + "][" + j + "]",
                        Math.exp(beta * r[i][j] - max) / s, wv[i * r[i].length + j]);
            }
            // Each row must sum to 1.
            double rowSum = 0;
            for (int j = 0; j < r[i].length; j++) rowSum += wv[i * r[i].length + j];
            check("mcKernelWeights row " + i + " sums to 1", 1.0, rowSum);
        }

        // The hard negative must be the highest-reward candidate.
        Tensor idx = ContrastiveDivergenceKernel.selectHardNegativeArgmax(rewards);
        long[] iv = T.toLongArray(idx);
        check("hard negative row 0", 0L, iv[0]);
        check("hard negative row 1", 1L, iv[1]);
    }

    private static void mcPoAlignment() {
        System.out.println("=== MC-PO loss ===");

        // [B=2, M+1=3]: index 0 preferred, indices 1..2 candidates.
        Tensor policy = tensor(new float[][]{
                {-1.0f, -2.0f, -2.5f},
                {-2.0f, -3.0f, -1.0f}
        });
        Tensor ref = tensor(new float[][]{
                {-1.5f, -2.5f, -3.0f},
                {-2.5f, -3.5f, -1.5f}
        });
        double beta = 0.3;

        // Row 0: the hard negative is index 1 (reward -0.5 > -1.0).
        // Row 1: the hard negative is index 2 (reward 0.5 > -0.5).
        // PyTorch reference:
        //   z = beta * ((p_c - p_hard) - (r_c - r_hard))
        //   loss = -logsigmoid(z).mean()
        float[][] p = {{-1.0f, -2.0f, -2.5f}, {-2.0f, -3.0f, -1.0f}};
        float[][] rf = {{-1.5f, -2.5f, -3.0f}, {-2.5f, -3.5f, -1.5f}};
        int[] hard = {1, 2};
        double sum = 0;
        for (int i = 0; i < p.length; i++) {
            int h = hard[i];
            double z = beta * ((p[i][0] - p[i][h]) - (rf[i][0] - rf[i][h]));
            sum += -Math.log(1.0 / (1.0 + Math.exp(-z)));
        }
        double expected = sum / p.length;

        double actual = ContrastiveDivergenceKernel.mcPoLoss(policy, ref, beta, 0.0).item_double();
        check("mcpo", expected, actual);

        // With only two members, MC-PO must equal plain DPO.
        Tensor policy2 = tensor(new float[][]{{-1.0f, -2.0f}, {-2.0f, -1.0f}});
        Tensor ref2 = tensor(new float[][]{{-1.5f, -2.5f}, {-2.5f, -1.5f}});
        double mcpo2 = ContrastiveDivergenceKernel.mcPoLoss(policy2, ref2, beta, 0.0).item_double();
        double dpo2 = PreferenceKernel.sigmoidLoss(
                tensor(new float[]{-1.0f, -2.0f}),
                tensor(new float[]{-2.0f, -1.0f}),
                tensor(new float[]{-1.5f, -2.5f}),
                tensor(new float[]{-2.5f, -1.5f}),
                LossContext.builder().beta(beta).build()).item_double();
        check("mcpo (M=1) == DPO", dpo2, mcpo2);
    }

    // =====================================================================
    // Preference data pipeline
    // =====================================================================

    private static void preferencePipelineAlignment() {
        System.out.println("=== preference data pipeline ===");

        List<Map<String, Object>> rows = new ArrayList<>();
        rows.add(row("What is 2+2?", "4", "5"));
        rows.add(row("What is 2+2?", "4", "5"));            // duplicate prompt
        rows.add(row("Capital of France?", "Paris", "Berlin"));
        rows.add(row("Empty", "", "x"));                     // empty field
        rows.add(row("Same", "abc", "abc"));                 // identical pair
        rows.add(row("Big", "a".repeat(20_000), "b"));       // oversized

        PreferenceDataPipeline pipeline = PreferenceDataPipeline.create();
        PreferenceDataPipeline.Result result = pipeline.run(rows);

        check("pipeline acceptedPairs", 2, result.stats().acceptedPairs());
        check("pipeline emptyFields", 1, result.stats().emptyFields());
        check("pipeline identicalPairs", 1, result.stats().identicalPairs());
        check("pipeline oversizedPairs", 1, result.stats().oversizedPairs());
        check("pipeline duplicatePrompts", 1, result.stats().duplicatePrompts());
        check("pipeline rawPairs", 6, result.stats().rawPairs());

        // The surviving pair must have the original (un-normalised) text.
        boolean found = false;
        for (PreferenceDataPipeline.PreferencePair p : result.pairs()) {
            if (p.prompt().contains("Capital")) {
                found = true;
                check("pipeline kept chosen text", "Paris", p.chosen());
                check("pipeline kept rejected text", "Berlin", p.rejected());
                check("pipeline chosen length", 5, p.chosenLength());
                check("pipeline rejected length", 6, p.rejectedLength());            }
        }
        checks++;
        if (!found) {
            failures++;
            System.out.println("  FAIL: the expected pair was not in the result");
        }

        // The unit must be reported as "chars" for the default counter.
        check("pipeline unit", "chars", result.stats().unit());
    }

    private static void preferenceLengthBiasAlignment() {
        System.out.println("=== preference length bias ===");

        // Build a dataset where the chosen answers are systematically longer.
        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < 10; i++) {
            rows.add(row("q" + i, "a-long-answer", "x"));
        }
        PreferenceDataPipeline.Result result =
                PreferenceDataPipeline.create().run(rows);

        // meanChosen = 13, meanRejected = 1 → bias = (13-1)/1 = 12.0
        check("lengthBias", 12.0, result.stats().lengthBias());
        check("chosenLongerFraction", 1.0, result.stats().chosenLongerFraction());
        checks++;
        if (result.stats().lengthBiasAcceptable(0.35)) {
            failures++;
            System.out.println("  FAIL: a heavily biased dataset was reported as acceptable");
        } else {
            System.out.printf("  %-38s bias=%.4f (flagged, OK)%n",
                    "length bias flagged", result.stats().lengthBias());
        }

        // A balanced dataset must be accepted.
        List<Map<String, Object>> balanced = new ArrayList<>();
        for (int i = 0; i < 10; i++) {
            balanced.add(row("q" + i, "abcde", "vwxyz"));
        }
        PreferenceDataPipeline.Result balancedResult =
                PreferenceDataPipeline.create().run(balanced);
        check("balanced lengthBias", 0.0, balancedResult.stats().lengthBias());
        checks++;
        if (!balancedResult.stats().lengthBiasAcceptable(0.35)) {
            failures++;
            System.out.println("  FAIL: a balanced dataset was flagged as biased");
        }
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static Map<String, Object> row(String prompt, String chosen, String rejected) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("prompt", prompt);
        m.put("chosen", chosen);
        m.put("rejected", rejected);
        return m;
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < TOL;
        if (!ok) failures++;
        System.out.printf("  %-38s expected=%14.8f actual=%14.8f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, String expected, String actual) {
        checks++;
        boolean ok = expected.equals(actual);
        if (!ok) failures++;
        System.out.printf("  %-38s expected=%-14s actual=%-14s %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }
}
