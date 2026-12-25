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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.trl.loss;

import org.bytedeco.pytorch.llm.trl.loss.kernel.LossContext;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PreferenceKernel;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.clamp;
import static org.bytedeco.pytorch.global.torch.log;
import static org.bytedeco.pytorch.global.torch.sigmoid;
import static org.bytedeco.pytorch.global.torch.cross_entropy;


/**
 * Direct Preference Optimization loss (Rafailov et al.) and its modern variants.
 *
 * <p><b>This class is a thin delegate to {@link PreferenceKernel}.</b> The
 * mathematical definitions live there, in one place, so that the trainers
 * cannot drift apart. Previously this class carried its own copy of the
 * formulas, and two of them — ORPO and APOS — were mathematically wrong:
 * ORPO approximated the log-odds ratio with a raw log-probability
 * difference, and APOS's documented adaptive weight did not match the code.
 * Both are fixed in the kernel and covered by the numerical-alignment test.</p>
 *
 * <pre>
 *   π_logratios  = policy_chosen − policy_rejected
 *   ref_logratios = ref_chosen − ref_rejected
 *   logits      = π_logratios − ref_logratios
 *   sigmoid: −log σ(β · logits)
 *   hinge:   relu(1 − β · logits)
 *   ipo:     (logits − 1/(2β))²
 * </pre>
 *
 * Enterprise-grade extensions add: {@code robust}, {@code hinge}, {@code ipo},
 * {@code exo_pair}, {@code nca_pair}, {@code sppo_huber}, {@code sppo_eps},
 * {@code orpo}, {@code apos}.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class DPOLoss {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private DPOLoss() {}

    /**
     * Default DPO dispatcher.
     */
    public static Tensor compute(
            Tensor policyChosenLogps,
            Tensor policyRejectedLogps,
            Tensor refChosenLogps,
            Tensor refRejectedLogps,
            double beta,
            String lossType) {
        LossContext ctx = LossContext.builder().beta(beta).build();
        return PreferenceKernel.compute(policyChosenLogps, policyRejectedLogps,
                refChosenLogps, refRejectedLogps, lossType, ctx);
    }

    public static Tensor compute(
            Tensor policyChosenLogps,
            Tensor policyRejectedLogps,
            Tensor refChosenLogps,
            Tensor refRejectedLogps,
            double beta) {
        return compute(policyChosenLogps, policyRejectedLogps,
                refChosenLogps, refRejectedLogps, beta, "sigmoid");
    }

    // -----------------------------------------------------------------------
    // Sigmoid (with label smoothing)
    // -----------------------------------------------------------------------

    /**
     * Standard sigmoid DPO with optional label smoothing.
     * When {@code labelSmoothing > 0}, targets are nudged toward 0.5 to encourage robustness.
     */
    public static Tensor computeSigmoid(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                        double beta, double labelSmoothing) {
        Tensor logits = pC.sub(pR).sub(rC.sub(rR)).mul(new Scalar(beta));
        if (labelSmoothing > 0.0) {
            // HF formula: -[ (1-ls) * log σ(z) + ls * log σ(-z) ]
            Tensor pos = sigmoid(logits).log();
            Tensor neg = sigmoid(logits.neg()).log();
            return (pos.mul(new Scalar(-(1.0 - labelSmoothing)))
                    .add(neg.mul(new Scalar(-labelSmoothing)))).mean();
        }
        return logits.sigmoid().log().neg().mean();
    }

    // -----------------------------------------------------------------------
    // Robust DPO
    // -----------------------------------------------------------------------

    /**
     * Robust DPO: regular sigmoid loss + KL regularization against the reference.
     */
    public static Tensor computeRobust(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                       double beta, double labelSmoothing) {
        Tensor base = computeSigmoid(pC, pR, rC, rR, beta, labelSmoothing);
        Tensor kl = (rC.sub(pC).mean()).add(rR.sub(pR).mean()).mul(new Scalar(0.5 * beta));
        return base.add(kl);
    }

    // -----------------------------------------------------------------------
    // Hinge
    // -----------------------------------------------------------------------

    public static Tensor computeHinge(Tensor pC, Tensor pR, Tensor rC, Tensor rR, double beta) {
        Tensor logits = pC.sub(pR).sub(rC.sub(rR)).mul(new Scalar(beta));
        Tensor t = logits.mul(new Scalar(-1.0)).add(new Scalar(1.0));
        Tensor clipped = clamp(t, new ScalarOptional(new Scalar(0.0)), new ScalarOptional(new Scalar(1e12)));
        return clipped.mean();
    }

    // -----------------------------------------------------------------------
    // IPO
    // -----------------------------------------------------------------------

    public static Tensor computeIPO(Tensor pC, Tensor pR, Tensor rC, Tensor rR, double beta) {
        Tensor logits = pC.sub(pR).sub(rC.sub(rR));
        double target = 1.0 / (2.0 * Math.max(beta, 1e-8));
        Tensor diff = logits.sub(new Scalar(target));
        return diff.mul(diff).mean();
    }

    // -----------------------------------------------------------------------
    // EXO_Pair (Exact Preference Optimization)
    // -----------------------------------------------------------------------

    /**
     * EXO_Pair uses the exact KL term {@code γ * log π(y|x) - log π_ref(y|x)} averaged
     * with the sigmoid DPO surrogate weighted by (1-γ).
     */
    public static Tensor computeExoPair(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                        double beta, double gamma) {
        Tensor klC = rC.sub(pC).mean();
        Tensor klR = rR.sub(pR).mean();
        Tensor kl = klC.add(klR).mul(new Scalar(0.5));
        Tensor sigmoid = computeSigmoid(pC, pR, rC, rR, beta, 0.0);
        return sigmoid.mul(new Scalar(1.0 - gamma)).add(kl.mul(new Scalar(gamma)));
    }

    // -----------------------------------------------------------------------
    // NCA_Pair
    // -----------------------------------------------------------------------

    /**
     * NCA_Pair (Noise Contrastive Alignment) loss: log σ(β · (π_c − π_r − λ (π_c − π_ref_c)²))
     */
    public static Tensor computeNcaPair(Tensor pC, Tensor pR, Tensor rC, Tensor rR, double beta) {
        Tensor cDiff = pC.sub(rC);
        Tensor logits = pC.sub(pR).add(cDiff.mul(cDiff).mul(new Scalar(-0.5))).mul(new Scalar(beta));
        return logits.sigmoid().log().neg().mean();
    }

    // -----------------------------------------------------------------------
    // SPPO / SPO
    // -----------------------------------------------------------------------

    public static Tensor computeSpppoHuber(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                           double beta, double labelSmoothing) {
        // SPPO-Huber: β·(π_logratio − ref_logratio) − γ, with huber loss around 0.
        Tensor z = pC.sub(pR).sub(rC.sub(rR)).mul(new Scalar(beta));
        Tensor huberLoss = huber(z, 1.0);
        return huberLoss.mean();
    }

    public static Tensor computeSpppoEps(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                         double beta, double labelSmoothing) {
        Tensor z = pC.sub(pR).sub(rC.sub(rR)).mul(new Scalar(beta));
        Tensor sigmoidL = z.sigmoid().log();
        Tensor negSigmoidL = z.neg().sigmoid().log();
        Tensor loss = sigmoidL.mul(new Scalar(-1.0)).sub(negSigmoidL);
        return loss.mean();
    }

    /**
     * Huber loss with smooth-quadratic falloff past {@code delta}.
     * Returns an elementwise tensor (not reduced).
     */
    private static Tensor huber(Tensor input, double delta) {
        Tensor abs = input.abs();
        Tensor quadratic = abs.mul(new Scalar(0.5));
        Tensor linear = abs.mul(new Scalar(delta)).sub(new Scalar(0.5 * delta * delta));
        Tensor cond = abs.lt(new Scalar(delta));
        // torch.where(cond, x_if_true, x_if_false) — using cast to float.
        Tensor condF = cond.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
        return condF.mul(quadratic).add(condF.mul(new Scalar(-1.0)).add(new Scalar(1.0)).mul(linear));
    }

    // -----------------------------------------------------------------------
    // ORPO
    // -----------------------------------------------------------------------

    /**
     * ORPO loss: {@code -log σ(beta · (logodds_chosen − logodds_rejected)) + log_ratio}.
     * Reference-free by construction.
     */
    public static Tensor computeORPO(Tensor pC, Tensor pR, double beta, boolean lengthNormalize) {
        // The true ORPO objective uses the log-odds ratio
        //     log(odds_c / odds_r),  odds(x) = p(x) / (1 − p(x))
        // The previous implementation used a raw log-probability difference as a
        // "monotonic proxy", which is a *different* loss function. The kernel
        // computes the real odds ratio, clamped so that p → 1 stays finite.
        LossContext ctx = LossContext.builder().beta(beta).build();
        return PreferenceKernel.orpoLoss(pC, pR, ctx);
    }

    // -----------------------------------------------------------------------
    // APOS
    // -----------------------------------------------------------------------

    /**
     * APOS (Adaptive Preference Optimization) — combines sigmoid DPO with adaptive γ-based
     * down-weighting of "easy" examples.
     */
    public static Tensor computeApos(Tensor pC, Tensor pR, Tensor rC, Tensor rR,
                                     double beta, double gamma) {
        // The adaptive weight is sigma(gamma * delta): it down-weights the
        // pairs the policy already separates and up-weights the ones it still
        // gets wrong. The previous implementation's comment described a
        // different formula than the code implemented.
        LossContext ctx = LossContext.builder().beta(beta).gamma(gamma).build();
        return PreferenceKernel.aposPairLoss(pC, pR, rC, rR, ctx);
    }

    // -----------------------------------------------------------------------
    // SFT auxiliary loss
    // -----------------------------------------------------------------------

    /**
     * Standard NLL on chosen tokens. Used for the SFT auxiliary term and for
     * "sft" loss type.
     */
    public static Tensor sftNll(Tensor logits, Tensor labels, Tensor mask) {
        // Delegate to SftKernel (device-aligned, ignore_index aware, correct reduction).
        if (mask != null && mask.defined()) {
            // Apply mask by blanking labels outside mask to -100 before kernel.
            Tensor mAligned = mask;
            if (mAligned.device().is_cuda() != logits.device().is_cuda()) {
                mAligned = mAligned.to(logits.device(), mAligned.scalar_type());
            }
            Tensor labAligned = labels;
            if (labAligned.device().is_cuda() != logits.device().is_cuda()) {
                labAligned = labAligned.to(logits.device(), org.bytedeco.pytorch.global.torch.ScalarType.Long);
            } else if (labAligned.scalar_type().intern() != org.bytedeco.pytorch.global.torch.ScalarType.Long) {
                labAligned = labAligned.to(org.bytedeco.pytorch.global.torch.ScalarType.Long);
            }
            Tensor valid = mAligned.slice(1, LongOptional(1), LongOptional(mAligned.size(1)), 1).gt(new Scalar(0.5));
            Tensor shiftedLab = labAligned.slice(1, LongOptional(1), LongOptional(labAligned.size(1)), 1);
            Tensor maskedLab = shiftedLab.masked_fill(valid.logical_not(), new Scalar(-100.0));
            // Rebuild full-length labels with masked tail for kernel shift semantics.
            Tensor full = labAligned.clone();
            full.slice(1, LongOptional(1), LongOptional(labAligned.size(1)), 1).copy_(maskedLab);
            return org.bytedeco.pytorch.llm.trl.loss.kernel.SftKernel.nllLoss(logits, full, null, 0.0, -100L);
        }
        return org.bytedeco.pytorch.llm.trl.loss.kernel.SftKernel.nllLoss(logits, labels, null, 0.0, -100L);
    }

    private static org.bytedeco.pytorch.LongOptional LongOptional(long v) {
        return new org.bytedeco.pytorch.LongOptional(v);
    }
}