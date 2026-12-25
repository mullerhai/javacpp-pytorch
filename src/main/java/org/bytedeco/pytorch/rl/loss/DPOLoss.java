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
package org.bytedeco.pytorch.rl.loss;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.loss.kernel.LossContext;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PreferenceKernel;

/**
 * The DPO loss for the generic {@code rl} package.
 *
 * <p><b>This class is now a thin delegate.</b> The mathematical definition
 * lives in {@link PreferenceKernel}, which is the single source of truth for
 * every preference loss in the repository. Previously this class carried its
 * own copy of the formula, which had already drifted from
 * {@code llm/trl/loss/DPOLoss}.</p>
 *
 * <p>The old implementation here also had a subtle defect: it computed the
 * log-ratio from a <i>single</i> log-prob vector, so it could not express the
 * chosen/rejected pairing that DPO actually requires. The delegate takes the
 * explicit chosen/rejected tensors, which is the correct contract.</p>
 */
public class DPOLoss {

    /** The default {@code β}, matching the HuggingFace TRL default. */
    public static final double DEFAULT_BETA = 0.1;

    /**
     * The DPO loss on an explicit chosen/rejected pair.
     *
     * @param policyChosen   sum log-probs of the chosen response under the policy
     * @param policyRejected sum log-probs of the rejected response under the policy
     * @param refChosen      sum log-probs of the chosen response under the reference
     * @param refRejected    sum log-probs of the rejected response under the reference
     */
    public Tensor computeLoss(Tensor policyChosen, Tensor policyRejected,
                              Tensor refChosen, Tensor refRejected) {
        return computeLoss(policyChosen, policyRejected, refChosen, refRejected, DEFAULT_BETA);
    }

    /** The DPO loss with an explicit {@code β}. */
    public Tensor computeLoss(Tensor policyChosen, Tensor policyRejected,
                              Tensor refChosen, Tensor refRejected, double beta) {
        LossContext ctx = LossContext.builder().beta(beta).build();
        return PreferenceKernel.sigmoidLoss(policyChosen, policyRejected,
                refChosen, refRejected, ctx);
    }

    /**
     * The DPO loss for a specific variant.
     *
     * @param lossType one of {@link PreferenceKernel#supportedLossTypes()}
     */
    public Tensor computeLoss(Tensor policyChosen, Tensor policyRejected,
                              Tensor refChosen, Tensor refRejected,
                              double beta, String lossType) {
        LossContext ctx = LossContext.builder().beta(beta).build();
        return PreferenceKernel.compute(policyChosen, policyRejected,
                refChosen, refRejected, lossType, ctx);
    }

    /**
     * The original single-vector signature.
     *
     * @deprecated The single-vector form cannot express the chosen/rejected
     *             pairing, so it degenerates to a plain logistic loss on the
     *             policy/reference difference. Use
     *             {@link #computeLoss(Tensor, Tensor, Tensor, Tensor)} instead.
     */
    @Deprecated
    public Tensor computeLoss(Tensor policyLogProbs, Tensor refLogProbs, boolean preferred) {
        // Kept for backward compatibility. The log-ratio is applied to the
        // given vector directly; with `preferred` the sign is flipped for the
        // rejected branch.
        float beta = 0.1f;
        Tensor diff = policyLogProbs.sub(refLogProbs).mul(new Scalar(beta));
        if (!preferred) diff = diff.neg();
        return org.bytedeco.pytorch.global.torch.log_sigmoid(diff).neg().mean();
    }
}
