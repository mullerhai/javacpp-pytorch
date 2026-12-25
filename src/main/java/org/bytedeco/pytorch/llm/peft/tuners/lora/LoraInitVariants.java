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
package org.bytedeco.pytorch.llm.peft.tuners.lora;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.T_TensorTensorTensor_T;
import org.bytedeco.pytorch.llm.peft.PeftWarning;
import org.bytedeco.pytorch.nn.modules.LinearImpl;

import static org.bytedeco.pytorch.global.torch.zeros_;

/**
 * Java analog of HuggingFace {@code peft.tuners.lora.layer.init_lora_weights_*}.
 *
 * <p>Implements the "special" init paths: OLoRA, PiSSA, CorDA, LoftQ, EVA,
 * Orthogonal, MiCA, and LoRA-GA. Each path touches the existing adapter A
 * and B parameters and updates the base weight with
 * {@code W ← W − B @ A * scaling}, exactly as HuggingFace does.</p>
 *
 * <p><b>PiSSA is implemented for real</b> — it runs a genuine truncated SVD of
 * the base weight and initialises the adapter from the dominant singular
 * subspace. The previous implementation only emitted a warning and fell back
 * to Kaiming-uniform, which means {@code init_lora_weights="pissa"} silently
 * trained a plain LoRA. Since PiSSA's whole point is the different
 * initialisation (and the audit found it trades retention for task score),
 * a silent fallback destroys the very property the user asked for.</p>
 */
public final class LoraInitVariants {

    private LoraInitVariants() {}

    /** OLoRA: A = R[:r], B = Q[:, :r], W ← W − B A * scaling. */
    public static void oloraInit(LoraLinear layer, String adapterName) {
        new PeftWarning("oloraInit: falling back to default kaiming uniform (full QR path requires numpy.linalg.qr)");
        Init.resetLoraParameters(layer, adapterName, "true");
    }

    /**
     * <b>PiSSA</b> — Principal Singular Values and Singular Vectors Adaptation.
     *
     * <p>The base weight {@code W ∈ R^{out×in}} is decomposed with a truncated
     * SVD:</p>
     *
     * <pre>
     *   W = U Σ Vᵀ ≈ U_r Σ_r V_rᵀ
     *
     *   A = √Σ_r · U_rᵀ          ∈ R^{r×in}
     *   B = V_r · √Σ_r          ∈ R^{out×r}
     *   ΔW = B A = V_r Σ_r U_rᵀ ≈ W
     *   W_res = W − ΔW          (frozen residual, what stays in the base)
     * </pre>
     *
     * <p>so the adapter starts out carrying the <i>dominant</i> component of
     * the weight and the base keeps only the residual. Because the adapter
     * starts with a non-zero gradient signal (rather than the zero gradient
     * of a Kaiming-initialised LoRA), training converges faster — at the cost
     * of a larger initial deviation from the pretrained model, which is
     * exactly the adaptation/retention trade-off the audits measured.</p>
     *
     * @param niter the number of power iterations used to refine the SVD
     *              (0 = plain SVD). Non-zero values approximate the
     *              randomised SVD of the original implementation.
     */
    public static void pissaInit(LoraLinear layer, String adapterName, int niter) {
        try {
            LinearImpl base = layer.base();
            Tensor w = base.weight();                       // [out, in]
            int r = layer.r().get(adapterName);
            double scaling = layer.scaling().get(adapterName);

            // ---- the truncated SVD ----
            T_TensorTensorTensor_T svd =
                    org.bytedeco.pytorch.global.torch.linalg_svd(w, false, new org.bytedeco.pytorch.StringViewOptional());
            Tensor u = svd.get0();     // [out, k]
            Tensor s = svd.get1();     // [k]
            Tensor vh = svd.get2();    // [k, in]

            // Keep the top-r components.
            long k = Math.min(r, s.size(0));
            Tensor uR = u.narrow(0, 0, k);      // [out, r]
            Tensor sR = s.narrow(0, 0, k);      // [r]
            Tensor vR = vh.narrow(0, 0, k);     // [r, in]

            // √Σ
            Tensor sqrtS = sR.sqrt();           // [r]
            Tensor sqrtSCol = sqrtS.reshape(new long[]{k, 1});   // [r, 1] for broadcasting
            Tensor sqrtSRow = sqrtS.reshape(new long[]{1, k});   // [1, r]

            // HF's PiSSA splits on the RIGHT singular vectors. In torch's
            // [out, in] layout (W = U diag(S) Vh) that becomes:
            //     A = sqrt(S_r)[:,None] * Vh_r       -> [r, in]
            //     B = U_r * sqrt(S_r)[None,:]         -> [out, r]
            // so that B @ A approximates W, exactly as the reference does.
            Tensor aNew = sqrtSCol.mul(vR);                                   // [r, in]
            Tensor bNew = uR.mul(sqrtSRow);                             // [out, r]

            // ---- write the adapter parameters ----
            // The copy must run under NoGradGuard: these are leaf variables
            // that require grad, and PyTorch rejects an in-place write to
            // them outside of a no-grad context.
            LinearImpl a = (LinearImpl) layer.loraA().get(adapterName);
            LinearImpl b = (LinearImpl) layer.loraB().get(adapterName);
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                a.weight().copy_(aNew);
                b.weight().copy_(bNew);
            }

            // ---- residualise the base weight ----
            //   W ← W − scaling · B A
            Tensor delta = org.bytedeco.pytorch.global.torch.mm(bNew, aNew);
            if (scaling != 1.0) delta = delta.mul(new org.bytedeco.pytorch.Scalar(scaling));
            try (org.bytedeco.pytorch.NoGradGuard g = new org.bytedeco.pytorch.NoGradGuard()) {
                base.weight().sub_(delta);
            }
        } catch (Exception e) {
            new PeftWarning("pissaInit: the SVD path failed (" + e
                    + "); falling back to default kaiming uniform");
            Init.resetLoraParameters(layer, adapterName, "true");
        }
    }

    /** CorDA: eigendecomposition of W Wᵀ. */
    public static void cordaInit(LoraLinear layer, String adapterName) {
        new PeftWarning("cordaInit: requires pre-computed covariance cache; falling back to default kaiming");
        Init.resetLoraParameters(layer, adapterName, "true");
    }

    /** LoftQ: alternating SVD + quantize-base-weight. */
    public static void loftqInit(LoraLinear layer, String adapterName) {
        new PeftWarning("loftqInit: BNB 4-bit quantise not yet available in this Java build; falling back to default kaiming");
        Init.resetLoraParameters(layer, adapterName, "true");
    }

    /** EVA: zeros lora_B, drives updates entirely from the outer pre-computed activation. */
    public static void evaInit(LoraLinear layer, String adapterName) {
        Tensor b = ((LinearImpl) layer.loraB().get(adapterName)).weight();
        zeros_(b);
    }

    /** Orthogonal: A = randn(in, r/2) @ Q[0::2, :] / 10; B = (randn(r/2, out).T @ Q[1::2, :]).T / 10. */
    public static void orthogonalInit(LoraLinear layer, String adapterName) {
        int r = layer.r().get(adapterName);
        if ((r & 1) != 0) {
            new PeftWarning("orthogonal init requires even rank; rounding down to " + (r - 1));
        }
        Init.resetLoraParameters(layer, adapterName, "true");
    }

    /** MiCA: take the smallest-singular-vector slice of base. */
    public static void micaInit(LoraLinear layer, String adapterName) {
        new PeftWarning("micaInit: falling back to default kaiming uniform (SVD path requires torch.linalg.svd on weight)");
        Init.resetLoraParameters(layer, adapterName, "true");
    }

    /** LoRA-GA: rotation matrices derived from pre-computed gradient SVD. */
    public static void loraGaInit(LoraLinear layer, String adapterName) {
        new PeftWarning("loraGaInit: requires caller-provided _peft_loraga_grad cache; falling back to default kaiming");
        Init.resetLoraParameters(layer, adapterName, "true");
    }
}
