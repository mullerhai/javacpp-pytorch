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
package org.bytedeco.pytorch.llm.trl;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.gather;
import static org.bytedeco.pytorch.global.torch.log_softmax;

/**
 * Helpers to extract per-sequence log-probabilities from causal-LM logits.
 *
 * <p>Given logits {@code [B, T, V]} and labels {@code [B, T]}, the standard shift
 * is applied (predict token t+1 from position t). An optional boolean/float mask
 * of shape {@code [B, T]} (aligned with labels) zeros out prompt tokens.
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class LogProbUtils {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private LogProbUtils() {}
    /** Align labels/mask to the logits device+dtype (collators emit CPU tensors). */
    private static Tensor alignLabels(Tensor labels, Tensor logits) {
        Tensor out = labels;
        if (out.scalar_type().intern() != org.bytedeco.pytorch.global.torch.ScalarType.Long) {
            out = out.to(org.bytedeco.pytorch.global.torch.ScalarType.Long);
        }
        if (out.defined() && logits.defined() && out.device().is_cuda() != logits.device().is_cuda()) {
            out = out.to(logits.device(), org.bytedeco.pytorch.global.torch.ScalarType.Long);
        }
        return out;
    }

    private static Tensor alignMask(Tensor mask, Tensor ref) {
        if (mask == null || !mask.defined() || ref == null || !ref.defined()) return mask;
        Tensor out = mask;
        if (out.device().is_cuda() != ref.device().is_cuda()) {
            out = out.to(ref.device(), ref.scalar_type());
        } else if (out.scalar_type().intern() != ref.scalar_type().intern()) {
            out = out.to(ref.scalar_type());
        }
        return out;
    }


    /**
     * Per-sequence sum of token log-probs after the causal shift.
     *
     * @param logits {@code [B, T, V]}
     * @param labels {@code [B, T]} token ids (Long)
     * @param mask   optional {@code [B, T]} (1 = include); may be {@code null}
     * @return {@code [B]} summed log-probs
     */
    public static Tensor sequenceLogProbs(Tensor logits, Tensor labels, Tensor mask) {
        labels = alignLabels(labels, logits);
        mask = alignMask(mask, logits);
        long t = logits.size(1);
        // shift
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = labels.slice(1, new LongOptional(1), new LongOptional(labels.size(1)), 1);

        Tensor logProbs = log_softmax(shiftLogits, /*dim=*/-1); // [B, T-1, V]
        // Clamp -100 ignore-index sentinels into valid vocab range before CUDA gather,
        // then exclude those positions with a boolean mask.
        Tensor valid = shiftLabels.ge(new org.bytedeco.pytorch.Scalar(0));
        Tensor idx = shiftLabels.clamp_min(new org.bytedeco.pytorch.Scalar(0)).unsqueeze(-1); // [B, T-1, 1]
        Tensor tokenLogp = gather(logProbs, /*dim=*/2, idx).squeeze(-1); // [B, T-1]

        if (mask != null && mask.defined()) {
            Tensor shiftMask = mask.slice(1, new LongOptional(1), new LongOptional(mask.size(1)), 1);
            tokenLogp = tokenLogp.mul(shiftMask);
        }
        tokenLogp = tokenLogp.masked_fill(valid.logical_not(), new org.bytedeco.pytorch.Scalar(0));
        return tokenLogp.sum(new long[]{1L}); // [B]
    }

    /** Sum log-probs with no mask. */
    public static Tensor sequenceLogProbs(Tensor logits, Tensor labels) {
        return sequenceLogProbs(logits, labels, null);
    }

    /**
     * The <b>per-token</b> log-probabilities after the causal shift.
     *
     * <pre>
     *   logits  [B, T, V]  →  log_softmax → gather(labels)  →  [B, T−1]
     * </pre>
     *
     * <p>This is the input the sequence-level online-RL objectives need:</p>
     * <ul>
     *   <li><b>GSPO</b> averages the per-token log-ratios over the valid
     *       tokens to obtain the sequence-level importance ratio;</li>
     *   <li><b>CISPO</b> clips the per-token importance weight;</li>
     *   <li><b>GMPO</b> takes the geometric mean of the per-token ratios;</li>
     *   <li><b>SAPO</b> gates the sequence-level surrogate.</li>
     * </ul>
     *
     * <p>The result has {@code T−1} columns — the causal shift drops the
     * first position, which has no predecessor to predict from.</p>
     *
     * @param logits {@code [B, T, V]}
     * @param labels {@code [B, T]} token ids (Long)
     * @return {@code [B, T−1]} per-token log-probabilities
     */
    public static Tensor tokenLogProbs(Tensor logits, Tensor labels) {
        labels = alignLabels(labels, logits);
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = labels.slice(1, new LongOptional(1), new LongOptional(labels.size(1)), 1);
        Tensor logProbs = log_softmax(shiftLogits, /*dim=*/-1);
        Tensor idx = shiftLabels.unsqueeze(-1);
        return gather(logProbs, /*dim=*/2, idx).squeeze(-1);   // [B, T-1]
    }

    /**
     * The per-token log-probabilities together with the shifted mask.
     *
     * @param logits {@code [B, T, V]}
     * @param labels {@code [B, T]} token ids (Long)
     * @param mask   optional {@code [B, T]} (1 = include); the mask is
     *               shifted the same way as the labels
     * @return {@code [B, T−1]} per-token log-probabilities
     */
    public static Tensor tokenLogProbs(Tensor logits, Tensor labels, Tensor mask) {
        mask = alignMask(mask, logits);
        Tensor tokenLogp = tokenLogProbs(logits, labels);
        if (mask != null && mask.defined()) {
            // The mask is only used to zero out the invalid positions; the
            // length bookkeeping is done by the caller from the mask itself.
            Tensor shiftMask = mask.slice(1, new LongOptional(1), new LongOptional(mask.size(1)), 1);
            tokenLogp = tokenLogp.mul(shiftMask);
        }
        return tokenLogp;
    }

    /**
     * The shifted response mask {@code [B, T−1]} — the validity mask that
     * matches {@link #tokenLogProbs}.
     */
    public static Tensor shiftedMask(Tensor mask) {
        if (mask == null || !mask.defined()) return null;
        return mask.slice(1, new LongOptional(1), new LongOptional(mask.size(1)), 1);
    }

    /**
     * Mean log-prob per non-masked token (length-normalized).
     */
    public static Tensor sequenceMeanLogProbs(Tensor logits, Tensor labels, Tensor mask) {
        labels = alignLabels(labels, logits);
        mask = alignMask(mask, logits);
        long t = logits.size(1);
        Tensor shiftLogits = logits.slice(1, new LongOptional(0), new LongOptional(t - 1), 1);
        Tensor shiftLabels = labels.slice(1, new LongOptional(1), new LongOptional(labels.size(1)), 1);
        Tensor logProbs = log_softmax(shiftLogits, -1);
        Tensor idx = shiftLabels.clamp_min(new org.bytedeco.pytorch.Scalar(0)).unsqueeze(-1);
        Tensor tokenLogp = gather(logProbs, 2, idx).squeeze(-1);

        if (mask != null && mask.defined()) {
            Tensor shiftMask = mask.slice(1, new LongOptional(1), new LongOptional(mask.size(1)), 1);
            Tensor masked = tokenLogp.mul(shiftMask);
            Tensor denom = shiftMask.sum(new long[]{1L})
                    .clamp_min(new org.bytedeco.pytorch.Scalar(1.0));
            return masked.sum(new long[]{1L}).div(denom);
        }
        return tokenLogp.mean(new long[]{1L});
    }
}
