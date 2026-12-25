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
package org.bytedeco.pytorch.llm.trl.loss;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.trl.loss.kernel.SftKernel;

/**
 * Supervised fine-tuning (causal LM) token cross-entropy loss.
 *
 * <p>Standard shift: predict token {@code t+1} from position {@code t}.
 * Mirrors PyTorch {@code nn.CrossEntropyLoss(ignore_index=-100)} used by
 * HuggingFace TRL {@code SFTTrainer}.</p>
 *
 * <p><b>This class is a thin delegate to {@link SftKernel}.</b> The
 * mathematical definitions live there, in one place, so that the trainer, the
 * DPO auxiliary loss and the standalone users cannot drift apart. The
 * {@code dft} (Dynamic Fine-Tuning) variant, the label-smoothed variant and
 * the per-token weight variant are all reachable from here.</p>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class SFTLoss {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    /** HuggingFace / PyTorch default ignore index for padded / prompt tokens. */
    public static final long DEFAULT_IGNORE_INDEX = -100L;

    private SFTLoss() {}

    /**
     * @param logits {@code [B, T, V]}
     * @param labels {@code [B, T]} (promoted to Long if needed — CE requires Long/Byte targets)
     * @return scalar mean CE over shifted tokens, ignoring {@code -100}
     */
    public static Tensor compute(Tensor logits, Tensor labels) {
        return compute(logits, labels, DEFAULT_IGNORE_INDEX);
    }

    /**
     * Causal-LM CE with an explicit ignore index (Python
     * {@code F.cross_entropy(..., ignore_index=ignoreIndex)}).
     *
     * <p>Positions where {@code labels == ignoreIndex} are excluded from the
     * mean (the denominator is the count of non-ignored tokens), matching
     * {@code nn.CrossEntropyLoss}.
     *
     * @param logits {@code [B, T, V]}
     * @param labels {@code [B, T]}
     * @param ignoreIndex typically {@code -100}
     */
    public static Tensor compute(Tensor logits, Tensor labels, long ignoreIndex) {
        return SftKernel.nllLoss(logits, labels, null, 0.0, ignoreIndex);
    }

    /**
     * The loss with a per-token weight vector.
     *
     * @param weights {@code [B, T]} (1 = train on this token, 0 = ignore)
     */
    public static Tensor compute(Tensor logits, Tensor labels, Tensor weights, long ignoreIndex) {
        return SftKernel.nllLoss(logits, labels, weights, 0.0, ignoreIndex);
    }

    /**
     * The label-smoothed loss.
     *
     * @param labelSmoothing ε ∈ [0, 1); 0 disables smoothing
     */
    public static Tensor compute(Tensor logits, Tensor labels, double labelSmoothing,
                                 long ignoreIndex) {
        return SftKernel.nllLoss(logits, labels, null, labelSmoothing, ignoreIndex);
    }

    /**
     * The <b>Dynamic Fine-Tuning</b> loss (Wu et al., ICLR 2026): each token's
     * CE is scaled by the <i>detached</i> probability of the target token.
     */
    public static Tensor computeDFT(Tensor logits, Tensor labels, long ignoreIndex) {
        return SftKernel.dftLoss(logits, labels, null, ignoreIndex);
    }
}
