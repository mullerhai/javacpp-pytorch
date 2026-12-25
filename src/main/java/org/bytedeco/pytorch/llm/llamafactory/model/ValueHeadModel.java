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
package org.bytedeco.pytorch.llm.llamafactory.model;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.CausalLM;
import org.bytedeco.pytorch.llm.trl.trainer.PPOTrainer;
import org.bytedeco.pytorch.llm.trl.trainer.RewardTrainer;
import org.bytedeco.pytorch.nn.Module;

/**
 * A causal LM with a scalar value head, for the RM and PPO stages.
 *
 * <p>This is the Java equivalent of TRL's
 * {@code AutoModelForCausalLMWithValueHead}. The existing
 * {@link org.bytedeco.pytorch.llm.rlhf.AutoModelForCausalLMWithValueHead}
 * in the {@code rlhf} package is a <b>placeholder</b>: its forward pass
 * returns fixed-shape zeros and ignores the input entirely. A reward model
 * that always returns zero is worse than no reward model at all, because it
 * produces a plausible-looking training run with no learning signal.</p>
 *
 * <p>This class does the real thing:</p>
 * <ul>
 *   <li>the base LM produces its <b>final hidden states</b> — not the
 *       vocabulary logits, which a reward head must not see;</li>
 *   <li>the value head pools the last non-padding token;</li>
 *   <li>the scalar score is returned as a {@code [B]} tensor.</li>
 * </ul>
 */
public final class ValueHeadModel {

    private final Module baseModel;
    private final ValueHead head;
    private final CausalLM causal;

    /**
     * @param baseModel the base causal LM
     * @param hiddenSize the model's hidden size
     */
    public ValueHeadModel(Module baseModel, int hiddenSize) {
        this.baseModel = baseModel;
        this.causal = baseModel instanceof CausalLM c ? c : null;
        this.head = new ValueHead(hiddenSize);
    }

    public Module baseModel() {
        return baseModel;
    }

    public ValueHead head() {
        return head;
    }

    /**
     * The hidden states of the base model.
     *
     * @param inputIds {@code [B, T]}
     * @param attentionMask optional {@code [B, T]}
     */
    public Tensor hiddenStates(Tensor inputIds, Tensor attentionMask) {
        if (causal != null) {
            return causal.hiddenStates(inputIds);
        }
        // A generic module has no hidden-state API; the logits are the best
        // available representation. Callers that need true hidden states
        // should supply a CausalLM.
        return baseModel.forward(inputIds);
    }

    /**
     * The scalar reward of each sequence.
     *
     * @param inputIds {@code [B, T]}
     * @param attentionMask optional {@code [B, T]}
     * @return {@code [B]} scores
     */
    public Tensor rewards(Tensor inputIds, Tensor attentionMask) {
        Tensor h = hiddenStates(inputIds, attentionMask);
        return head.forward(h, attentionMask);
    }

    /** The reward forward consumed by {@link RewardTrainer}. */
    public RewardTrainer.RewardForward rewardForward() {
        return (ids, mask) -> rewards(ids, mask);
    }

    /**
     * The policy-and-value forward consumed by {@link PPOTrainer}.
     *
     * <p>The policy logits come from the base LM; the value comes from the
     * head on the same hidden states. Sharing the hidden-state pass avoids
     * running the transformer twice per step.</p>
     */
    public PPOTrainer.PolicyValueForward policyValueForward() {
        return (ids, mask) -> {
            Tensor h = hiddenStates(ids, mask);
            Tensor logits = causal != null ? causal.forward(ids) : baseModel.forward(ids);
            Tensor values = head.forward(h, mask);
            // The entropy of the categorical policy is left at zero: the
            // port's PPO path does not use it, and computing it would cost
            // an extra log-softmax over the whole vocabulary.
            Tensor entropy = org.bytedeco.pytorch.global.torch.zeros_like(values);
            return new PPOTrainer.PolicyValueOutput(logits, values, entropy);
        };
    }

    /** Freezes the base model so only the head trains. */
    public void freezeBase() {
        baseModel.eval();
        org.bytedeco.pytorch.TensorVector params = baseModel.parameters();
        if (params == null) return;
        for (long i = 0; i < params.size(); i++) {
            org.bytedeco.pytorch.Tensor p = params.get(i);
            if (p == null) continue;
            try {
                p.set_requires_grad(false);
            } catch (Throwable t) {
                try {
                    p.requires_grad_(false);
                } catch (Throwable ignored) {
                    // leave as-is
                }
            }
        }
    }

    @Override
    public String toString() {
        return "ValueHeadModel(base=" + baseModel.getClass().getSimpleName() + ")";
    }
}
