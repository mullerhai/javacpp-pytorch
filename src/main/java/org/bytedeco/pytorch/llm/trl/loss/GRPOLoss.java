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

import org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyKernel;

import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.clamp;

/**
 * Group Relative Policy Optimization loss (Shao et al. / DeepSeek-R1 style).
 *
 * <p>For each prompt, {@code G} completions are scored; advantages are
 * group-normalized rewards (no critic). Optional KL penalty vs a reference
 * policy via {@code beta * (logπ − logπ_ref)}.
 *
 * <pre>
 *   adv_i = (r_i − mean_G(r)) / (std_G(r) + eps)
 *   loss  = −mean( adv * logπ )   [+ optional KL]
 * </pre>
 */
@Properties(inherit = org.bytedeco.pytorch.presets.torch.class)
public final class GRPOLoss {
    static { Loader.load(org.bytedeco.pytorch.presets.torch.class); }

    private GRPOLoss() {}

    /**
     * @param logprobs    {@code [B*G]} token-sum log-probs of completions under policy
     * @param rewards     {@code [B*G]} scalar rewards aligned with logprobs
     * @param groupSize   G — number of generations per prompt ({@code B*G == logprobs.numel()})
     * @param beta        KL coefficient (0 to disable; requires refLogprobs)
     * @param refLogprobs {@code [B*G]} optional reference log-probs
     * @return scalar loss
     */
    public static Tensor compute(
            Tensor logprobs,
            Tensor rewards,
            int groupSize,
            double beta,
            Tensor refLogprobs) {
        if (groupSize <= 0) {
            throw new IllegalArgumentException("groupSize must be > 0");
        }
        Tensor advantages = groupNormalize(rewards, groupSize);
        Tensor policyLoss = logprobs.mul(advantages).mean().neg();
        if (beta > 0.0 && refLogprobs != null && refLogprobs.defined()) {
            // Approx token-level KL surrogate: mean(logπ - logπ_ref) * beta
            Tensor kl = logprobs.sub(refLogprobs).mean().mul(new Scalar(beta));
            return policyLoss.add(kl);
        }
        return policyLoss;
    }

    public static Tensor compute(Tensor logprobs, Tensor rewards, int groupSize) {
        return compute(logprobs, rewards, groupSize, 0.0, null);
    }

    /**
     * Reshape rewards to {@code [B, G]}, normalize within each group, flatten.
     * Implemented with pure Tensor ops when possible; falls back to per-group
     * mean/std via view.
     */
    public static Tensor groupNormalize(Tensor rewards, int groupSize) {
        // Delegates to the kernel so that the advantage normalisation has a
        // single definition shared with rl/loss/GRPOLoss.
        return PolicyKernel.groupAdvantage(rewards, groupSize, true, 1e-8);
    }

    /**
     * Clipped GRPO variant: {@code -mean(min(r*adv, clip(r)*adv))} where
     * {@code r = exp(logπ - logπ_old)}.
     */
    public static Tensor computeClipped(
            Tensor newLogprobs,
            Tensor oldLogprobs,
            Tensor rewards,
            int groupSize,
            double clipRange) {
        // DAPO's asymmetric clipping, with clipHigh == clipLow here for the
        // symmetric case.
        return PolicyKernel.dapo(newLogprobs, oldLogprobs, rewards, groupSize,
                clipRange, clipRange, false, null, 1e-8);
    }

    /**
     * The DAPO loss: asymmetric clipping (a larger upper bound lets the
     * policy raise the probability of a low-probability but correct token),
     * with optional token-level loss normalisation.
     */
    public static Tensor computeDapo(
            Tensor newLogprobs,
            Tensor oldLogprobs,
            Tensor rewards,
            int groupSize,
            double clipLow,
            double clipHigh,
            boolean tokenLevel,
            Tensor tokenCounts) {
        return PolicyKernel.dapo(newLogprobs, oldLogprobs, rewards, groupSize,
                clipLow, clipHigh, tokenLevel, tokenCounts, 1e-8);
    }

    /**
     * The Dr. GRPO loss: no std normalisation (removes the group-difficulty
     * bias) and token-level loss normalisation (removes the length bias).
     */
    public static Tensor computeDrGrpo(
            Tensor newLogprobs,
            Tensor oldLogprobs,
            Tensor rewards,
            int groupSize,
            double clipLow,
            double clipHigh,
            Tensor tokenCounts) {
        return PolicyKernel.drGrpo(newLogprobs, oldLogprobs, rewards, groupSize,
                clipLow, clipHigh, tokenCounts, 1e-8);
    }

    /**
     * DAPO's dynamic sampling: drop the groups whose rewards are all equal,
     * because their group-relative advantage is identically zero and they
     * contribute no gradient.
     */
    public static PolicyKernel.DynamicSampleResult dynamicSample(Tensor rewards, int groupSize) {
        return PolicyKernel.dynamicSample(rewards, groupSize);
    }
}
