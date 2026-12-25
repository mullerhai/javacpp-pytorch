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
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.distribution.Distribution;
import org.bytedeco.pytorch.llm.trl.loss.kernel.PolicyKernel;

import static org.bytedeco.pytorch.global.torch.clamp;
import static org.bytedeco.pytorch.global.torch.exp;
import static org.bytedeco.pytorch.global.torch.min;

/**
 * Group-Relative Policy Optimization loss (DeepSeek-R1 style, clipped).
 *
 * <p>For each prompt, {@code G} completions are scored; the advantages are
 * group-normalised. A PPO-style clip is applied to the importance ratio.</p>
 *
 * <p><b>This class is now a thin delegate.</b> The advantage computation and
 * the clipped surrogate live in {@link PolicyKernel}, the single source of
 * truth for on-policy losses. Previously this class carried its own copy,
 * and the two copies could drift — which is exactly what happened with the
 * preference losses.</p>
 *
 * <p><b>Discrete note:</b> {@code Categorical.log_prob} already returns
 * {@code [B*G]} — do <em>not</em> {@code sum(-1)} or the batch collapses to a
 * scalar.</p>
 */
public class GRPOLoss {

    /**
     * The clipped GRPO loss.
     *
     * @param currDist     the policy's action distribution
     * @param actions      the sampled actions
     * @param oldLogProbs  the log-probs that generated the rollout
     * @param groupRewards the rewards, {@code [Batch, GroupSize]}
     * @param clipEps      the clipping range
     */
    public static Tensor computeLoss(Distribution currDist, Tensor actions, Tensor oldLogProbs,
                                     Tensor groupRewards, float clipEps) {
        int groupSize = (int) groupRewards.size(groupRewards.dim() - 1);

        Tensor logProbs = currDist.log_prob(actions);
        if (logProbs.dim() > 1) {
            logProbs = logProbs.sum(-1); // continuous / multi-dim only
        }
        Tensor oldLp = oldLogProbs;
        while (oldLp.dim() > 1 && oldLp.size(oldLp.dim() - 1) == 1) {
            oldLp = oldLp.squeeze(oldLp.dim() - 1);
        }

        // Flatten the rewards to [B*G] so the kernel can group them.
        Tensor flatRewards = groupRewards.flatten();

        return PolicyKernel.dapo(logProbs, oldLp, flatRewards, groupSize,
                clipEps, clipEps, false, null, 1e-8);
    }

    /**
     * The unclipped GRPO loss — the advantage-weighted log-prob.
     *
     * @param logprobs the policy's token-sum log-probs, {@code [B*G]}
     * @param rewards  the scalar rewards, {@code [B*G]}
     */
    public static Tensor computeLoss(Tensor logprobs, Tensor rewards, int groupSize) {
        return PolicyKernel.grpo(logprobs, rewards, groupSize, 0.0, null, 1e-8);
    }

    /**
     * The clipped GRPO loss with the DAPO asymmetric clipping.
     *
     * @param clipLow  the lower clipping bound
     * @param clipHigh the upper clipping bound (DAPO uses a larger value here)
     */
    public static Tensor computeLoss(Tensor logprobs, Tensor oldLogprobs, Tensor rewards,
                                     int groupSize, double clipLow, double clipHigh) {
        return PolicyKernel.dapo(logprobs, oldLogprobs, rewards, groupSize,
                clipLow, clipHigh, false, null, 1e-8);
    }
}
