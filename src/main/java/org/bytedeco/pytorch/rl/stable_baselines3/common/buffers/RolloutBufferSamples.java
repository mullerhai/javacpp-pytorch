/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
package org.bytedeco.pytorch.rl.stable_baselines3.common.buffers;

import org.bytedeco.pytorch.*;

/**
 * Rollout buffer samples.
 */
public class RolloutBufferSamples implements BufferSamples {
    private final Tensor observations;
    private final Tensor actions;
    private final Tensor values;
    private final Tensor logProbs;
    private final Tensor advantages;
    private final Tensor returns;
    private final Tensor rewards;

    public RolloutBufferSamples(
            Tensor observations,
            Tensor actions,
            Tensor values,
            Tensor logProbs,
            Tensor advantages,
            Tensor returns
    ) {
        this(observations, actions, values, logProbs, advantages, returns, null);
    }

    public RolloutBufferSamples(
            Tensor observations,
            Tensor actions,
            Tensor values,
            Tensor logProbs,
            Tensor advantages,
            Tensor returns,
            Tensor rewards
    ) {
        this.observations = observations;
        this.actions = actions;
        this.values = values;
        this.logProbs = logProbs;
        this.advantages = advantages;
        this.returns = returns;
        this.rewards = rewards;
    }

    @Override
    public Tensor observations() { return observations; }
    @Override
    public Tensor actions() { return actions; }
    @Override
    public Tensor values() { return values; }
    @Override
    public Tensor logProbs() { return logProbs; }
    @Override
    public Tensor advantages() { return advantages; }
    @Override
    public Tensor returns() { return returns; }

    /**
     * The raw rewards.
     *
     * <p>The on-policy buffer stores them alongside the returns; the
     * accessor was missing, so the class could not satisfy
     * {@link BufferSamples} and every generic consumer had to special-case
     * it.</p>
     */
    @Override
    public Tensor rewards() { return rewards; }
}
