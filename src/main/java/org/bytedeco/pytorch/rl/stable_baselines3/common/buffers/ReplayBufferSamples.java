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
 * Replay buffer samples.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/type_aliases.py:50-57}
 * （{@code class ReplayBufferSamples(NamedTuple)}）。</b></p>
 *
 * <pre>{@code
 * class ReplayBufferSamples(NamedTuple):
 *     observations: th.Tensor
 *     actions: th.Tensor
 *     next_observations: th.Tensor
 *     dones: th.Tensor
 *     rewards: th.Tensor
 *     # For n-step replay buffer
 *     discounts: th.Tensor | None = None
 * }</pre>
 *
 * <p><b>1:1 约束</b>：{@code discounts} 只在 n-step replay buffer 中有值，
 * 普通 replay buffer 传 {@code null}。</p>
 */
public class ReplayBufferSamples implements BufferSamples {
    private final Tensor observations;
    private final Tensor actions;
    private final Tensor nextObservations;
    private final Tensor dones;
    private final Tensor rewards;

    /** For n-step replay buffer（可为 {@code null}）。 */
    private final Tensor discounts;

    public ReplayBufferSamples(
            Tensor observations,
            Tensor actions,
            Tensor nextObservations,
            Tensor dones,
            Tensor rewards
    ) {
        this(observations, actions, nextObservations, dones, rewards, null);
    }

    public ReplayBufferSamples(
            Tensor observations,
            Tensor actions,
            Tensor nextObservations,
            Tensor dones,
            Tensor rewards,
            Tensor discounts
    ) {
        this.observations = observations;
        this.actions = actions;
        this.nextObservations = nextObservations;
        this.dones = dones;
        this.rewards = rewards;
        this.discounts = discounts;
    }

    public Tensor observations() { return observations; }
    public Tensor actions() { return actions; }
    public Tensor nextObservations() { return nextObservations; }
    public Tensor dones() { return dones; }
    public Tensor rewards() { return rewards; }

    /** @return the bootstrap discounts (n-step replay buffer only), or {@code null} */
    public Tensor discounts() { return discounts; }
}
