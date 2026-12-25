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

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

/**
 * DictReplayBufferSamples - samples for dictionary observation spaces.
 */
public class DictReplayBufferSamples implements BufferSamples {
    private final Map<String, Tensor> observations;
    private final Tensor actions;
    private final Map<String, Tensor> nextObservations;
    private final Tensor dones;
    private final Tensor rewards;

    public DictReplayBufferSamples(
            Map<String, Tensor> observations,
            Tensor actions,
            Map<String, Tensor> nextObservations,
            Tensor dones,
            Tensor rewards
    ) {
        this.observations = observations;
        this.actions = actions;
        this.nextObservations = nextObservations;
        this.dones = dones;
        this.rewards = rewards;
    }

    /**
     * The flat observations.
     *
     * <p>A dict buffer has no single flat observation tensor. It returns
     * {@code null} so that an algorithm which only supports flat
     * observations fails loudly instead of silently training on garbage.</p>
     */
    @Override
    public Tensor observations() { return null; }

    /**
     * The flat next observations; {@code null} for a dict buffer.
     */
    @Override
    public Tensor nextObservations() { return null; }

    @Override
    public Tensor actions() { return actions; }
    @Override
    public Tensor dones() { return dones; }
    @Override
    public Tensor rewards() { return rewards; }

    /** The dict observations. */
    public Map<String, Tensor> getObservations() { return observations; }
    /** The dict next observations. */
    public Map<String, Tensor> getNextObservations() { return nextObservations; }
    /** The actions. */
    public Tensor getActions() { return actions; }
    /** The done flags. */
    public Tensor getDones() { return dones; }
    /** The rewards. */
    public Tensor getRewards() { return rewards; }

    public static Map<String, Tensor> emptyObs() {
        return new HashMap<>();
    }

    public static DictReplayBufferSamples empty(int batchSize) {
        Map<String, Tensor> obs = new HashMap<>();
        Map<String, Tensor> nextObs = new HashMap<>();
        return new DictReplayBufferSamples(
            obs,
            torch.zeros(new long[]{batchSize}),
            nextObs,
            torch.zeros(new long[]{batchSize}),
            torch.zeros(new long[]{batchSize})
        );
    }
}
