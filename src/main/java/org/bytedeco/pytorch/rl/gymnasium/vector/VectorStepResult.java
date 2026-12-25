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
package org.bytedeco.pytorch.rl.gymnasium.vector;

/**
 * The batched result of a vector environment step.
 *
 * <p>★ Python parity ★ — Python's vector environments return the five-tuple
 * {@code (obs, rewards, terminations, truncations, infos)}:</p>
 *
 * <pre>{@code
 * obs, rewards, terminations, truncations, infos = envs.step(actions)
 * }</pre>
 *
 * <p>This record is the Java equivalent, with the same five components.
 * The rewards, terminations and truncations are <i>batched arrays</i> with
 * one entry per sub-environment — the previous Java implementation folded
 * them into an average reward and buried the flags inside the info map,
 * which broke every standard {@code terminated || truncated} training
 * loop.</p>
 *
 * @param <Obs> the observation type of a single sub-environment
 */
public record VectorStepResult<Obs>(
    /** The batched observations, one per sub-environment. */
    Obs[] observations,

    /** The rewards, one per sub-environment. */
    double[] rewards,

    /** The termination flags, one per sub-environment. */
    boolean[] terminations,

    /** The truncation flags, one per sub-environment. */
    boolean[] truncations,

    /**
     * The aggregated info dictionaries.
     *
     * <p>★ Python parity ★ — upstream's vector environments return a
     * {@code dict} of aggregated infos.  The
     * {@code DictInfoToList} wrapper converts that dictionary into a
     * {@code list} of per-environment dictionaries, so the field is typed
     * as {@link Object} to accommodate both shapes.</p>
     */
    Object infos
) {

    /**
     * Whether any sub-environment terminated on this step.
     *
     * @return {@code true} if at least one sub-environment terminated
     */
    public boolean anyTerminated() {
        for (boolean t : terminations) {
            if (t) {
                return true;
            }
        }
        return false;
    }

    /**
     * Whether any sub-environment truncated on this step.
     *
     * @return {@code true} if at least one sub-environment truncated
     */
    public boolean anyTruncated() {
        for (boolean t : truncations) {
            if (t) {
                return true;
            }
        }
        return false;
    }

    /**
     * Whether any sub-environment ended (terminated or truncated).
     *
     * @return {@code true} if at least one sub-environment ended
     */
    public boolean anyDone() {
        return anyTerminated() || anyTruncated();
    }

    /**
     * The sum of the rewards.
     *
     * @return the total reward across all sub-environments
     */
    public double totalReward() {
        double sum = 0.0;
        for (double r : rewards) {
            sum += r;
        }
        return sum;
    }

    /**
     * The mean of the rewards.
     *
     * @return the average reward across all sub-environments
     */
    public double meanReward() {
        return rewards.length == 0 ? 0.0 : totalReward() / rewards.length;
    }
}
