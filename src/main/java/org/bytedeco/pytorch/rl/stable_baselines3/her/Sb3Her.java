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
package org.bytedeco.pytorch.rl.stable_baselines3.her;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Top-level entry point for the HER (Hindsight Experience Replay) package.
 *
 * <p>
 * Java port of {@code stable_baselines3.her}. Mirrors the Python module's
 * {@code __all__ = ["GoalSelectionStrategy", "HerReplayBuffer"]} by re-exporting the same
 * symbols, and adds an ergonomic factory for creating HER buffers from a typical
 * goal-conditioned {@link VecEnv}.
 * </p>
 *
 * <h2>Quick Start</h2>
 *
 * <pre>{@code
 * VecEnv env = new DummyVecEnv(new Supplier[]{ () -> new BitFlippingEnv(8) });
 *
 * HerReplayBuffer buffer = Sb3Her.create(
 *     1_000_000,
 *     env,
 *     4,                              // n_sampled_goal
 *     GoalSelectionStrategy.FUTURE    // strategy
 * );
 *
 * // attach to an off-policy algorithm (SAC, TD3, DDPG):
 * // agent.setReplayBuffer(buffer);
 * }</pre>
 */
public final class Sb3Her {

    /** HER-specific default n_sampled_goal (matches Python sb3 default). */
    public static final int DEFAULT_N_SAMPLED_GOAL = 4;

    /** HER-specific default goal selection strategy. */
    public static final GoalSelectionStrategy DEFAULT_GOAL_SELECTION_STRATEGY = GoalSelectionStrategy.FUTURE;

    private Sb3Her() {
        // Utility class
    }

    /**
     * Create a {@link HerReplayBuffer} from a goal-conditioned {@link VecEnv} using the
     * default strategy ({@link GoalSelectionStrategy#FUTURE}) and {@code n_sampled_goal=4}.
     *
     * @param bufferSize Max number of transitions to store.
     * @param env        The training vectorized env.
     * @return A ready-to-use {@link HerReplayBuffer}.
     */
    public static HerReplayBuffer create(int bufferSize, VecEnv env) {
        return create(bufferSize, env, DEFAULT_N_SAMPLED_GOAL, DEFAULT_GOAL_SELECTION_STRATEGY);
    }

    /**
     * Create a {@link HerReplayBuffer} from a goal-conditioned {@link VecEnv}.
     *
     * @param bufferSize       Max number of transitions to store.
     * @param env              The training vectorized env.
     * @param nSampledGoal     Number of virtual transitions per real transition.
     * @param goalStrategy     Goal selection strategy (enum).
     * @return A ready-to-use {@link HerReplayBuffer}.
     */
    public static HerReplayBuffer create(
            int bufferSize,
            VecEnv env,
            int nSampledGoal,
            GoalSelectionStrategy goalStrategy
    ) {
        return create(bufferSize, env, nSampledGoal, (Object) goalStrategy);
    }

    /**
     * Create a {@link HerReplayBuffer} from a goal-conditioned {@link VecEnv}.
     *
     * @param bufferSize       Max number of transitions to store.
     * @param env              The training vectorized env.
     * @param nSampledGoal     Number of virtual transitions per real transition.
     * @param goalStrategy     Goal selection strategy key (e.g. {@code "future"}, "final"/"episode")
     *                         or a {@link GoalSelectionStrategy} enum.
     * @return A ready-to-use {@link HerReplayBuffer}.
     */
    public static HerReplayBuffer create(
            int bufferSize,
            VecEnv env,
            int nSampledGoal,
            Object goalStrategy
    ) {
        Space<?> obs = env.getObservationSpace();
        if (!(obs instanceof Dict)) {
            throw new IllegalArgumentException(
                "HER requires a Dict observation space with keys 'observation', " +
                "'achieved_goal', 'desired_goal'. Got: " +
                (obs == null ? "null" : obs.getClass().getSimpleName()));
        }
        return new HerReplayBuffer(
            bufferSize,
            (Dict) obs,
            env.getActionSpace(),
            env,
            new Device("cpu"),
            env.getNumEnvs(),
            false,    // optimize_memory_usage (must be false for HER)
            true,     // handle_timeout_termination
            nSampledGoal,
            goalStrategy,
            false     // copy_info_dict
        );
    }

    /**
     * Validate that the env's observation space has the HER-required keys.
     *
     * @return {@code true} iff the obs space is a {@link Dict} containing
     *         {@code observation}, {@code achieved_goal}, {@code desired_goal}.
     */
    public static boolean isCompatible(VecEnv env) {
        Space<?> obs = env.getObservationSpace();
        if (!(obs instanceof Dict)) return false;
        Dict dict = (Dict) obs;
        java.util.Map<String, ?> spaces = dict.getSpaces();
        return spaces.containsKey("observation")
            && spaces.containsKey("achieved_goal")
            && spaces.containsKey("desired_goal");
    }
}