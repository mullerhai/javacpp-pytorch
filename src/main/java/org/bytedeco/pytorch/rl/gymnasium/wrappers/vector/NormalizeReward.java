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
package org.bytedeco.pytorch.rl.gymnasium.wrappers.vector;

import java.util.Arrays;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorRewardWrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.RunningMeanStd;

/**
 * Normalizes the rewards of a vectorized environment by the running mean
 * reward and its variance.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/vector/stateful_reward.py}
 * {@code class NormalizeReward}:</p>
 *
 * <pre>{@code
 * class NormalizeReward(VectorWrapper):
 *     def __init__(self, env, gamma=0.99, epsilon=1e-8):
 *         if not 0 <= gamma <= 1:
 *             raise InvalidBound(f"`gamma` should be in the interval [0, 1]. Received {gamma}")
 *         if not np.isfinite(epsilon) or epsilon <= 0:
 *             raise InvalidBound(f"`epsilon` should be strictly positive and finite. Received {epsilon}")
 *
 *         self.return_rms = RunningMeanStd(shape=())
 *         self.accumulated_reward = np.zeros((self.num_envs,), dtype=np.float32)
 *         self.gamma = gamma
 *         self.epsilon = epsilon
 *         self._update_running_mean = True
 *         self._prev_dones = np.zeros((self.num_envs,), dtype=np.float32)
 *         self._autoreset_mode = self.env.metadata.get(
 *             "autoreset_mode", AutoresetMode.NEXT_STEP
 *         )
 *
 *     @property
 *     def update_running_mean(self) -> bool:
 *         return self._update_running_mean
 *
 *     @update_running_mean.setter
 *     def update_running_mean(self, setting: bool) -> None:
 *         self._update_running_mean = setting
 *
 *     def reset(self, *, seed=None, options=None):
 *         if options is not None and "reset_mask" in options:
 *             reset_mask = options["reset_mask"]
 *             self.accumulated_reward[reset_mask] = 0
 *             self._prev_dones[reset_mask] = 0
 *         else:
 *             self.accumulated_reward[:] = 0
 *             self._prev_dones[:] = 0
 *         return super().reset(seed=seed, options=options)
 *
 *     def step(self, actions):
 *         obs, reward, terminated, truncated, info = super().step(actions)
 *         # SAME_STEP resets inside the terminating step, so the following step is
 *         # already the first step of a new episode and must update statistics.
 *         # NEXT_STEP / DISABLED still skip the autoreset step after a done.
 *         if self._autoreset_mode == AutoresetMode.SAME_STEP:
 *             active = np.ones((self.num_envs,), dtype=bool)
 *         else:
 *             active = ~self._prev_dones.astype(bool)
 *         self.accumulated_reward[active] = (
 *             self.accumulated_reward[active] * self.gamma * (1 - terminated[active])
 *             + reward[active]
 *         )
 *         if self._update_running_mean and np.any(active):
 *             self.return_rms.update(self.accumulated_reward[active])
 *         self._prev_dones = np.logical_or(terminated, truncated).astype(np.float32)
 *         if self._autoreset_mode == AutoresetMode.SAME_STEP:
 *             self.accumulated_reward[self._prev_dones.astype(bool)] = 0
 *         return (
 *             obs,
 *             reward / np.sqrt(self.return_rms.var + self.epsilon),
 *             terminated,
 *             truncated,
 *             info,
 *         )
 *
 *     def normalize(self, reward):
 *         """Normalizes the rewards with the running mean rewards and their variance."""
 *         if self._update_running_mean:
 *             self.return_rms.update(self.accumulated_reward)
 *         return reward / np.sqrt(self.return_rms.var + self.epsilon)
 * }</pre>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class NormalizeReward<ObsType, ActType>
        extends VectorRewardWrapper<ObsType, ActType> {

    /** The discount factor of the exponential moving average. */
    private final double gamma;

    /** The epsilon added under the square root to keep the division away from zero. */
    private final double epsilon;

    /** The running statistics of the discounted return. */
    private final RunningMeanStd returnRms;

    /** The discounted return accumulated per sub-environment. */
    private final double[] accumulatedReward;

    /** Whether the running mean is updated on every step. */
    private boolean updateRunningMean = true;

    /** The sub-environments that were done on the previous step. */
    private boolean[] prevDones;

    /**
     * Create a vector normalize-reward wrapper.
     *
     * @param env     the vector environment to wrap
     * @param gamma   the discount factor, in {@code [0, 1]}
     * @param epsilon a strictly positive, finite constant
     */
    public NormalizeReward(VectorEnv<ObsType, ActType> env, double gamma, double epsilon) {
        super(env);
        // The exponential moving average multiplies the accumulator by `gamma` on
        // every step, so a value above one makes it diverge instead of converging,
        // and a negative one alternates its sign.
        if (!(gamma >= 0.0 && gamma <= 1.0)) {
            throw new org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound(
                    "`gamma` should be in the interval [0, 1]. Received " + gamma);
        }
        // `epsilon` is added under the square root to keep the division away from
        // zero, so a non-positive value defeats its purpose and, once it exceeds
        // the variance, silently turns every normalized reward into NaN.
        if (!Double.isFinite(epsilon) || epsilon <= 0.0) {
            throw new org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound(
                    "`epsilon` should be strictly positive and finite. Received " + epsilon);
        }
        this.gamma = gamma;
        this.epsilon = epsilon;
        this.returnRms = new RunningMeanStd(1e-4, new long[0]);
        this.accumulatedReward = new double[env.getNumEnvs()];
        this.prevDones = new boolean[env.getNumEnvs()];
    }

    /**
     * Create a vector normalize-reward wrapper with the upstream defaults.
     *
     * @param env the vector environment to wrap
     */
    public NormalizeReward(VectorEnv<ObsType, ActType> env) {
        this(env, 0.99, 1e-8);
    }

    /**
     * Whether the running mean calculation is frozen.
     *
     * @return {@code true} when the running mean is updated
     */
    public boolean isUpdateRunningMean() {
        return updateRunningMean;
    }

    /**
     * Freeze or continue the running mean calculation.
     *
     * @param setting {@code true} to keep updating the running mean
     */
    public void setUpdateRunningMean(boolean setting) {
        this.updateRunningMean = setting;
    }

    /**
     * The discount factor of the exponential moving average.
     *
     * @return gamma
     */
    public double getGamma() {
        return gamma;
    }

    /**
     * The epsilon added under the square root.
     *
     * @return epsilon
     */
    public double getEpsilon() {
        return epsilon;
    }

    /**
     * The running statistics of the discounted return.
     *
     * @return the running mean / variance tracker
     */
    public RunningMeanStd getReturnRms() {
        return returnRms;
    }

    @Override
    public ObsType[] reset(int seed, Options options) {
        boolean[] mask = resetMask(options);
        if (mask != null) {
            for (int i = 0; i < prevDones.length && i < mask.length; i++) {
                if (mask[i]) {
                    accumulatedReward[i] = 0.0;
                    prevDones[i] = false;
                }
            }
        } else {
            Arrays.fill(accumulatedReward, 0.0);
            Arrays.fill(prevDones, false);
        }
        return env.reset(seed, options);
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);

        double[] reward = result.rewards();
        boolean[] terminated = result.terminations();
        boolean[] truncated = result.truncations();
        int n = Math.min(reward.length, accumulatedReward.length);

        // SAME_STEP resets inside the terminating step, so the following step is
        // already the first step of a new episode and must update statistics.
        // NEXT_STEP / DISABLED still skip the autoreset step after a done.
        boolean[] active = new boolean[n];
        if (getAutoresetMode() == AutoresetMode.SAME_STEP) {
            Arrays.fill(active, true);
        } else {
            for (int i = 0; i < n; i++) {
                active[i] = !prevDones[i];
            }
        }

        boolean anyActive = false;
        for (int i = 0; i < n; i++) {
            if (active[i]) {
                anyActive = true;
                double term = terminated != null && i < terminated.length && terminated[i] ? 1.0 : 0.0;
                accumulatedReward[i] = accumulatedReward[i] * gamma * (1.0 - term) + reward[i];
            }
        }

        if (updateRunningMean && anyActive) {
            double[][] activeRewards = new double[n][1];
            int k = 0;
            for (int i = 0; i < n; i++) {
                if (active[i]) {
                    activeRewards[k++][0] = accumulatedReward[i];
                }
            }
            returnRms.update(activeRewards);
        }

        for (int i = 0; i < n; i++) {
            boolean done = (terminated != null && i < terminated.length && terminated[i])
                    || (truncated != null && i < truncated.length && truncated[i]);
            prevDones[i] = done;
        }

        if (getAutoresetMode() == AutoresetMode.SAME_STEP) {
            // The done sub-environments have already been reset; start a new
            // return immediately rather than carrying the previous episode.
            for (int i = 0; i < n; i++) {
                if (prevDones[i]) {
                    accumulatedReward[i] = 0.0;
                }
            }
        }

        double scale = 1.0 / Math.sqrt(returnRms.getVar()[0] + epsilon);
        double[] normalized = new double[reward.length];
        for (int i = 0; i < reward.length; i++) {
            normalized[i] = reward[i] * scale;
        }

        return new VectorStepResult<>(result.observations(), normalized,
                result.terminations(), result.truncations(), result.infos());
    }

    /**
     * Python's {@code normalize(reward)} — normalizes a reward with the running
     * mean rewards and their variance.
     *
     * <pre>{@code
     * def normalize(self, reward):
     *     if self._update_running_mean:
     *         self.return_rms.update(self.accumulated_reward)
     *     return reward / np.sqrt(self.return_rms.var + self.epsilon)
     * }</pre>
     *
     * @param reward the reward to normalize
     * @return the normalized reward
     */
    public double normalize(double reward) {
        if (updateRunningMean) {
            returnRms.update(new double[][]{accumulatedReward.clone()});
        }
        return reward / Math.sqrt(returnRms.getVar()[0] + epsilon);
    }

    /**
     * Normalize a whole batch of rewards.
     *
     * @param rewards the rewards to normalize
     * @return the normalized rewards
     */
    public double[] normalize(double[] rewards) {
        double[] out = new double[rewards.length];
        for (int i = 0; i < rewards.length; i++) {
            out[i] = normalize(rewards[i]);
        }
        return out;
    }

    /**
     * The discounted return accumulated per sub-environment.
     *
     * @return a copy of the accumulated rewards
     */
    public double[] getAccumulatedReward() {
        return accumulatedReward.clone();
    }

    /**
     * Extract the {@code reset_mask} option, if present.
     *
     * @param options the reset options
     * @return the mask, or {@code null} if the option is absent
     */
    private static boolean[] resetMask(Options options) {
        if (options == null) {
            return null;
        }
        Object mask = options.get("reset_mask");
        if (mask instanceof boolean[]) {
            return (boolean[]) mask;
        }
        return null;
    }
}
