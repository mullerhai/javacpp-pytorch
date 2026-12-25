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
package org.bytedeco.pytorch.rl.gymnasium.wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.error.InvalidBound;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.utils.RunningMeanStd;

/**
 * Normalizes immediate rewards such that their exponential moving average has
 * an approximately fixed variance.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_reward.py}
 * {@code class NormalizeReward}:</p>
 *
 * <pre>{@code
 * class NormalizeReward(
 *     gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs
 * ):
 *     def __init__(self, env, gamma=0.99, epsilon=1e-8):
 *         if not 0 <= gamma <= 1:
 *             raise InvalidBound(f"`gamma` should be in the interval [0, 1]. Received {gamma}")
 *         if not np.isfinite(epsilon) or epsilon <= 0:
 *             raise InvalidBound(f"`epsilon` should be strictly positive and finite. Received {epsilon}")
 *         gym.utils.RecordConstructorArgs.__init__(self, gamma=gamma, epsilon=epsilon)
 *         gym.Wrapper.__init__(self, env)
 *         self.return_rms = RunningMeanStd(shape=())
 *         self.discounted_reward = np.array([0.0])
 *         self.gamma = gamma
 *         self.epsilon = epsilon
 *         self._update_running_mean = True
 *
 *     @property
 *     def update_running_mean(self) -> bool:
 *         return self._update_running_mean
 *
 *     @update_running_mean.setter
 *     def update_running_mean(self, setting: bool):
 *         self._update_running_mean = setting
 *
 *     def step(self, action):
 *         obs, reward, terminated, truncated, info = super().step(action)
 *         self.discounted_reward = self.discounted_reward * self.gamma * (1 - terminated) + float(reward)
 *         if self._update_running_mean:
 *             self.return_rms.update(self.discounted_reward)
 *         normalized_reward = reward / np.sqrt(self.return_rms.var + self.epsilon)
 *         return obs, normalized_reward, terminated, truncated, info
 * }</pre>
 *
 * <p>★ Important ★ — upstream divides the reward by
 * {@code sqrt(var + epsilon)} <b>without</b> subtracting the mean, following
 * <a href="https://github.com/openai/baselines/issues/538">openai/baselines#538</a>.
 * The previous Java port subtracted the mean, which produced different
 * numbers from Python for the same trajectory.</p>
 *
 * <p>★ Important ★ — the discounted reward is reset to zero when the episode
 * terminates ({@code terminated}), but <b>not</b> when it is truncated.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class NormalizeReward<ObsType, ActType> extends TransformReward<ObsType, ActType> {

    /** The running statistics of the discounted return. */
    private final RunningMeanStd returnRms;

    /** The discount factor used by the exponential moving average. */
    private final double gamma;

    /** The stability parameter added under the square root. */
    private final double epsilon;

    /** Whether the running statistics keep being updated. */
    private boolean updateRunningMean = true;

    /** The exponentially discounted reward accumulator. */
    private double discountedReward = 0.0;

    /**
     * Create a normalize reward wrapper.
     *
     * @param env the environment to wrap
     * @param gamma the discount factor, in {@code [0, 1]}
     * @param epsilon the stability parameter (must be finite and positive)
     * @throws InvalidBound if {@code gamma} is outside {@code [0, 1]} or
     *                      {@code epsilon} is not finite and strictly positive
     */
    public NormalizeReward(Env<ObsType, ActType> env, double gamma, double epsilon) {
        super(env);
        if (gamma < 0.0 || gamma > 1.0) {
            throw new InvalidBound("`gamma` should be in the interval [0, 1]. Received " + gamma);
        }
        if (!Double.isFinite(epsilon) || epsilon <= 0) {
            throw new InvalidBound("`epsilon` should be strictly positive and finite. Received " + epsilon);
        }
        this.gamma = gamma;
        this.epsilon = epsilon;
        this.returnRms = new RunningMeanStd(1e-4, new long[0]);
        recordConstructorArgs("gamma", gamma, "epsilon", epsilon);
    }

    /**
     * Create a normalize reward wrapper with the upstream defaults.
     *
     * @param env the environment to wrap
     */
    public NormalizeReward(Env<ObsType, ActType> env) {
        this(env, 0.99, 1e-8);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        StepResult<ObsType> result = env.step(action);
        double reward = result.reward();
        boolean terminated = result.terminated();

        // Using the `discounted_reward` rather than `reward` makes no sense
        // but for backward compatibility, it is being kept.
        discountedReward = discountedReward * gamma * (1.0 - (terminated ? 1.0 : 0.0)) + reward;
        if (updateRunningMean) {
            returnRms.update(new double[][]{{discountedReward}});
        }

        double[] var = returnRms.getVar();
        double v = var.length > 0 ? var[0] : 1.0;
        double normalized = reward / Math.sqrt(v + epsilon);
        return result.withReward(normalized);
    }

    /**
     * Whether the running statistics keep being updated.
     *
     * @return {@code true} if the statistics are updated on every step
     */
    public boolean isUpdateRunningMean() {
        return updateRunningMean;
    }

    /**
     * Freeze or resume the running statistics.
     *
     * @param setting {@code true} to keep updating, {@code false} to freeze
     */
    public void setUpdateRunningMean(boolean setting) {
        this.updateRunningMean = setting;
    }

    /**
     * The running statistics of the discounted return.
     *
     * @return the running mean / variance tracker
     */
    public RunningMeanStd getReturnRms() {
        return returnRms;
    }

    /**
     * The exponentially discounted reward accumulator.
     *
     * @return the discounted reward
     */
    public double getDiscountedReward() {
        return discountedReward;
    }

    /**
     * Set the exponentially discounted reward accumulator.
     *
     * @param discountedReward the new discounted reward
     */
    public void setDiscountedReward(double discountedReward) {
        this.discountedReward = discountedReward;
    }

    /**
     * Get the discount factor.
     *
     * @return the gamma
     */
    public double getGamma() {
        return gamma;
    }

    /**
     * Get the stability parameter.
     *
     * @return the epsilon
     */
    public double getEpsilon() {
        return epsilon;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        switch (name) {
            case "update_running_mean":
                return updateRunningMean;
            case "return_rms":
                return returnRms;
            case "discounted_reward":
                return discountedReward;
            case "gamma":
                return gamma;
            case "epsilon":
                return epsilon;
            default:
                return super.localWrapperAttr(name);
        }
    }
}
