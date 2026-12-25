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
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Skips the N-th frame (observation) and returns the max values between the
 * two last observations.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_observation.py}
 * {@code class MaxAndSkipObservation}:</p>
 *
 * <pre>{@code
 * class MaxAndSkipObservation(gym.Wrapper[WrapperObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, skip=4):
 *         gym.utils.RecordConstructorArgs.__init__(self, skip=skip)
 *         gym.Wrapper.__init__(self, env)
 *         if not np.issubdtype(type(skip), np.integer):
 *             raise TypeError(...)
 *         if skip < 2:
 *             raise ValueError(...)
 *         if env.observation_space.shape is None:
 *             raise ValueError("The observation space must have the shape attribute.")
 *         self._skip = skip
 *         self._obs_buffer = np.zeros((2, *env.observation_space.shape), dtype=env.observation_space.dtype)
 *
 *     def step(self, action):
 *         total_reward = 0.0
 *         terminated = truncated = False
 *         info = {}
 *         for i in range(self._skip):
 *             obs, reward, terminated, truncated, info = self.env.step(action)
 *             self._obs_buffer[i % 2] = obs
 *             if i == 0:
 *                 self._obs_buffer[1] = obs
 *             total_reward += float(reward)
 *             if terminated or truncated:
 *                 break
 *         max_frame = np.max(self._obs_buffer, axis=0)
 *         return max_frame, total_reward, terminated, truncated, info
 * }</pre>
 *
 * <p>★ Note ★ — if the episode terminates or is truncated before {@code skip}
 * steps, the maximum is taken over the last two observations received during
 * that call.  If only one step is taken, that step's observation is returned
 * unchanged.</p>
 *
 * <p>★ Note ★ — this wrapper is based on the wrapper from
 * <a href="https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/atari_wrappers.html#MaxAndSkipEnv">
 * Stable-Baselines3</a>.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class MaxAndSkipObservation<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The number of frames to skip. */
    private final int skip;

    /** The two-frame observation buffer. */
    private final float[][] obsBuffer;

    /**
     * Create a max-and-skip observation wrapper.
     *
     * @param env the environment to wrap
     * @param skip the number of frames to skip (must be at least 2)
     * @throws IllegalArgumentException if {@code skip} is less than 2
     */
    @SuppressWarnings("unchecked")
    public MaxAndSkipObservation(Env<ObsType, ActType> env, int skip) {
        super(env);
        if (skip < 2) {
            throw new IllegalArgumentException(
                    "The skip value needs to be equal or greater than two, actual value: " + skip);
        }
        this.skip = skip;
        long[] shape = env.getObservationSpace().getShape();
        if (shape == null || shape.length == 0) {
            throw new IllegalArgumentException("The observation space must have the shape attribute.");
        }
        int dim = 1;
        for (long s : shape) {
            dim *= (int) s;
        }
        this.obsBuffer = new float[][] {new float[dim], new float[dim]};
        recordConstructorArgs("skip", skip);
    }

    /**
     * Create a max-and-skip observation wrapper with the default skip of 4.
     *
     * @param env the environment to wrap
     */
    public MaxAndSkipObservation(Env<ObsType, ActType> env) {
        this(env, 4);
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<ObsType> step(ActType action) {
        double totalReward = 0.0;
        boolean terminated = false;
        boolean truncated = false;
        StepResult<ObsType> result = null;
        for (int i = 0; i < skip; i++) {
            result = env.step(action);
            copyInto(result.observation(), obsBuffer[i % 2]);
            if (i == 0) {
                // A one-step episode ending must not include a previous frame.
                copyInto(result.observation(), obsBuffer[1]);
            }
            totalReward += result.reward();
            terminated = result.terminated();
            truncated = result.truncated();
            if (terminated || truncated) {
                break;
            }
        }
        float[] maxFrame = new float[obsBuffer[0].length];
        for (int i = 0; i < maxFrame.length; i++) {
            maxFrame[i] = Math.max(obsBuffer[0][i], obsBuffer[1][i]);
        }
        return result.withObservation((ObsType) (Object) maxFrame).withReward(totalReward);
    }

    /**
     * Get the configured skip.
     *
     * @return the number of skipped frames
     */
    public int getSkip() {
        return skip;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("skip".equals(name)) {
            return skip;
        }
        return super.localWrapperAttr(name);
    }

    /**
     * Copy an observation into a flat float buffer.
     *
     * @param observation the observation
     * @param target the target buffer
     */
    private static void copyInto(Object observation, float[] target) {
        if (observation instanceof float[]) {
            float[] f = (float[]) observation;
            System.arraycopy(f, 0, target, 0, Math.min(f.length, target.length));
        }
    }
}
