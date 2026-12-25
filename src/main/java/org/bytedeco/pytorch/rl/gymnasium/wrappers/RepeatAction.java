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

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Repeats the given action for {@code numRepeats} steps, accumulating the
 * reward.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/stateful_action.py}
 * {@code class RepeatAction}:</p>
 *
 * <pre>{@code
 * class RepeatAction(gym.Wrapper[ObsType, ActType, ObsType, ActType], gym.utils.RecordConstructorArgs):
 *     def __init__(self, env, num_repeats):
 *         if not np.issubdtype(type(num_repeats), np.integer):
 *             raise TypeError(...)
 *         if num_repeats < 1:
 *             raise ValueError(...)
 *         gym.utils.RecordConstructorArgs.__init__(self, num_repeats=num_repeats)
 *         gym.Wrapper.__init__(self, env)
 *         self.num_repeats = num_repeats
 *
 *     def step(self, action):
 *         total_reward = 0.0
 *         terminated = truncated = False
 *         info = {}
 *         for _ in range(self.num_repeats):
 *             obs, reward, terminated, truncated, info = self.env.step(action)
 *             total_reward += float(reward)
 *             if terminated or truncated:
 *                 break
 *         return obs, total_reward, terminated, truncated, info
 * }</pre>
 *
 * <p>★ Note ★ — unlike {@code StickyAction}, which <i>stochastically</i>
 * replaces the agent's action with the <i>previous</i> action,
 * {@code RepeatAction} <i>deterministically</i> executes the <i>current</i>
 * action multiple times and returns the accumulated reward together with the
 * final observation.  If the episode terminates or is truncated during the
 * repetition, the loop stops early.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class RepeatAction<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The number of times each action is repeated. */
    private final int numRepeats;

    /**
     * Create a repeat action wrapper.
     *
     * @param env the environment to wrap
     * @param numRepeats the number of times to repeat each action
     * @throws IllegalArgumentException if {@code numRepeats} is less than one
     */
    public RepeatAction(Env<ObsType, ActType> env, int numRepeats) {
        super(env);
        if (numRepeats < 1) {
            throw new IllegalArgumentException(
                    "The num_repeats value needs to be equal or greater than one, actual value: " + numRepeats);
        }
        this.numRepeats = numRepeats;
        recordConstructorArgs("num_repeats", numRepeats);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        double totalReward = 0.0;
        boolean terminated = false;
        boolean truncated = false;
        StepResult<ObsType> result = null;
        Map<String, Object> info = new LinkedHashMap<>();
        for (int i = 0; i < numRepeats; i++) {
            result = env.step(action);
            totalReward += result.reward();
            terminated = result.terminated();
            truncated = result.truncated();
            info = result.info();
            if (terminated || truncated) {
                break;
            }
        }
        return new StepResult<>(result.observation(), totalReward, terminated, truncated, info);
    }

    /**
     * The number of times each action is repeated.
     *
     * @return the repeat count
     */
    public int getNumRepeats() {
        return numRepeats;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("num_repeats".equals(name)) {
            return numRepeats;
        }
        return super.localWrapperAttr(name);
    }
}
