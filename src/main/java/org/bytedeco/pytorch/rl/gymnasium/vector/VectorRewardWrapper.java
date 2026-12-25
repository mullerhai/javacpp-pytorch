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

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Options;

/**
 * Wraps a vectorized environment to allow a modular transformation of the
 * rewards.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/vector/vector_env.py}
 * {@code class VectorRewardWrapper}:</p>
 *
 * <pre>{@code
 * class VectorRewardWrapper(VectorWrapper[ObsType, ActType, ObsType, ActType, ArrayType]):
 *     def __init__(self, env):
 *         super().__init__(env)
 *         self._autoreset_mode = self.env.metadata.get(
 *             "autoreset_mode", AutoresetMode.NEXT_STEP)
 *         self._prev_dones = np.zeros((self.num_envs,), dtype=np.bool_)
 *
 *     def reset(self, *, seed=None, options=None):
 *         if options is not None and "reset_mask" in options:
 *             self._prev_dones[options["reset_mask"]] = False
 *         else:
 *             self._prev_dones = np.zeros((self.num_envs,), dtype=np.bool_)
 *         return self.env.reset(seed=seed, options=options)
 *
 *     def step(self, actions):
 *         observations, rewards, terminations, truncations, infos = self.env.step(actions)
 *         transformed_rewards = self.rewards(rewards)
 *         if self._autoreset_mode != AutoresetMode.NEXT_STEP:
 *             return observations, transformed_rewards, terminations, truncations, infos
 *         if np.any(self._prev_dones):
 *             transformed_rewards = np.where(self._prev_dones, rewards, transformed_rewards)
 *         self._prev_dones = np.logical_or(terminations, truncations)
 *         return observations, transformed_rewards, terminations, truncations, infos
 *
 *     def rewards(self, rewards):
 *         raise NotImplementedError
 * }</pre>
 *
 * <p>★ Key behaviour ★ — with next-step autoreset, the reward of a
 * sub-environment's autoreset step is <b>not</b> an environment reward, so it
 * is returned unmodified.  This is equivalent to applying the wrapper to each
 * sub-environment individually, and is what makes a reward-shaping wrapper
 * behave identically in the single-environment and vectorized cases.</p>
 *
 * @param <ObsType> the observation type
 * @param <ActType> the action type
 */
public class VectorRewardWrapper<ObsType, ActType>
        extends VectorWrapper<ObsType, ActType, ObsType, ActType> {

    /** The autoreset mode of the wrapped environment. */
    private final AutoresetMode autoresetMode;

    /**
     * The sub-environments that were done on the previous step.
     *
     * <p>★ Python parity ★ — upstream's {@code _prev_dones}.</p>
     */
    private boolean[] prevDones;

    /**
     * Create a vector reward wrapper.
     *
     * @param env the vector environment to wrap
     */
    public VectorRewardWrapper(VectorEnv<ObsType, ActType> env) {
        super(env);
        Map<String, Object> metadata = env.getMetadata();
        Object mode = metadata == null ? null : metadata.get("autoreset_mode");
        this.autoresetMode = mode == null ? AutoresetMode.NEXT_STEP : AutoresetMode.fromValue(String.valueOf(mode));
        this.prevDones = new boolean[env.getNumEnvs()];
    }

    @Override
    public ObsType[] reset(int seed, Options options) {
        // ★ Python parity — upstream honours a `reset_mask` option, which
        //   clears the "previously done" flags of the masked sub-environments
        //   instead of clearing all of them.
        boolean[] mask = resetMask(options);
        if (mask != null) {
            for (int i = 0; i < prevDones.length && i < mask.length; i++) {
                if (mask[i]) {
                    prevDones[i] = false;
                }
            }
        } else {
            java.util.Arrays.fill(prevDones, false);
        }
        return env.reset(seed, options);
    }

    @Override
    public VectorStepResult<ObsType> step(ActType[] actions) {
        VectorStepResult<ObsType> result = env.step(actions);

        double[] transformed = rewards(result.rewards());
        if (autoresetMode != AutoresetMode.NEXT_STEP) {
            return new VectorStepResult<>(result.observations(), transformed,
                    result.terminations(), result.truncations(), result.infos());
        }

        // ★ Python parity — the autoreset step's reward is not an environment
        //   reward and is therefore returned unmodified.
        boolean anyPrevDones = false;
        for (boolean done : prevDones) {
            if (done) {
                anyPrevDones = true;
                break;
            }
        }
        if (anyPrevDones) {
            for (int i = 0; i < transformed.length && i < prevDones.length; i++) {
                if (prevDones[i]) {
                    transformed[i] = result.rewards()[i];
                }
            }
        }
        for (int i = 0; i < prevDones.length; i++) {
            prevDones[i] = i < result.terminations().length && result.terminations()[i]
                    || i < result.truncations().length && result.truncations()[i];
        }

        return new VectorStepResult<>(result.observations(), transformed,
                result.terminations(), result.truncations(), result.infos());
    }

    /**
     * Transform the rewards before returning them.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code VectorRewardWrapper.rewards}.</p>
     *
     * @param rewards the batched rewards
     * @return the transformed rewards
     */
    public double[] rewards(double[] rewards) {
        throw new UnsupportedOperationException(
                getClass().getSimpleName() + " must override rewards(...)");
    }

    /**
     * The autoreset mode of the wrapped environment.
     *
     * @return the autoreset mode
     */
    public AutoresetMode getAutoresetMode() {
        return autoresetMode;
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
