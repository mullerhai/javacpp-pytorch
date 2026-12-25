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

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;

/**
 * The wrapped environment is automatically reset when a terminated or
 * truncated state is reached.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium/wrappers/common.py} {@code class Autoreset}:</p>
 *
 * <pre>{@code
 * class Autoreset(gym.Wrapper):
 *     def __init__(self, env, autoreset_mode=AutoresetMode.NEXT_STEP):
 *         self.autoreset_mode = AutoresetMode(autoreset_mode)
 *         if self.autoreset_mode == AutoresetMode.DISABLED:
 *             raise ValueError("`Autoreset` doesn't support `AutoresetMode.DISABLED`, ...")
 *         self.metadata = {**env.metadata, "autoreset_mode": self.autoreset_mode}
 *         self.autoreset = False
 *
 *     def reset(self, *, seed=None, options=None):
 *         self.autoreset = False
 *         return super().reset(seed=seed, options=options)
 *
 *     def step(self, action):
 *         if self.autoreset_mode == AutoresetMode.SAME_STEP:
 *             obs, reward, terminated, truncated, info = self.env.step(action)
 *             if terminated or truncated:
 *                 final_obs, final_info = obs, info
 *                 obs, info = self.env.reset()
 *                 info = {**info, "final_obs": final_obs, "final_info": final_info}
 *             return obs, reward, terminated, truncated, info
 *
 *         if self.autoreset:
 *             obs, info = self.env.reset()
 *             reward, terminated, truncated = 0.0, False, False
 *         else:
 *             obs, reward, terminated, truncated, info = self.env.step(action)
 *
 *         self.autoreset = terminated or truncated
 *         return obs, reward, terminated, truncated, info
 * }</pre>
 *
 * <p>Two modes are supported, mirroring the vector autoreset API:</p>
 *
 * <ul>
 *   <li>{@link AutoresetMode#NEXT_STEP} — on the step <i>after</i> an
 *       episode terminates or truncates, the environment is reset;</li>
 *   <li>{@link AutoresetMode#SAME_STEP} — on the step <i>that</i> an episode
 *       terminates or truncates, the environment is reset, returning the
 *       reset observation and info with the episode's final observation and
 *       info in {@code info["final_obs"]} and {@code info["final_info"]}.</li>
 * </ul>
 *
 * <p>The autoreset mode is added to the environment metadata as
 * {@code "autoreset_mode"}.</p>
 *
 * @param <ObsType> Observation type
 * @param <ActType> Action type
 */
public class AutoresetWrapper<ObsType, ActType> extends Wrapper<ObsType, ActType> {

    /** The autoreset mode. */
    private final AutoresetMode autoresetMode;

    /** Whether the next step should be an autoreset step. */
    private boolean autoreset = false;

    /**
     * Create an Autoreset wrapper with the default {@code NEXT_STEP} mode.
     *
     * @param env the environment to wrap
     */
    public AutoresetWrapper(Env<ObsType, ActType> env) {
        this(env, AutoresetMode.NEXT_STEP);
    }

    /**
     * Create an Autoreset wrapper.
     *
     * @param env the environment to wrap
     * @param autoresetMode the autoreset mode
     * @throws IllegalArgumentException if the mode is {@code DISABLED}
     */
    public AutoresetWrapper(Env<ObsType, ActType> env, AutoresetMode autoresetMode) {
        super(env);
        if (autoresetMode == null) {
            throw new IllegalArgumentException("autoresetMode cannot be null");
        }
        if (autoresetMode == AutoresetMode.DISABLED) {
            throw new IllegalArgumentException("`Autoreset` doesn't support `AutoresetMode.DISABLED`, "
                    + "expected `AutoresetMode.NEXT_STEP` or `AutoresetMode.SAME_STEP`");
        }
        this.autoresetMode = autoresetMode;

        // Add the autoreset mode to the environment metadata.
        Map<String, Object> metadata = new HashMap<>();
        if (env.getMetadata() != null) {
            metadata.putAll(env.getMetadata());
        }
        metadata.put("autoreset_mode", autoresetMode.getValue());
        setMetadata(metadata);
    }

    @Override
    public ObsResult<ObsType> reset(int seed, Options options) {
        autoreset = false;
        return env.reset(seed, options);
    }

    @Override
    public StepResult<ObsType> step(ActType action) {
        if (autoresetMode == AutoresetMode.SAME_STEP) {
            StepResult<ObsType> result = env.step(action);
            if (result.terminated() || result.truncated()) {
                ObsType finalObs = result.observation();
                Map<String, Object> finalInfo = result.info();
                ObsResult<ObsType> resetResult = env.reset(-1, null);
                Map<String, Object> info = new HashMap<>(resetResult.info());
                info.put("final_obs", finalObs);
                info.put("final_info", finalInfo);
                return new StepResult<>(resetResult.observation(), result.reward(),
                        result.terminated(), result.truncated(), info);
            }
            return result;
        }

        // NEXT_STEP
        if (autoreset) {
            ObsResult<ObsType> resetResult = env.reset(-1, null);
            autoreset = false;
            return new StepResult<>(resetResult.observation(), 0.0, false, false, resetResult.info());
        }
        StepResult<ObsType> result = env.step(action);
        autoreset = result.terminated() || result.truncated();
        return result;
    }

    /**
     * The autoreset mode of this wrapper.
     *
     * <p>★ Python parity ★ — the {@code autoreset_mode} attribute.</p>
     *
     * @return the autoreset mode
     */
    public AutoresetMode getAutoresetMode() {
        return autoresetMode;
    }

    /**
     * Whether the next step will be an autoreset step.
     *
     * @return {@code true} if the environment is about to be reset
     */
    public boolean isAutoreset() {
        return autoreset;
    }

    @Override
    protected Object localWrapperAttr(String name) {
        if ("autoreset".equals(name)) {
            return autoreset;
        }
        if ("autoreset_mode".equals(name)) {
            return autoresetMode.getValue();
        }
        return super.localWrapperAttr(name);
    }
}
