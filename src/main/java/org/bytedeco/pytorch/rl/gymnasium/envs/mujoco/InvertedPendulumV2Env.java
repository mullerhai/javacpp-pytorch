/*
 * Copyright (C) 2024-2025 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.mujoco;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;

/**
 * InvertedPendulum-v2 — the legacy inverted pendulum.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/inverted_pendulum_v2.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v2} generation is <b>byte-for-byte
 * identical</b> to {@code InvertedPendulum-v4}: the only change was the
 * migration from the {@code mujoco_py} API to the {@code mujoco} API.
 * This class therefore reuses the {@link InvertedPendulumEnv}
 * implementation with the v4 semantics.</p>
 *
 * <pre>{@code
 * def step(self, a):
 *     reward = 1.0
 *     self.do_simulation(a, self.frame_skip)
 *     ob = self._get_obs()
 *     terminated = bool(not np.isfinite(ob).all() or (np.abs(ob[1]) > 0.2))
 *     return ob, reward, terminated, False, {}
 * }</pre>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class InvertedPendulumV2Env extends InvertedPendulumEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public InvertedPendulumV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v2 generation always grants the reward of
        //   1.0 (that is the v4 behaviour; v5 grants 0 on the terminating
        //   step).
        super(renderMode, spec, false);
    }
}
