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
 * InvertedDoublePendulum-v2 — the legacy double inverted pendulum.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/inverted_double_pendulum_v2.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v2} generation is <b>byte-for-byte
 * identical</b> to {@code InvertedDoublePendulum-v4}: the only change was
 * the migration from the {@code mujoco_py} API to the {@code mujoco} API.
 * This class therefore reuses the {@link InvertedDoublePendulumEnv}
 * implementation with the v4 semantics.</p>
 *
 * <pre>{@code
 * def step(self, action):
 *     self.do_simulation(action, self.frame_skip)
 *     ob = self._get_obs()
 *     x, _, y = self.sim.data.site_xpos[0]
 *     dist_penalty = 0.01 * x**2 + (y - 2) ** 2
 *     v1, v2 = self.sim.data.qvel[1:3]
 *     vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
 *     alive_bonus = 10
 *     r = alive_bonus - dist_penalty - vel_penalty
 *     terminated = bool(y <= 1)
 *     return ob, r, terminated, False, {}
 * }</pre>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class InvertedDoublePendulumV2Env extends InvertedDoublePendulumEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public InvertedDoublePendulumV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v2 generation is identical to v4 (11
        //   observation entries, the constant alive bonus of 10).
        super(renderMode, spec, false);
    }
}
