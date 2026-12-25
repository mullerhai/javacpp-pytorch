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
 * Reacher-v2 — the legacy reaching task.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/reacher_v2.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v2} generation differs from
 * {@code Reacher-v4} in exactly one place: the distance reward is measured
 * <b>before</b> the physics step.  Everything else (the observation
 * layout, the reset procedure, the reward weights) is identical.</p>
 *
 * <pre>{@code
 * def step(self, a):
 *     vec = self.get_body_com("fingertip") - self.get_body_com("target")
 *     reward_dist = -np.linalg.norm(vec)
 *     reward_ctrl = -np.square(a).sum()
 *     reward = reward_dist + reward_ctrl
 *     self.do_simulation(a, self.frame_skip)
 *     ob = self._get_obs()
 *     return (ob, reward, False, False,
 *             dict(reward_dist=reward_dist, reward_ctrl=reward_ctrl))
 * }</pre>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class ReacherV2Env extends ReacherEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public ReacherV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v2 generation measures the distance
        //   reward *before* the physics step (the v4 behaviour) and uses
        //   the 11-entry observation.
        super(renderMode, spec,
                1.0,   // reward distance weight
                1.0,   // reward control weight
                true,  // ★ the distance reward uses the pre-step state
                // ★ The v2 generation uses the v4 observation layout.
                false);
    }
}
