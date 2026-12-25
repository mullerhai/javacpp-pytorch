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
 * Pusher-v2 — the legacy pushing task.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/pusher_v2.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v2} generation is <b>byte-for-byte
 * identical</b> to {@code Pusher-v4}: the only change was the migration
 * from the {@code mujoco_py} API to the {@code mujoco} API.  (Note that
 * upstream {@code Pusher-v4} additionally requires {@code mujoco < 3},
 * while the v2 generation worked with the older {@code mujoco-py}
 * bindings.)</p>
 *
 * <pre>{@code
 * def step(self, a):
 *     vec_1 = self.get_body_com("object") - self.get_body_com("tips_arm")
 *     vec_2 = self.get_body_com("object") - self.get_body_com("goal")
 *     reward_near = -np.linalg.norm(vec_1)
 *     reward_dist = -np.linalg.norm(vec_2)
 *     reward_ctrl = -np.square(a).sum()
 *     reward = reward_dist + 0.1 * reward_ctrl + 0.5 * reward_near
 *     self.do_simulation(a, self.frame_skip)
 *     ob = self._get_obs()
 *     return (ob, reward, False, False,
 *             dict(reward_dist=reward_dist, reward_ctrl=reward_ctrl))
 * }</pre>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class PusherV2Env extends PusherEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public PusherV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v2 generation is identical to v4:
        //   reward_dist weight 1.0, reward_control weight 0.1,
        //   the distance reward measured before the physics step, and the
        //   `pusher.xml` asset.
        super(renderMode, spec,
                0.5,   // reward near weight
                1.0,   // reward distance weight
                0.1,   // reward control weight
                true,  // ★ the distance reward uses the pre-step state
                // ★ The v2 generation uses the v4 (`pusher.xml`) asset.
                false);
    }
}
