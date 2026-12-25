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

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Ant-v3 — the quadruped of the "gymnasium-robotics" generation.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/ant_v3.py}:</p>
 *
 * <pre>{@code
 * def step(self, action):
 *     xy_position_before = self.get_body_com("torso")[:2].copy()
 *     self.do_simulation(action, self.frame_skip)
 *     xy_position_after = self.get_body_com("torso")[:2].copy()
 *
 *     xy_velocity = (xy_position_after - xy_position_before) / self.dt
 *     x_velocity, y_velocity = xy_velocity
 *
 *     ctrl_cost = self.control_cost(action)
 *     contact_cost = self.contact_cost
 *
 *     forward_reward = x_velocity
 *     healthy_reward = self.healthy_reward
 *
 *     rewards = forward_reward + healthy_reward
 *     costs = ctrl_cost + contact_cost
 *
 *     reward = rewards - costs
 *     terminated = self.terminated
 *     observation = self._get_obs()
 *     info = {
 *         "reward_forward": forward_reward,
 *         "reward_ctrl": -ctrl_cost,
 *         "reward_contact": -contact_cost,
 *         "reward_survive": healthy_reward,
 *         "x_position": xy_position_after[0],
 *         "y_position": xy_position_after[1],
 *         "distance_from_origin": np.linalg.norm(xy_position_after, ord=2),
 *         "x_velocity": x_velocity,
 *         "y_velocity": y_velocity,
 *         "forward_reward": forward_reward,
 *     }
 *     return observation, reward, terminated, False, info
 *
 * def _get_obs(self):
 *     position = self.sim.data.qpos.flat.copy()
 *     velocity = self.sim.data.qvel.flat.copy()
 *     contact_force = self.contact_forces.flat.copy()
 *     if self._exclude_current_positions_from_observation:
 *         position = position[2:]
 *     return np.concatenate((position, velocity, contact_force))
 * }</pre>
 *
 * <h2>Differences to Ant-v4</h2>
 * <ul>
 *   <li>the contact forces are <b>always</b> part of the observation
 *       (111 entries), and the contact cost is <b>always</b> charged —
 *       {@code Ant-v4} makes both optional via
 *       {@code use_contact_forces=False};</li>
 *   <li>the {@code info} dictionary contains {@code reward_contact}, which
 *       {@code Ant-v4} omits when the contact forces are disabled.</li>
 * </ul>
 */
public class AntV3Env extends AntEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public AntV3Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v3 defaults are the v4 ones except for
        //   `use_contact_forces`, which v3 does not have (the contact
        //   forces are always part of the observation).
        super(renderMode, spec,
                0.5,     // ctrl cost weight
                true,    // ★ use contact forces — always on in v3
                5e-4,    // contact cost weight
                1.0,     // healthy reward
                true,    // terminate when unhealthy
                0.2, 1.0,   // healthy z range
                -1.0, 1.0,  // contact force range
                0.1,     // reset noise scale
                true,    // exclude the current positions
                // ★ The v3 generation uses the v4 health-bonus semantics.
                false);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python (v3):
        //   xy_position_before = self.get_body_com("torso")[:2].copy()
        double[] before = getBodyCom("torso");

        doSimulation(action);

        // Python (v3): `xy_position_after = self.get_body_com("torso")[:2].copy()`
        double[] after = getBodyCom("torso");

        // Python: `xy_velocity = (xy_position_after - xy_position_before) / self.dt`
        double xVelocity = forwardVelocity(before[0], after[0]);
        double yVelocity = forwardVelocity(before[1], after[1]);

        // Python: `ctrl_cost = self.control_cost(action)`
        double ctrlCost = controlCost(action);
        // ★ Python parity (v3) ★ — the contact cost is *always* charged,
        //   unlike Ant-v4 where it depends on `use_contact_forces`.
        double contactCost = contactCost();

        // Python: `forward_reward = x_velocity`
        double forwardReward = forwardRewardWeight * xVelocity;
        // Python: `healthy_reward = self.healthy_reward`
        double healthyReward = healthyReward();

        // Python: `rewards = forward_reward + healthy_reward`
        double rewards = forwardReward + healthyReward;
        // Python: `costs = ctrl_cost + contact_cost`
        double costs = ctrlCost + contactCost;
        // Python: `reward = rewards - costs`
        double reward = rewards - costs;

        // Python: `terminated = self.terminated`
        boolean terminated = !isHealthy() && terminateWhenUnhealthy;

        double[] observation = getObs();

        // ★ Python parity (v3) ★ — the info dictionary reports the contact
        //   cost as well.
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_forward", forwardReward);
        info.put("reward_ctrl", -ctrlCost);
        info.put("reward_contact", -contactCost);
        info.put("reward_survive", healthyReward);
        info.put("x_position", after[0]);
        info.put("y_position", after[1]);
        info.put("distance_from_origin", MuJoCoMath.norm(new double[]{after[0], after[1]}));
        info.put("x_velocity", xVelocity);
        info.put("y_velocity", yVelocity);
        info.put("forward_reward", forwardReward);

        return new StepResult<>(observation, reward, terminated, false, info);
    }
}
