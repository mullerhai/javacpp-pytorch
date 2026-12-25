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
 * Humanoid-v3 — the humanoid of the "gymnasium-robotics" generation.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/humanoid_v3.py}:</p>
 *
 * <pre>{@code
 * @property
 * def contact_cost(self):
 *     contact_forces = self.sim.data.cfrc_ext
 *     contact_cost = self._contact_cost_weight * np.sum(np.square(contact_forces))
 *     min_cost, max_cost = self._contact_cost_range
 *     contact_cost = np.clip(contact_cost, min_cost, max_cost)
 *     return contact_cost
 *
 * def step(self, action):
 *     xy_position_before = mass_center(self.model, self.sim)
 *     self.do_simulation(action, self.frame_skip)
 *     xy_position_after = mass_center(self.model, self.sim)
 *     xy_velocity = (xy_position_after - xy_position_before) / self.dt
 *     x_velocity, y_velocity = xy_velocity
 *     ctrl_cost = self.control_cost(action)
 *     contact_cost = self.contact_cost
 *     forward_reward = self._forward_reward_weight * x_velocity
 *     healthy_reward = self.healthy_reward
 *     rewards = forward_reward + healthy_reward
 *     costs = ctrl_cost + contact_cost
 *     reward = rewards - costs
 *     terminated = self.terminated
 *     info = {
 *         "reward_linvel": forward_reward,
 *         "reward_quadctrl": -ctrl_cost,
 *         "reward_alive": healthy_reward,
 *         "reward_impact": -contact_cost,
 *         "x_position": xy_position_after[0],
 *         "y_position": xy_position_after[1],
 *         "distance_from_origin": np.linalg.norm(xy_position_after, ord=2),
 *         "x_velocity": x_velocity,
 *         "y_velocity": y_velocity,
 *         "forward_reward": forward_reward,
 *     }
 *     return observation, reward, terminated, False, info
 * }</pre>
 *
 * <h2>Differences to Humanoid-v4</h2>
 * <ul>
 *   <li>the contact cost is <b>charged</b> ({@code 5e-7}, clamped to
 *       {@code (-inf, 10)}); {@code Humanoid-v4} dropped it entirely
 *       because of an upstream bug that made it always zero;</li>
 *   <li>the {@code info} dictionary uses the legacy key names
 *       {@code reward_linvel} / {@code reward_quadctrl} /
 *       {@code reward_alive} / {@code reward_impact};</li>
 *   <li>the healthy range is {@code (1.0, 2.0)} — the same as v4.</li>
 * </ul>
 */
public class HumanoidV3Env extends HumanoidEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HumanoidV3Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v3 defaults:
        //   forward_reward_weight = 1.25
        //   ctrl_cost_weight      = 0.1
        //   contact_cost_weight   = 5e-7
        //   contact_cost_range    = (-inf, 10.0)
        //   healthy_reward        = 5.0
        //   healthy_z_range       = (1.0, 2.0)
        //   reset_noise_scale     = 1e-2
        super(renderMode, spec,
                1.25,                       // forward reward weight
                0.1,                        // ctrl cost weight
                5.0,                        // healthy reward
                true,                       // terminate when unhealthy
                1.0, 2.0,                   // healthy z range
                1e-2,                       // reset noise scale
                true,                       // exclude the current positions
                5e-7,                       // contact cost weight
                Double.NEGATIVE_INFINITY,    // contact cost range (lower)
                10.0,                       // contact cost range (upper)
                // ★ The v3 generation uses the v4 health-bonus semantics
                //   and the v4 (376-entry) observation layout.
                false);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `xy_position_before = mass_center(self.model, self.sim)`
        double[] before = legacyMassCenter();

        doSimulation(action);

        // Python: `xy_position_after = mass_center(self.model, self.sim)`
        double[] after = legacyMassCenter();

        // Python: `xy_velocity = (xy_position_after - xy_position_before) / self.dt`
        double xVelocity = forwardVelocity(before[0], after[0]);
        double yVelocity = forwardVelocity(before[1], after[1]);

        // Python: `ctrl_cost = self.control_cost(action)`
        double ctrlCost = controlCost(action);
        // ★ Python parity (v3) ★ — the contact cost is charged, unlike
        //   Humanoid-v4 where it was dropped by an upstream bug.
        double contactCost = contactCost();

        // Python: `forward_reward = self._forward_reward_weight * x_velocity`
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

        // ★ Python parity (v3) ★ — the legacy info keys.
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_linvel", forwardReward);
        info.put("reward_quadctrl", -ctrlCost);
        info.put("reward_alive", healthyReward);
        info.put("reward_impact", -contactCost);
        info.put("x_position", after[0]);
        info.put("y_position", after[1]);
        info.put("distance_from_origin", MuJoCoMath.norm(new double[]{after[0], after[1]}));
        info.put("x_velocity", xVelocity);
        info.put("y_velocity", yVelocity);
        info.put("forward_reward", forwardReward);

        return new StepResult<>(observation, reward, terminated, false, info);
    }
}
