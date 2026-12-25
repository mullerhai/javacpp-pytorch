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
 * Swimmer-v2 — the legacy (pre-v3) swimmer.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/swimmer_v2.py}:</p>
 *
 * <pre>{@code
 * def step(self, a):
 *     ctrl_cost_coeff = 0.0001
 *     xposbefore = self.sim.data.qpos[0]
 *     self.do_simulation(a, self.frame_skip)
 *     xposafter = self.sim.data.qpos[0]
 *     reward_fwd = (xposafter - xposbefore) / self.dt
 *     reward_ctrl = -ctrl_cost_coeff * np.square(a).sum()
 *     reward = reward_fwd + reward_ctrl
 *     ob = self._get_obs()
 *     return (ob, reward, False, False,
 *             dict(reward_fwd=reward_fwd, reward_ctrl=reward_ctrl))
 *
 * def _get_obs(self):
 *     qpos = self.sim.data.qpos
 *     qvel = self.sim.data.qvel
 *     return np.concatenate([qpos.flat[2:], qvel.flat])
 *
 * def reset_model(self):
 *     self.set_state(
 *         self.init_qpos + self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nq),
 *         self.init_qvel + self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nv),
 *     )
 *     return self._get_obs()
 * }</pre>
 *
 * <h2>Differences to Swimmer-v4 / Swimmer-v5</h2>
 * <ul>
 *   <li>the swimmer never terminates;</li>
 *   <li>the reward is {@code forward - 1e-4 * sum(a^2)};</li>
 *   <li>the {@code info} dictionary uses the legacy keys
 *       {@code reward_fwd} and {@code reward_ctrl};</li>
 *   <li>the observation drops the first <b>two</b> {@code qpos} entries
 *       (the x/y position) and does <b>not</b> clip the velocities.</li>
 * </ul>
 */
public class SwimmerV2Env extends LegacyMujocoEnv {

    /** Python: {@code frame_skip = 4}. */
    private static final int FRAME_SKIP = 4;

    /** Python: {@code ctrl_cost_coeff = 0.0001}. */
    private static final double CTRL_COST_WEIGHT = 1e-4;

    /** Python: {@code low=-0.1, high=0.1}. */
    private static final double RESET_NOISE_SCALE = 0.1;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public SwimmerV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        super("swimmer.xml", FRAME_SKIP, 8, renderMode, spec);
    }

    @Override
    protected double resetNoiseScale() {
        return RESET_NOISE_SCALE;
    }

    @Override
    protected double[] legacyVelocityPerturbation() {
        return perturb(model.nv(), -RESET_NOISE_SCALE, RESET_NOISE_SCALE);
    }

    @Override
    protected double controlCost(double[] action) {
        return legacyControlCost(action, CTRL_COST_WEIGHT);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `xposbefore = self.sim.data.qpos[0]`
        double xBefore = data.qpos()[0];

        doSimulation(action);

        // Python: `xposafter = self.sim.data.qpos[0]`
        double xAfter = data.qpos()[0];

        // Python:
        //   reward_fwd = (xposafter - xposbefore) / self.dt
        //   reward_ctrl = -ctrl_cost_coeff * np.square(a).sum()
        //   reward = reward_fwd + reward_ctrl
        double rewardFwd = legacyForwardVelocity(xBefore, xAfter);
        double rewardCtrl = -controlCost(action);
        double reward = rewardFwd + rewardCtrl;

        double[] observation = getObs();

        // ★ Python parity ★ — the v2 swimmer never terminates.
        boolean terminated = false;

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_fwd", rewardFwd);
        info.put("reward_ctrl", rewardCtrl);

        return new StepResult<>(observation, reward, terminated, false, info);
    }

    @Override
    protected double[] getObs() {
        // Python: `np.concatenate([qpos.flat[2:], qvel.flat])`
        double[] position = data.qpos();
        return MuJoCoMath.concat(MuJoCoMath.slice(position, 2, position.length), data.qvel());
    }
}
