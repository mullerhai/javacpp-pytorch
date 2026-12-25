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
 * HumanoidStandup-v2 — the legacy (pre-v3) standing-up task.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/humanoidstandup_v2.py}:</p>
 *
 * <pre>{@code
 * def step(self, a):
 *     self.do_simulation(a, self.frame_skip)
 *     pos_after = self.sim.data.qpos[2]
 *     data = self.sim.data
 *     uph_cost = (pos_after - 0) / self.model.opt.timestep
 *     quad_ctrl_cost = 0.1 * np.square(data.ctrl).sum()
 *     quad_impact_cost = 0.5e-6 * np.square(data.cfrc_ext).sum()
 *     quad_impact_cost = min(quad_impact_cost, 10)
 *     reward = uph_cost - quad_ctrl_cost - quad_impact_cost + 1
 *     return (self._get_obs(), reward, False, False, dict(
 *         reward_upright=uph_cost,
 *         reward_quadctrl=-quad_ctrl_cost,
 *         reward_quadimpact=-quad_impact_cost))
 * }</pre>
 *
 * <h2>Differences to HumanoidStandup-v4 / HumanoidStandup-v5</h2>
 * <ul>
 *   <li>the upright reward uses the <b>simulation timestep</b>
 *       ({@code model.opt.timestep}), not the frame-scaled
 *       {@code dt};</li>
 *   <li>the survival bonus is the constant {@code 1};</li>
 *   <li>the episode never terminates;</li>
 *   <li>the observation contains the full inertia / velocity / force
 *       blocks (376 entries).</li>
 * </ul>
 */
public class HumanoidStandupV2Env extends LegacyMujocoEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** Python: {@code quad_ctrl_cost = 0.1 * np.square(data.ctrl).sum()}. */
    private static final double QUAD_CTRL_COST_WEIGHT = 0.1;

    /** Python: {@code quad_impact_cost = 0.5e-6 * np.square(data.cfrc_ext).sum()}. */
    private static final double QUAD_IMPACT_COST_WEIGHT = 0.5e-6;

    /** Python: {@code quad_impact_cost = min(quad_impact_cost, 10)}. */
    private static final double IMPACT_COST_LIMIT = 10.0;

    /** Python: {@code c = 0.01}. */
    private static final double RESET_NOISE_SCALE = 0.01;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HumanoidStandupV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        super("humanoidstandup.xml", FRAME_SKIP, 376, renderMode, spec);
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
        // ★ Python parity ★ — the cost is charged on the *applied* control.
        //
        //   ★ Precision ★ — `data.ctrl` is a **float64** array in MuJoCo, so
        //   `0.1 * np.square(data.ctrl).sum()` is evaluated in double
        //   precision.  (Only the *action* is float32.)  Using float32 here
        //   introduces a relative error of ~1e-7.
        return QUAD_CTRL_COST_WEIGHT * MuJoCoMath.sumSquares(data.ctrl());
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        doSimulation(action);

        // Python: `pos_after = self.sim.data.qpos[2]`
        double posAfter = data.qpos()[2];

        // Python: `uph_cost = (pos_after - 0) / self.model.opt.timestep`
        double uphCost = posAfter / model.timestep();
        // Python: `quad_ctrl_cost = 0.1 * np.square(data.ctrl).sum()`
        double quadCtrlCost = controlCost(action);
        // Python:
        //   quad_impact_cost = 0.5e-6 * np.square(data.cfrc_ext).sum()
        //   quad_impact_cost = min(quad_impact_cost, 10)
        double quadImpactCost = Math.min(
                QUAD_IMPACT_COST_WEIGHT * MuJoCoMath.sumSquares(data.cfrcExt()),
                IMPACT_COST_LIMIT);

        // Python: `reward = uph_cost - quad_ctrl_cost - quad_impact_cost + 1`
        double reward = uphCost - quadCtrlCost - quadImpactCost + 1.0;

        double[] observation = getObs();

        // ★ Python parity ★ — the v2 standup task never terminates.
        boolean terminated = false;

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_upright", uphCost);
        info.put("reward_quadctrl", -quadCtrlCost);
        info.put("reward_quadimpact", -quadImpactCost);

        return new StepResult<>(observation, reward, terminated, false, info);
    }

    @Override
    protected double[] getObs() {
        // Python:
        //   np.concatenate([qpos.flat[2:], qvel.flat, cinert.flat, cvel.flat,
        //                   qfrc_actuator.flat, cfrc_ext.flat])
        double[] position = data.qpos();
        return MuJoCoMath.concat(
                MuJoCoMath.slice(position, 2, position.length),
                data.qvel(),
                data.cinert(),
                data.cvel(),
                data.qfrcActuator(),
                data.cfrcExt());
    }
}
