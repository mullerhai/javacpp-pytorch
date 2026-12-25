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
 * Humanoid-v2 — the legacy (pre-v3) humanoid.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/humanoid_v2.py}:</p>
 *
 * <pre>{@code
 * def mass_center(model, sim):
 *     mass = np.expand_dims(model.body_mass, 1)
 *     xpos = sim.data.xipos
 *     return (np.sum(mass * xpos, 0) / np.sum(mass))[0]
 *
 * def _get_obs(self):
 *     data = self.sim.data
 *     return np.concatenate([
 *         data.qpos.flat[2:],
 *         data.qvel.flat,
 *         data.cinert.flat,
 *         data.cvel.flat,
 *         data.qfrc_actuator.flat,
 *         data.cfrc_ext.flat,
 *     ])
 *
 * def step(self, a):
 *     pos_before = mass_center(self.model, self.sim)
 *     self.do_simulation(a, self.frame_skip)
 *     pos_after = mass_center(self.model, self.sim)
 *     alive_bonus = 5.0
 *     data = self.sim.data
 *     lin_vel_cost = 1.25 * (pos_after - pos_before) / self.dt
 *     quad_ctrl_cost = 0.1 * np.square(data.ctrl).sum()
 *     quad_impact_cost = 0.5e-6 * np.square(data.cfrc_ext).sum()
 *     quad_impact_cost = min(quad_impact_cost, 10)
 *     reward = lin_vel_cost - quad_ctrl_cost - quad_impact_cost + alive_bonus
 *     qpos = self.sim.data.qpos
 *     terminated = bool((qpos[2] < 1.0) or (qpos[2] > 2.0))
 *     return (self._get_obs(), reward, terminated, False,
 *             dict(reward_linvel=lin_vel_cost,
 *                  reward_quadctrl=-quad_ctrl_cost,
 *                  reward_quadimpact=-quad_impact_cost,
 *                  reward_alive=alive_bonus))
 *
 * def reset_model(self):
 *     qpos = self.init_qpos + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nq)
 *     qvel = self.init_qvel + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nv)
 *     self.set_state(qpos, qvel)
 *     return self._get_obs()
 * }</pre>
 *
 * <h2>Differences to Humanoid-v4 / Humanoid-v5</h2>
 * <ul>
 *   <li>the observation contains the <b>full</b> inertia / velocity /
 *       actuator-force / contact-force blocks (376 entries);</li>
 *   <li>the forward reward uses the mass-weighted centre of mass and the
 *       weight {@code 1.25};</li>
 *   <li>the impact cost is clipped at {@code 10};</li>
 *   <li>the termination condition is {@code qpos[2] < 1.0 or qpos[2] > 2.0}
 *       (the torso height), not the modern health predicate;</li>
 *   <li>the {@code info} dictionary uses the legacy key names.</li>
 * </ul>
 */
public class HumanoidV2Env extends LegacyMujocoEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** Python: {@code alive_bonus = 5.0}. */
    private static final double ALIVE_BONUS = 5.0;

    /** Python: {@code lin_vel_cost = 1.25 * (pos_after - pos_before) / self.dt}. */
    private static final double LIN_VEL_COST_WEIGHT = 1.25;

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
    public HumanoidV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        super("humanoid.xml", FRAME_SKIP, 376, renderMode, spec);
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
        // ★ Python parity ★ — the v2 humanoid charges the control cost on
        //   the *applied* control (`data.ctrl`), not on the action.
        //
        //   ★ Precision ★ — `data.ctrl` is a **float64** array in MuJoCo, so
        //   `0.1 * np.square(data.ctrl).sum()` is evaluated in double
        //   precision.  (Only the *action* is float32, because the action
        //   space is `Box(float32)`.)  Using float32 here introduces a
        //   relative error of ~1e-7, which is visible in the reward.
        return QUAD_CTRL_COST_WEIGHT * MuJoCoMath.sumSquares(data.ctrl());
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `pos_before = mass_center(self.model, self.sim)`
        double posBefore = massCenter();

        doSimulation(action);

        // Python: `pos_after = mass_center(self.model, self.sim)`
        double posAfter = massCenter();

        // Python: `lin_vel_cost = 1.25 * (pos_after - pos_before) / self.dt`
        double linVelCost = LIN_VEL_COST_WEIGHT * legacyForwardVelocity(posBefore, posAfter);
        // Python: `quad_ctrl_cost = 0.1 * np.square(data.ctrl).sum()`
        double quadCtrlCost = controlCost(action);
        // Python:
        //   quad_impact_cost = 0.5e-6 * np.square(data.cfrc_ext).sum()
        //   quad_impact_cost = min(quad_impact_cost, 10)
        double quadImpactCost = Math.min(
                QUAD_IMPACT_COST_WEIGHT * MuJoCoMath.sumSquares(data.cfrcExt()),
                IMPACT_COST_LIMIT);

        // Python: `reward = lin_vel_cost - quad_ctrl_cost - quad_impact_cost + alive_bonus`
        double reward = linVelCost - quadCtrlCost - quadImpactCost + ALIVE_BONUS;

        // Python: `terminated = bool((qpos[2] < 1.0) or (qpos[2] > 2.0))`
        double z = data.qpos()[2];
        boolean terminated = (z < 1.0 || z > 2.0);

        double[] observation = getObs();

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_linvel", linVelCost);
        info.put("reward_quadctrl", -quadCtrlCost);
        info.put("reward_quadimpact", -quadImpactCost);
        info.put("reward_alive", ALIVE_BONUS);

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

    /**
     * The mass-weighted centre of mass along the x axis.
     *
     * <p>Python:</p>
     * <pre>{@code
     * def mass_center(model, sim):
     *     mass = np.expand_dims(model.body_mass, 1)
     *     xpos = sim.data.xipos
     *     return (np.sum(mass * xpos, 0) / np.sum(mass))[0]
     * }</pre>
     *
     * <p>★ Python parity ★ — note that the v2 generation uses the
     * <b>element-wise product followed by a sum</b>
     * ({@code np.sum(mass * xpos, 0)}), <b>not</b> the {@code np.einsum}
     * that the v4/v5 generation uses.  The two differ in the last bits:
     * {@code einsum} contracts with a fused multiply-add, whereas
     * {@code np.sum} accumulates the already-rounded products.</p>
     *
     * @return the x coordinate of the centre of mass
     */
    protected double massCenter() {
        double[] mass = model.bodyMass();
        double[] xipos = data.xipos();
        int n = mass.length;

        // Python: `np.sum(mass * xpos, 0)[0]` — the products are rounded to
        //   double precision *before* they are accumulated.
        double weighted = 0.0;
        for (int i = 0; i < n; i++) {
            weighted += mass[i] * xipos[i * 3];
        }

        // Python: `np.sum(mass)` — NumPy's pairwise summation.
        double total = MuJoCoMath.pairwiseSum(mass);

        return weighted / total;
    }
}
