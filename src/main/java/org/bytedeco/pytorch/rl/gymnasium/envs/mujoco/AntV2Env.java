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
 * Ant-v2 — the legacy (pre-v3) quadruped.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/ant_v2.py}:</p>
 *
 * <pre>{@code
 * def step(self, a):
 *     xposbefore = self.get_body_com("torso")[0]
 *     self.do_simulation(a, self.frame_skip)
 *     xposafter = self.get_body_com("torso")[0]
 *
 *     forward_reward = (xposafter - xposbefore) / self.dt
 *     ctrl_cost = 0.5 * np.square(a).sum()
 *     contact_cost = (
 *         0.5 * 1e-3 * np.sum(np.square(np.clip(self.sim.data.cfrc_ext, -1, 1)))
 *     )
 *     survive_reward = 1.0
 *     reward = forward_reward - ctrl_cost - contact_cost + survive_reward
 *
 *     state = self.state_vector()
 *     not_terminated = (
 *         np.isfinite(state).all() and state[2] >= 0.2 and state[2] <= 1.0
 *     )
 *     terminated = not not_terminated
 *     ob = self._get_obs()
 *     return (ob, reward, terminated, False,
 *             dict(reward_forward=forward_reward,
 *                  reward_ctrl=-ctrl_cost,
 *                  reward_contact=-contact_cost,
 *                  reward_survive=survive_reward))
 *
 * def _get_obs(self):
 *     return np.concatenate([
 *         self.sim.data.qpos.flat[2:],
 *         self.sim.data.qvel.flat,
 *         np.clip(self.sim.data.cfrc_ext, -1, 1).flat,
 *     ])
 *
 * def reset_model(self):
 *     qpos = self.init_qpos + self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nq)
 *     qvel = self.init_qvel + self.np_random.standard_normal(self.model.nv) * 0.1
 *     self.set_state(qpos, qvel)
 *     return self._get_obs()
 * }</pre>
 *
 * <h2>Differences to Ant-v4 / Ant-v5</h2>
 * <ul>
 *   <li>the observation <b>always</b> contains the contact forces: it is
 *       {@code [qpos[2:], qvel, clip(cfrc_ext, -1, 1)]} — 111 entries
 *       instead of the 27 of Ant-v4;</li>
 *   <li>the contact cost uses the hard-coded weight {@code 0.5e-3}
 *       (v4 uses {@code 5e-4} — the same value, but v4 only charges it
 *       when the contact forces are part of the observation);</li>
 *   <li>the reward is {@code forward - ctrl_cost - contact_cost + 1.0};</li>
 *   <li>the reset perturbation of {@code qvel} is a scaled <b>standard
 *       normal</b>.</li>
 * </ul>
 */
public class AntV2Env extends LegacyMujocoEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** Python: {@code ctrl_cost = 0.5 * np.square(a).sum()}. */
    private static final double CTRL_COST_WEIGHT = 0.5;

    /** Python: {@code 0.5 * 1e-3 * np.sum(np.square(clip(cfrc_ext, -1, 1)))}. */
    private static final double CONTACT_COST_WEIGHT = 0.5e-3;

    /** Python: {@code survive_reward = 1.0}. */
    private static final double SURVIVE_REWARD = 1.0;

    /** Python: {@code low=-0.1, high=0.1}. */
    private static final double RESET_NOISE_SCALE = 0.1;

    /** The name of the body whose x position drives the forward reward. */
    private static final String TORSO = "torso";

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public AntV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the observation is always 111 entries:
        //   qpos[2:] (13) + qvel (14) + cfrc_ext (84).
        super("ant.xml", FRAME_SKIP, 111, renderMode, spec);
    }

    @Override
    protected double resetNoiseScale() {
        return RESET_NOISE_SCALE;
    }

    @Override
    protected double[] legacyVelocityPerturbation() {
        // Python: `qvel = self.init_qvel + self.np_random.standard_normal(nv) * 0.1`
        double[] g = ctx.standardNormal(model.nv());
        double[] out = new double[model.nv()];
        for (int i = 0; i < out.length; i++) {
            out[i] = RESET_NOISE_SCALE * g[i];
        }
        return out;
    }

    @Override
    protected double controlCost(double[] action) {
        return legacyControlCost(action, CTRL_COST_WEIGHT);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `xposbefore = self.get_body_com("torso")[0]`
        double xBefore = bodyCom(TORSO)[0];

        doSimulation(action);

        // Python: `xposafter = self.get_body_com("torso")[0]`
        double xAfter = bodyCom(TORSO)[0];

        // Python: `forward_reward = (xposafter - xposbefore) / self.dt`
        double forwardReward = legacyForwardVelocity(xBefore, xAfter);
        // Python: `ctrl_cost = 0.5 * np.square(a).sum()`
        double ctrlCost = controlCost(action);
        // Python: `contact_cost = 0.5 * 1e-3 * sum(square(clip(cfrc_ext, -1, 1)))`
        double contactCost = CONTACT_COST_WEIGHT * MuJoCoMath.sumSquares(contactForces());

        // Python: `reward = forward_reward - ctrl_cost - contact_cost + survive_reward`
        double reward = forwardReward - ctrlCost - contactCost + SURVIVE_REWARD;

        // Python:
        //   state = self.state_vector()
        //   not_terminated = (np.isfinite(state).all()
        //                     and state[2] >= 0.2 and state[2] <= 1.0)
        //   terminated = not not_terminated
        double[] state = stateVector();
        boolean terminated = !(allFinite(state) && state[2] >= 0.2 && state[2] <= 1.0);

        double[] observation = getObs();

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_forward", forwardReward);
        info.put("reward_ctrl", -ctrlCost);
        info.put("reward_contact", -contactCost);
        info.put("reward_survive", SURVIVE_REWARD);

        return new StepResult<>(observation, reward, terminated, false, info);
    }

    @Override
    protected double[] getObs() {
        // Python:
        //   np.concatenate([qpos.flat[2:], qvel.flat, clip(cfrc_ext, -1, 1).flat])
        double[] position = data.qpos();
        return MuJoCoMath.concat(
                MuJoCoMath.slice(position, 2, position.length),
                data.qvel(),
                contactForces());
    }

    /**
     * The clipped external contact forces.
     *
     * <p>Python: {@code np.clip(self.sim.data.cfrc_ext, -1, 1)}.</p>
     *
     * @return the clipped contact forces
     */
    private double[] contactForces() {
        return MuJoCoMath.clip(data.cfrcExt(), -1.0, 1.0);
    }
}
