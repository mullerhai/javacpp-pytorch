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
 * HalfCheetah-v2 — the legacy (pre-v3) half cheetah.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/half_cheetah_v2.py}:</p>
 *
 * <pre>{@code
 * def step(self, action):
 *     xposbefore = self.sim.data.qpos[0]
 *     self.do_simulation(action, self.frame_skip)
 *     xposafter = self.sim.data.qpos[0]
 *     ob = self._get_obs()
 *     reward_ctrl = -0.1 * np.square(action).sum()
 *     reward_run = (xposafter - xposbefore) / self.dt
 *     reward = reward_ctrl + reward_run
 *     terminated = False
 *     return (ob, reward, terminated, False,
 *             dict(reward_run=reward_run, reward_ctrl=reward_ctrl))
 *
 * def _get_obs(self):
 *     return np.concatenate([self.sim.data.qpos.flat[1:], self.sim.data.qvel.flat])
 *
 * def reset_model(self):
 *     qpos = self.init_qpos + self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nq)
 *     qvel = self.init_qvel + self.np_random.standard_normal(self.model.nv) * 0.1
 *     self.set_state(qpos, qvel)
 *     return self._get_obs()
 * }</pre>
 *
 * <h2>Differences to HalfCheetah-v4 / HalfCheetah-v5</h2>
 * <ul>
 *   <li>there is no health bonus and no termination — the cheetah never
 *       falls over;</li>
 *   <li>the reward is {@code forward - 0.1 * sum(a^2)};</li>
 *   <li>the {@code info} dictionary uses the legacy keys
 *       {@code reward_run} and {@code reward_ctrl};</li>
 *   <li>the velocity perturbation is a scaled <b>standard normal</b>
 *       ({@code 0.1 * N(0, 1)}), not a uniform draw.</li>
 * </ul>
 */
public class HalfCheetahV2Env extends LegacyMujocoEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** Python: {@code reward_ctrl = -0.1 * np.square(action).sum()}. */
    private static final double CTRL_COST_WEIGHT = 0.1;

    /** Python: {@code low=-0.1, high=0.1}. */
    private static final double RESET_NOISE_SCALE = 0.1;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HalfCheetahV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        super("half_cheetah.xml", FRAME_SKIP, 17, renderMode, spec);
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
        // Python: `xposbefore = self.sim.data.qpos[0]`
        double xBefore = data.qpos()[0];

        doSimulation(action);

        // Python: `xposafter = self.sim.data.qpos[0]`
        double xAfter = data.qpos()[0];

        double[] observation = getObs();

        // Python:
        //   reward_ctrl = -0.1 * np.square(action).sum()
        //   reward_run = (xposafter - xposbefore) / self.dt
        //   reward = reward_ctrl + reward_run
        double ctrlCost = controlCost(action);
        double rewardCtrl = -ctrlCost;
        double rewardRun = legacyForwardVelocity(xBefore, xAfter);
        double reward = rewardCtrl + rewardRun;

        // ★ Python parity ★ — the v2 cheetah never terminates.
        boolean terminated = false;

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_run", rewardRun);
        info.put("reward_ctrl", rewardCtrl);

        return new StepResult<>(observation, reward, terminated, false, info);
    }

    @Override
    protected double[] getObs() {
        // Python: `np.concatenate([qpos.flat[1:], qvel.flat])`
        double[] position = data.qpos();
        return MuJoCoMath.concat(MuJoCoMath.slice(position, 1, position.length), data.qvel());
    }
}
