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
 * Hopper-v2 — the legacy (pre-v3) hopper.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/hopper_v2.py}:</p>
 *
 * <pre>{@code
 * class HopperEnv(MuJocoPyEnv, utils.EzPickle):
 *     def __init__(self, **kwargs):
 *         observation_space = Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float64)
 *         MuJocoPyEnv.__init__(self, "hopper.xml", 4, observation_space=observation_space, **kwargs)
 *
 *     def step(self, a):
 *         posbefore = self.sim.data.qpos[0]
 *         self.do_simulation(a, self.frame_skip)
 *         posafter, height, ang = self.sim.data.qpos[0:3]
 *
 *         alive_bonus = 1.0
 *         reward = (posafter - posbefore) / self.dt
 *         reward += alive_bonus
 *         reward -= 1e-3 * np.square(a).sum()
 *         s = self.state_vector()
 *         terminated = not (
 *             np.isfinite(s).all()
 *             and (np.abs(s[2:]) < 100).all()
 *             and (height > 0.7)
 *             and (abs(ang) < 0.2)
 *         )
 *         ob = self._get_obs()
 *         return ob, reward, terminated, False, {}
 *
 *     def _get_obs(self):
 *         return np.concatenate(
 *             [self.sim.data.qpos.flat[1:], np.clip(self.sim.data.qvel.flat, -10, 10)]
 *         )
 *
 *     def reset_model(self):
 *         qpos = self.init_qpos + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nq)
 *         qvel = self.init_qvel + self.np_random.uniform(low=-0.005, high=0.005, size=self.model.nv)
 *         self.set_state(qpos, qvel)
 *         return self._get_obs()
 * }</pre>
 *
 * <h2>Differences to Hopper-v4 / Hopper-v5</h2>
 * <ul>
 *   <li>the reward is {@code forward + 1.0 - 1e-3 * sum(a^2)} — there is
 *       no health bonus property, the survival bonus is the constant
 *       {@code 1.0};</li>
 *   <li>the termination condition is the hand-written predicate
 *       {@code finite(s) and |s[2:]| < 100 and height > 0.7 and |angle| < 0.2};</li>
 *   <li>the {@code info} dictionary is empty;</li>
 *   <li>the {@code info} dictionary of a step is empty (not even the
 *       legacy reward keys).</li>
 * </ul>
 */
public class HopperV2Env extends LegacyMujocoEnv {

    /** Python: {@code frame_skip = 4}. */
    private static final int FRAME_SKIP = 4;

    /** Python: {@code alive_bonus = 1.0}. */
    private static final double ALIVE_BONUS = 1.0;

    /** Python: {@code reward -= 1e-3 * np.square(a).sum()}. */
    private static final double CTRL_COST_WEIGHT = 1e-3;

    /** Python: {@code low=-0.005, high=0.005}. */
    private static final double RESET_NOISE_SCALE = 5e-3;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HopperV2Env(String renderMode, EnvSpec<double[], double[]> spec) {
        super("hopper.xml", FRAME_SKIP, 11, renderMode, spec);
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
        // Python: `posbefore = self.sim.data.qpos[0]`
        double posBefore = data.qpos()[0];

        doSimulation(action);

        // Python: `posafter, height, ang = self.sim.data.qpos[0:3]`
        double[] qpos = data.qpos();
        double posAfter = qpos[0];
        double height = qpos[1];
        double angle = qpos[2];

        // Python: `reward = (posafter - posbefore) / self.dt`
        double reward = legacyForwardVelocity(posBefore, posAfter);
        // Python: `reward += alive_bonus`
        reward += ALIVE_BONUS;
        // Python: `reward -= 1e-3 * np.square(a).sum()`
        reward -= controlCost(action);

        // Python:
        //   s = self.state_vector()
        //   terminated = not (np.isfinite(s).all()
        //                    and (np.abs(s[2:]) < 100).all()
        //                    and (height > 0.7)
        //                    and (abs(ang) < 0.2))
        double[] state = stateVector();
        boolean terminated = !allFinite(state);
        if (!terminated) {
            for (int i = 2; i < state.length; i++) {
                if (!(Math.abs(state[i]) < 100.0)) {
                    terminated = true;
                    break;
                }
            }
        }
        if (!terminated && !(height > 0.7)) {
            terminated = true;
        }
        if (!terminated && !(Math.abs(angle) < 0.2)) {
            terminated = true;
        }

        double[] observation = getObs();

        // ★ Python parity ★ — the v2 hopper returns an *empty* info dict.
        Map<String, Object> info = new LinkedHashMap<>();

        return new StepResult<>(observation, reward, terminated, false, info);
    }

    @Override
    protected double[] getObs() {
        // Python:
        //   np.concatenate([qpos.flat[1:], np.clip(qvel.flat, -10, 10)])
        double[] position = data.qpos();
        double[] velocity = MuJoCoMath.clipSymmetric(data.qvel(), 10.0);
        return MuJoCoMath.concat(MuJoCoMath.slice(position, 1, position.length), velocity);
    }
}
