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
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.DoubleBox;
import org.bytedeco.pytorch.rl.gymnasium.utils.NumPyMath;

/**
 * InvertedDoublePendulum-v4 / v5 — a cart with a double pendulum that has to
 * be balanced.
 *
 * <p>A 1:1 Java port of
 * {@code gymnasium/envs/mujoco/inverted_double_pendulum_v5.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>v4 vs v5</h2>
 *
 * <table border="1">
 *   <caption>Behavioural differences</caption>
 *   <tr><th></th><th>v4</th><th>v5</th></tr>
 *   <tr><td>Observation size</td><td>11</td><td>9</td></tr>
 *   <tr><td>{@code qfrc_constraint}</td><td>all 3 components</td><td>only the first</td></tr>
 *   <tr><td>Alive bonus</td><td>always {@code 10}</td><td>{@code 10} only while healthy</td></tr>
 *   <tr><td>info</td><td>empty</td><td>reward breakdown</td></tr>
 * </table>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (9,) for v5 / (11,) for v4, dtype=float64) —
 * {@code [cart_x, sin(θ₁), sin(θ₂), cos(θ₁), cos(θ₂), qvel…, qfrc_x]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (1,), dtype=float64) — the force applied to the cart.
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/inverted_double_pendulum/">Gymnasium InvertedDoublePendulum</a>
 */
public class InvertedDoublePendulumEnv extends MujocoEnv {

    private static final int FRAME_SKIP = 5;

    /** The healthy reward (v5 makes it configurable; v4 hard-codes 10). */
    private final double healthyReward;

    /** The scale of the initial-state perturbation. */
    private final double resetNoiseScale;

    /** Whether this is the v5 behaviour (no healthy-bonus when terminated). */
    private final boolean v5;

    /**
     * Create the v5 environment.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public InvertedDoublePendulumEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, true);
    }

    /**
     * Create the environment.
     *
     * @param renderMode     the render mode (may be null)
     * @param spec           the environment specification (may be null)
     * @param v5             {@code true} for the v5 behaviour
     */
    public InvertedDoublePendulumEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        super("inverted_double_pendulum.xml",
                FRAME_SKIP,
                // v5: Box(low=-inf, high=inf, shape=(9,), dtype=float64)
                // v4: Box(low=-inf, high=inf, shape=(11,), dtype=float64)
                new DoubleBox(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY,
                        new long[]{v5 ? 9 : 11}),
                // Python: action_space = Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float64)
                new DoubleBox(-1.0, 1.0, new long[]{1}),
                renderMode,
                spec);
        this.v5 = v5;
        this.healthyReward = 10.0;
        this.resetNoiseScale = 0.1;
    }

    public InvertedDoublePendulumEnv(Options options) {
        this(null, null);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        doSimulation(action);

        // Python: `x, _, y = self.data.site_xpos[0]`
        double[] site = siteXpos0XY();
        double x = site[0];
        double y = site[1];

        double[] ob = getObs();
        // Python: `terminated = bool(y <= 1)`
        boolean terminated = y <= 1.0;

        // Python v5: `_get_rew(x, y, terminated)`
        //   v1, v2 = self.data.qvel[1:3]
        //   dist_penalty = 0.01 * x**2 + (y - 2) ** 2
        //   vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
        //   alive_bonus = self._healthy_reward * int(not terminated)
        double[] qvel = data.qvel();
        double v1 = qvel[1];
        double v2 = qvel[2];
        double distPenalty = 0.01 * x * x + (y - 2.0) * (y - 2.0);
        double velPenalty = 1e-3 * v1 * v1 + 5e-3 * v2 * v2;
        // ★ v4 always grants the bonus; v5 only grants it while healthy.
        double aliveBonus = v5 ? (terminated ? 0.0 : healthyReward) : healthyReward;

        double reward = aliveBonus - distPenalty - velPenalty;

        // ★ Python parity ★ — upstream builds a *fresh* dict on every
        //   call; a shared immutable `Map.of()` would be the same object
        //   every time, which trips the passive checker's data-reuse
        //   warning.
        Map<String, Object> info = new LinkedHashMap<>();
        if (v5) {
            info.put("reward_survive", aliveBonus);
            info.put("distance_penalty", -distPenalty);
            info.put("velocity_penalty", -velPenalty);
        }

        return new StepResult<>(ob, reward, terminated, false, info);
    }

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Python parity ★ — `mujoco.mj_resetData(model, data)` clears the
        //   previous episode's derived state (notably `qacc_warmstart`).
        resetSimulationData();

        return ObsResult.of(resetModel(), getResetInfo());
    }

    /**
     * Reset the pendulum's degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of
     * {@code InvertedDoublePendulumEnv.reset_model}:</p>
     *
     * <pre>{@code
     * self.set_state(
     *     self.init_qpos + self.np_random.uniform(low=-0.1, high=0.1, size=self.model.nq),
     *     self.init_qvel + self.np_random.standard_normal(self.model.nv) * 0.1,
     * )
     * return self._get_obs()
     * }</pre>
     *
     * @return the observation after the reset
     */
    @Override
    public double[] resetModel() {
        // Python: `self.init_qpos + self.np_random.uniform(low=-0.1, high=0.1, size=nq)`
        double[] qpos = initQpos.clone();
        double[] dqpos = perturb(model.nq(), -resetNoiseScale, resetNoiseScale);
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += dqpos[i];
        }

        // Python v5: `self.init_qvel + self.np_random.standard_normal(nv) * 0.1`
        // Python v4: `self.init_qvel + self.np_random.standard_normal(nv) * 0.1`
        //            (identical — both use the standard normal, not a uniform)
        double[] qvel = initQvel.clone();
        double[] dqvel = ctx.standardNormal(model.nv());
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i] * resetNoiseScale;
        }

        setState(qpos, qvel);

        return getObs();
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code InvertedDoublePendulumEnv._get_rew} (the v5 variant):</p>
     *
     * <pre>{@code
     * def _get_rew(self, x, y, terminated):
     *     v1, v2 = self.data.qvel[1:3]
     *     dist_penalty = 0.01 * x**2 + (y - 2) ** 2
     *     vel_penalty = 1e-3 * v1**2 + 5e-3 * v2**2
     *     alive_bonus = self._healthy_reward * int(not terminated)
     *     reward = alive_bonus - dist_penalty - vel_penalty
     *     reward_info = {
     *         "reward_survive": alive_bonus,
     *         "distance_penalty": -dist_penalty,
     *         "velocity_penalty": -vel_penalty,
     *     }
     *     return reward, reward_info
     * }</pre>
     *
     * @param x          the cart's x position
     * @param y          the tip's height
     * @param terminated whether the pendulum has fallen
     * @return the reward
     */
    public double getRew(double x, double y, boolean terminated) {
        double[] qvel = data.qvel();
        double v1 = qvel[1];
        double v2 = qvel[2];
        double distPenalty = 0.01 * x * x + (y - 2.0) * (y - 2.0);
        double velPenalty = 1e-3 * v1 * v1 + 5e-3 * v2 * v2;
        double aliveBonus = terminated ? 0.0 : healthyReward;
        return aliveBonus - distPenalty - velPenalty;
    }

    /**
     * The observation vector.
     *
     * <p>Python:</p>
     * <pre>{@code
     * np.concatenate([
     *     self.data.qpos[:1],                  # cart x pos
     *     np.sin(self.data.qpos[1:]),          # link angles
     *     np.cos(self.data.qpos[1:]),
     *     np.clip(self.data.qvel, -10, 10),
     *     np.clip(self.data.qfrc_constraint, -10, 10),   # v4
     *     # v5: ...[:1]
     * ]).ravel()
     * }</pre>
     *
     * @return the observation
     */
    protected double[] getObs() {
        double[] qpos = data.qpos();
        double[] qvel = MuJoCoMath.clipSymmetric(data.qvel(), 10.0);
        double[] qfrc = MuJoCoMath.clipSymmetric(data.qfrcConstraint(), 10.0);

        double[] sin = new double[qpos.length - 1];
        double[] cos = new double[qpos.length - 1];
        for (int i = 1; i < qpos.length; i++) {
            // ★ Python parity ★ — NumPy's `np.sin` / `np.cos` call the
            //   platform's libm; Java's `Math` uses fdlibm, which can differ
            //   by 1 ulp.  `NumPyMath` routes through the very same libm.
            sin[i - 1] = NumPyMath.sin(qpos[i]);
            cos[i - 1] = NumPyMath.cos(qpos[i]);
        }

        if (v5) {
            // v5 excludes the hinge constraint forces (always zero) and keeps
            // only the cart's x constraint force.
            return MuJoCoMath.concat(
                    MuJoCoMath.slice(qpos, 0, 1),
                    sin,
                    cos,
                    qvel,
                    MuJoCoMath.slice(qfrc, 0, 1));
        }
        return MuJoCoMath.concat(
                MuJoCoMath.slice(qpos, 0, 1),
                sin,
                cos,
                qvel,
                qfrc);
    }
}
