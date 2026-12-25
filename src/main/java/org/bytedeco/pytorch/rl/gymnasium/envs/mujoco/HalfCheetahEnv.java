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

/**
 * HalfCheetah-v4 / HalfCheetah-v5 — a 2-D cheetah that has to run forward.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/half_cheetah_v4.py}
 * and {@code gymnasium/envs/mujoco/half_cheetah_v5.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (17,), dtype=float64) — {@code [qpos[1:], qvel]}.
 * With {@code excludeCurrentPositions = false} the observation grows to
 * {@code (18,)}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (6,), dtype=float32) — the 6 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward - ctrl_cost
 *   terminated = false
 * </pre>
 *
 * <p>The cheetah never terminates; the episode is truncated by the
 * {@code TimeLimit} wrapper.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/half_cheetah/">Gymnasium HalfCheetah</a>
 */
public class HalfCheetahEnv extends ForwardLocomotionEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["distance"]}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 4.0;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HalfCheetahEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 0.1, 0.1, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in the
     * info dictionary: v4 reports {@code reward_run}, v5 reports
     * {@code reward_forward}.</p>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public HalfCheetahEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec, 1.0, 0.1, 0.1, true, v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading position
     */
    public HalfCheetahEnv(String renderMode, EnvSpec<double[], double[]> spec,
                          double forwardRewardWeight, double ctrlCostWeight,
                          double resetNoiseScale, boolean excludeCurrentPositions) {
        this(renderMode, spec, forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, true);
    }

    /**
     * Create the environment with explicit parameters and an explicit
     * generation.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading position
     * @param v5                      whether the v5 semantics are used
     */
    public HalfCheetahEnv(String renderMode, EnvSpec<double[], double[]> spec,
                          double forwardRewardWeight, double ctrlCostWeight,
                          double resetNoiseScale, boolean excludeCurrentPositions,
                          boolean v5) {
        super("half_cheetah.xml", FRAME_SKIP,
                excludeCurrentPositions ? 17 : 18,
                forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, 1 /* skipped qpos */,
                renderMode, spec, v5);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `x_position_before = self.data.qpos[0]`
        double xBefore = data.qpos()[0];

        doSimulation(action);

        // Python: `x_position_after = self.data.qpos[0]`
        double xAfter = data.qpos()[0];
        double xVelocity = forwardVelocity(xBefore, xAfter);

        double[] observation = getObs();
        double reward = getRew(xVelocity, action);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", xAfter);
        info.put("x_velocity", xVelocity);
        // ★ Python parity ★ — v4 uses the legacy `reward_run` key, v5
        //   renamed it to `reward_forward`.
        if (v5) {
            info.put("reward_forward", getRewardForward());
        } else {
            info.put("reward_run", getRewardForward());
        }
        info.put("reward_ctrl", -getRewardCtrl());

        return new StepResult<>(observation, reward, false, false, info);
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code HalfCheetahEnv._get_rew}.</p>
     *
     * @param xVelocity the forward velocity
     * @param action    the action
     * @return the reward
     */
    public double getRew(double xVelocity, double[] action) {
        double forwardReward = forwardRewardWeight * xVelocity;
        double ctrlCost = controlCost(action);
        this.rewardForward = forwardReward;
        this.rewardCtrl = ctrlCost;
        return forwardReward - ctrlCost;
    }

    /** The forward-reward term of the last step. */
    private double rewardForward;

    /** The control-cost term of the last step. */
    private double rewardCtrl;

    /**
     * The forward-reward term of the last step.
     *
     * @return the forward reward
     */
    public double getRewardForward() {
        return rewardForward;
    }

    /**
     * The control-cost term of the last step.
     *
     * @return the control cost
     */
    public double getRewardCtrl() {
        return rewardCtrl;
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

        // Python: `qpos = self.init_qpos + self.np_random.uniform(low=-s, high=s, size=nq)`
        double[] qpos = initQpos.clone();
        double[] dqpos = perturb(model.nq(), -resetNoiseScale, resetNoiseScale);
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += dqpos[i];
        }

        // Python (v5): `qvel = self.init_qvel + reset_noise_scale * self.np_random.standard_normal(nv)`
        double[] qvel = initQvel.clone();
        double[] dqvel = velocityPerturbation();
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
        }

        setState(qpos, qvel);

        return ObsResult.of(getObs(), resetInfo());
    }

    /**
     * The perturbation of the initial velocity — a scaled standard normal.
     *
     * <p>★ Python parity ★ — v5 draws a standard normal and scales it by
     * {@code reset_noise_scale}; v4 does the same.</p>
     *
     * @return the perturbation
     */
    @Override
    protected double[] velocityPerturbation() {
        double[] normal = ctx.standardNormal(model.nv());
        double[] out = new double[normal.length];
        for (int i = 0; i < normal.length; i++) {
            out[i] = resetNoiseScale * normal[i];
        }
        return out;
    }

    /**
     * The observation vector.
     *
     * <p>Python: {@code np.concatenate((position, velocity)).ravel()}.</p>
     *
     * @return the observation
     */
    @Override
    protected double[] getObs() {
        double[] position = data.qpos();
        double[] velocity = data.qvel();

        double[] pos = excludeCurrentPositions
                ? MuJoCoMath.slice(position, skippedQpos, position.length)
                : position;

        return MuJoCoMath.concat(pos, velocity);
    }

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * <p>★ Python parity ★ — v5 returns a non-empty dictionary.</p>
     *
     * @return the info
     */
    @Override
    protected Map<String, Object> resetInfo() {
        // ★ Python parity ★ — v4 returns an empty dictionary, v5 returns
        //   `{"x_position": self.data.qpos[0]}`.
        if (!v5) {
            return new LinkedHashMap<>();
        }
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", data.qpos()[0]);
        return info;
    }

    /**
     * The control cost of an action.
     *
     * <p>Python: {@code self._ctrl_cost_weight * np.sum(np.square(action))}.</p>
     *
     * @param action the action
     * @return the control cost
     */
    @Override
    public double controlCost(double[] action) {
        return super.controlCost(action);
    }

    @Override
    protected boolean isHealthy() {
        // ★ The HalfCheetah never terminates — it is always "healthy".
        return true;
    }

    @Override
    protected double healthyReward() {
        return 0.0;
    }
}
