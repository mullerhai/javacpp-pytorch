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
 * Swimmer-v4 / Swimmer-v5 — a planar swimmer that has to move forward.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/swimmer_v4.py} and
 * {@code gymnasium/envs/mujoco/swimmer_v5.py} (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (8,), dtype=float64) — {@code [qpos[2:], qvel]}.
 * With {@code excludeCurrentPositions = false} the observation grows to
 * {@code (10,)}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (2,), dtype=float32) — the 2 rotor torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward - ctrl_cost
 *   terminated = false
 * </pre>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/swimmer/">Gymnasium Swimmer</a>
 */
public class SwimmerEnv extends ForwardLocomotionEnv {

    /** Python: {@code frame_skip = 4}. */
    private static final int FRAME_SKIP = 4;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public SwimmerEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 1e-4, 0.1, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in the
     * info dictionary: v4 reports {@code reward_fwd} and the legacy
     * {@code forward_reward} key, v5 reports {@code reward_forward}.</p>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public SwimmerEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec, 1.0, 1e-4, 0.1, true, v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     */
    public SwimmerEnv(String renderMode, EnvSpec<double[], double[]> spec,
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
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param v5                      whether the v5 semantics are used
     */
    public SwimmerEnv(String renderMode, EnvSpec<double[], double[]> spec,
                      double forwardRewardWeight, double ctrlCostWeight,
                      double resetNoiseScale, boolean excludeCurrentPositions,
                      boolean v5) {
        super("swimmer.xml", FRAME_SKIP,
                excludeCurrentPositions ? 8 : 10,
                forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, 2 /* skipped qpos */,
                renderMode, spec, v5);
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `xy_position_before = self.data.qpos[0:2].copy()`
        double[] before = MuJoCoMath.slice(data.qpos(), 0, 2);

        doSimulation(action);

        double[] after = MuJoCoMath.slice(data.qpos(), 0, 2);

        double xVelocity = forwardVelocity(before[0], after[0]);
        double yVelocity = forwardVelocity(before[1], after[1]);

        double[] observation = getObs();
        double reward = getRew(xVelocity, action);

        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", after[0]);
        info.put("y_position", after[1]);
        info.put("distance_from_origin", MuJoCoMath.norm(after));
        info.put("x_velocity", xVelocity);
        info.put("y_velocity", yVelocity);
        // ★ Python parity ★ — v4 uses the legacy `reward_fwd` key and
        //   additionally reports `forward_reward`; v5 renamed the key to
        //   `reward_forward` and dropped the legacy one.
        if (v5) {
            info.put("reward_forward", getRewardForward());
        } else {
            info.put("reward_fwd", getRewardForward());
            info.put("forward_reward", getRewardForward());
        }
        info.put("reward_ctrl", -getRewardCtrl());

        return new StepResult<>(observation, reward, false, false, info);
    }

    /** The forward-reward term of the last step. */
    private double rewardForward;

    /** The control-cost term of the last step. */
    private double rewardCtrl;

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code SwimmerEnv._get_rew}.</p>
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

        // Python: `qvel = self.init_qvel + self.np_random.uniform(low=-s, high=s, size=nv)`
        double[] qvel = initQvel.clone();
        double[] dqvel = velocityPerturbation();
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
        }

        setState(qpos, qvel);

        return ObsResult.of(getObs(), resetInfo());
    }

    /**
     * The perturbation of the initial velocity — a uniform draw.
     *
     * @return the perturbation
     */
    @Override
    protected double[] velocityPerturbation() {
        return perturb(model.nv(), -resetNoiseScale, resetNoiseScale);
    }

    /**
     * The observation vector.
     *
     * <p>Python: {@code np.concatenate([position, velocity]).ravel()}.</p>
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
        //   the position information.
        if (!v5) {
            return new LinkedHashMap<>();
        }
        Map<String, Object> info = new LinkedHashMap<>();
        double[] qpos = data.qpos();
        info.put("x_position", qpos[0]);
        info.put("y_position", qpos[1]);
        info.put("distance_from_origin", MuJoCoMath.norm(MuJoCoMath.slice(qpos, 0, 2)));
        return info;
    }

    /**
     * The control cost of an action.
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
        // ★ The Swimmer never terminates — it is always "healthy".
        return true;
    }

    @Override
    protected double healthyReward() {
        return 0.0;
    }
}
