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
 * Hopper-v4 / Hopper-v5 — a one-legged hopper that has to hop forward.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/hopper_v4.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (11,), dtype=float64) — {@code [qpos[1:], clip(qvel)]}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (3,), dtype=float32) — the 3 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward + healthy_reward - ctrl_cost
 * </pre>
 *
 * <p>The robot is healthy when its z height is in {@code (0.7, inf)}, its
 * torso angle is in {@code (-0.2, 0.2)} and all its state values are in
 * {@code (-100, 100)}.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/hopper/">Gymnasium Hopper</a>
 */
public class HopperEnv extends ForwardLocomotionEnv {

    /** Python: {@code frame_skip = 4}. */
    private static final int FRAME_SKIP = 4;

    /** The lower bound of the healthy state range. */
    private final double healthyStateMin;

    /** The upper bound of the healthy state range. */
    private final double healthyStateMax;

    /** The lower bound of the healthy z range. */
    private final double healthyZMin;

    /** The upper bound of the healthy z range. */
    private final double healthyZMax;

    /** The lower bound of the healthy angle range. */
    private final double healthyAngleMin;

    /** The upper bound of the healthy angle range. */
    private final double healthyAngleMax;

    /** The health bonus granted while healthy. */
    private final double healthyRewardValue;

    /** Whether the episode terminates when the robot becomes unhealthy. */

    /** Python: {@code DEFAULT_CAMERA_CONFIG}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 3.0;

    /** Python: {@code DEFAULT_CAMERA_CONFIG["lookat"]}. */
    public static final double[] DEFAULT_CAMERA_LOOKAT = {0.0, 0.0, 1.15};

    /** Python: {@code DEFAULT_CAMERA_CONFIG["elevation"]}. */
    public static final double DEFAULT_CAMERA_ELEVATION = -20.0;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HopperEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.0, 1e-3, 1.0, true,
                -100.0, 100.0, 0.7, Double.POSITIVE_INFINITY, -0.2, 0.2,
                5e-3, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in the
     * health bonus (v4 grants it also when the robot is unhealthy but the
     * episode does not terminate, v5 does not) and in the info
     * dictionary (v5 additionally reports {@code z_distance_from_origin}
     * and the three reward components).</p>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public HopperEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec, 1.0, 1e-3, 1.0, true,
                -100.0, 100.0, 0.7, Double.POSITIVE_INFINITY, -0.2, 0.2,
                5e-3, true, v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param healthyReward           the health bonus
     * @param terminateWhenUnhealthy  whether to terminate when unhealthy
     * @param healthyStateMin         the lower bound of the healthy state range
     * @param healthyStateMax         the upper bound of the healthy state range
     * @param healthyZMin             the lower bound of the healthy z range
     * @param healthyZMax             the upper bound of the healthy z range
     * @param healthyAngleMin         the lower bound of the healthy angle range
     * @param healthyAngleMax         the upper bound of the healthy angle range
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading position
     */
    public HopperEnv(String renderMode, EnvSpec<double[], double[]> spec,
                     double forwardRewardWeight, double ctrlCostWeight,
                     double healthyReward, boolean terminateWhenUnhealthy,
                     double healthyStateMin, double healthyStateMax,
                     double healthyZMin, double healthyZMax,
                     double healthyAngleMin, double healthyAngleMax,
                     double resetNoiseScale, boolean excludeCurrentPositions) {
        this(renderMode, spec, forwardRewardWeight, ctrlCostWeight, healthyReward,
                terminateWhenUnhealthy, healthyStateMin, healthyStateMax, healthyZMin,
                healthyZMax, healthyAngleMin, healthyAngleMax, resetNoiseScale,
                excludeCurrentPositions, true);
    }

    /**
     * Create the environment with explicit parameters and an explicit
     * generation.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param healthyReward           the health bonus
     * @param terminateWhenUnhealthy  whether to terminate when unhealthy
     * @param healthyStateMin         the lower bound of the healthy state range
     * @param healthyStateMax         the upper bound of the healthy state range
     * @param healthyZMin             the lower bound of the healthy z range
     * @param healthyZMax             the upper bound of the healthy z range
     * @param healthyAngleMin         the lower bound of the healthy angle range
     * @param healthyAngleMax         the upper bound of the healthy angle range
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading position
     * @param v5                      whether the v5 semantics are used
     */
    public HopperEnv(String renderMode, EnvSpec<double[], double[]> spec,
                     double forwardRewardWeight, double ctrlCostWeight,
                     double healthyReward, boolean terminateWhenUnhealthy,
                     double healthyStateMin, double healthyStateMax,
                     double healthyZMin, double healthyZMax,
                     double healthyAngleMin, double healthyAngleMax,
                     double resetNoiseScale, boolean excludeCurrentPositions,
                     boolean v5) {
        super("hopper.xml", FRAME_SKIP,
                excludeCurrentPositions ? 11 : 12,
                forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, 1 /* skipped qpos */,
                renderMode, spec, v5);
        this.healthyRewardValue = healthyReward;
        this.terminateWhenUnhealthy = terminateWhenUnhealthy;
        this.healthyStateMin = healthyStateMin;
        this.healthyStateMax = healthyStateMax;
        this.healthyZMin = healthyZMin;
        this.healthyZMax = healthyZMax;
        this.healthyAngleMin = healthyAngleMin;
        this.healthyAngleMax = healthyAngleMax;
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `x_position_before = self.data.qpos[0]`
        double xBefore = data.qpos()[0];

        doSimulation(action);

        // Python: `x_position_after = self.data.qpos[0]`
        double xAfter = data.qpos()[0];
        double xVelocity = forwardVelocity(xBefore, xAfter);

        double ctrlCost = controlCost(action);
        double forwardReward = forwardRewardWeight * xVelocity;
        double healthyReward = healthyReward();

        double rewards = forwardReward + healthyReward;
        double costs = ctrlCost;

        double[] observation = getObs();
        double reward = rewards - costs;
        boolean terminated = !isHealthy() && terminateWhenUnhealthy;

        // ★ Python parity ★ — v4 reports only `x_position` / `x_velocity`,
        // v5 additionally reports `z_distance_from_origin` and the three
        // reward components.
        double zDistance = data.qpos()[1] - initQpos[1];
        Map<String, Object> info = stepInfo(xAfter, xVelocity,
                forwardReward, ctrlCost, healthyReward, zDistance);

        return new StepResult<>(observation, reward, terminated, false, info);
    }

    @Override
    protected Map<String, Object> resetInfo() {
        // ★ Python parity ★ — v4 returns an empty dictionary, v5 returns
        //   `{"x_position": ..., "z_distance_from_origin": ...}`.
        if (!v5) {
            return new LinkedHashMap<>();
        }
        return v5ResetInfo();
    }

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * @return the info
     */
    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Python parity ★ — `mujoco.mj_resetData(model, data)` clears the
        //   previous episode's derived state (notably `qacc_warmstart`).
        resetSimulationData();

        return ObsResult.of(resetModel(), resetInfo());
    }

    /**
     * Reset the robot degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of {@code HopperEnv.reset_model}:</p>
     *
     * <pre>{@code
     * qpos = self.init_qpos + self.np_random.uniform(low=-s, high=s, size=self.model.nq)
     * qvel = self.init_qvel + self.np_random.uniform(low=-s, high=s, size=self.model.nv)
     * self.set_state(qpos, qvel)
     * return self._get_obs()
     * }</pre>
     *
     * @return the observation after the reset
     */
    @Override
    public double[] resetModel() {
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

        return getObs();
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
     * <p>Python: {@code np.concatenate((qpos[1:], np.clip(qvel, -10, 10)))}.</p>
     *
     * @return the observation
     */
    @Override
    protected double[] getObs() {
        double[] position = data.qpos();
        double[] velocity = MuJoCoMath.clipSymmetric(data.qvel(), 10.0);

        double[] pos = excludeCurrentPositions
                ? MuJoCoMath.slice(position, skippedQpos, position.length)
                : position;

        return MuJoCoMath.concat(pos, velocity);
    }

    /**
     * Whether the hopper is still healthy.
     *
     * <p>Python:</p>
     * <pre>{@code
     * z, angle = self.data.qpos[1:3]
     * state = self.state_vector()[2:]
     * healthy_state = np.all(min_state < state < max_state)
     * healthy_z     = min_z < z < max_z
     * healthy_angle = min_angle < angle < max_angle
     * }</pre>
     *
     * @return {@code true} when healthy
     */
    @Override
    protected boolean isHealthy() {
        double[] qpos = data.qpos();
        double z = qpos[1];
        double angle = qpos[2];

        double[] state = MuJoCoMath.slice(stateVector(), 2, stateVector().length);

        boolean healthyState = true;
        for (double s : state) {
            if (!(healthyStateMin < s && s < healthyStateMax)) {
                healthyState = false;
                break;
            }
        }
        boolean healthyZ = healthyZMin < z && z < healthyZMax;
        boolean healthyAngle = healthyAngleMin < angle && angle < healthyAngleMax;

        return healthyState && healthyZ && healthyAngle;
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code HopperEnv._get_rew}
     * (the v5 variant):</p>
     *
     * <pre>{@code
     * def _get_rew(self, x_velocity: float, action):
     *     forward_reward = self._forward_reward_weight * x_velocity
     *     healthy_reward = self.healthy_reward
     *     rewards = forward_reward + healthy_reward
     *
     *     ctrl_cost = self.control_cost(action)
     *     costs = ctrl_cost
     *
     *     reward = rewards - costs
     *
     *     reward_info = {
     *         "reward_forward": forward_reward,
     *         "reward_ctrl": -ctrl_cost,
     *         "reward_survive": healthy_reward,
     *     }
     *     return reward, reward_info
     * }</pre>
     *
     * @param xVelocity the forward velocity
     * @param action    the action
     * @return the reward
     */
    public double getRew(double xVelocity, double[] action) {
        double forwardReward = forwardRewardWeight * xVelocity;
        double healthyReward = healthyReward();
        double rewards = forwardReward + healthyReward;

        double ctrlCost = controlCost(action);
        double costs = ctrlCost;

        this.rewardForward = forwardReward;
        this.rewardCtrl = ctrlCost;
        this.rewardSurvive = healthyReward;
        return rewards - costs;
    }

    /** The forward-reward term of the last step. */
    private double rewardForward;

    /** The control-cost term of the last step. */
    private double rewardCtrl;

    /** The healthy-survival term of the last step. */
    private double rewardSurvive;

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

    /**
     * The healthy-survival term of the last step.
     *
     * @return the survival reward
     */
    public double getRewardSurvive() {
        return rewardSurvive;
    }

    /**
     * The health bonus.
     *
     * @return the bonus
     */
    @Override
    protected double healthyReward() {
        // ★ Python parity ★ —
        //   v4: `float(is_healthy or _terminate_when_unhealthy) * _healthy_reward`
        //   v5: `is_healthy * _healthy_reward`
        boolean bonus = v5 ? isHealthy() : (isHealthy() || terminateWhenUnhealthy);
        return (bonus ? 1.0 : 0.0) * healthyRewardValue;
    }
}
