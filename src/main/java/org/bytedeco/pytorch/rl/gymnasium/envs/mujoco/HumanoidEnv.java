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
 * Humanoid-v4 / Humanoid-v5 — a bipedal humanoid that has to stay upright
 * and walk forward.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/humanoid_v4.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (376,), dtype=float64) — the concatenation of
 * {@code qpos[2:]}, {@code qvel}, {@code cinert}, {@code cvel},
 * {@code qfrc_actuator} and {@code cfrc_ext}.
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (17,), dtype=float32) — the 17 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = 1.25 * forward_reward + 5.0 * healthy_reward - 0.1 * ctrl_cost
 * </pre>
 *
 * <p>The humanoid is healthy when its z height is in {@code (1.0, 2.0)}.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/humanoid/">Gymnasium Humanoid</a>
 */
public class HumanoidEnv extends ForwardLocomotionEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** The lower bound of the healthy z range. */
    private final double healthyZMin;

    /** The upper bound of the healthy z range. */
    private final double healthyZMax;

    /** The health bonus granted while healthy. */
    private final double healthyRewardValue;

    /** The weight of the external-contact cost. */
    private final double contactCostWeight;

    /** The lower clamp bound of the external-contact cost. */
    private final double contactCostMin;

    /** The upper clamp bound of the external-contact cost. */
    private final double contactCostMax;

    /** Whether the episode terminates when the humanoid becomes unhealthy. */

    /** Python: {@code DEFAULT_CAMERA_CONFIG["distance"]}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 3.0;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HumanoidEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 1.25, 0.1, 5.0, true, 1.0, 2.0, 1e-2, true);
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
     * @param healthyZMin             the lower bound of the healthy z range
     * @param healthyZMax             the upper bound of the healthy z range
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     */
    public HumanoidEnv(String renderMode, EnvSpec<double[], double[]> spec,
                       double forwardRewardWeight, double ctrlCostWeight,
                       double healthyReward, boolean terminateWhenUnhealthy,
                       double healthyZMin, double healthyZMax,
                       double resetNoiseScale, boolean excludeCurrentPositions) {
        this(renderMode, spec, forwardRewardWeight, ctrlCostWeight,
                healthyReward, terminateWhenUnhealthy, healthyZMin, healthyZMax,
                resetNoiseScale, excludeCurrentPositions,
                5e-7, -1.0, 1.0);
    }

    /**
     * Create the environment with explicit parameters, including the
     * contact-cost parameters of the v5 variant.
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param healthyReward           the health bonus
     * @param terminateWhenUnhealthy  whether to terminate when unhealthy
     * @param healthyZMin             the lower bound of the healthy z range
     * @param healthyZMax             the upper bound of the healthy z range
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param contactCostWeight       the weight of the external-contact cost
     * @param contactCostMin          the lower clamp bound of the contact cost
     * @param contactCostMax          the upper clamp bound of the contact cost
     */
    public HumanoidEnv(String renderMode, EnvSpec<double[], double[]> spec,
                       double forwardRewardWeight, double ctrlCostWeight,
                       double healthyReward, boolean terminateWhenUnhealthy,
                       double healthyZMin, double healthyZMax,
                       double resetNoiseScale, boolean excludeCurrentPositions,
                       double contactCostWeight,
                       double contactCostMin, double contactCostMax) {
        this(renderMode, spec, forwardRewardWeight, ctrlCostWeight,
                healthyReward, terminateWhenUnhealthy, healthyZMin, healthyZMax,
                resetNoiseScale, excludeCurrentPositions,
                contactCostWeight, contactCostMin, contactCostMax, true);
    }

    /**
     * Create the environment with explicit parameters and an explicit
     * generation.
     *
     * <p>★ Python parity ★ — the observation size depends on the
     * generation:</p>
     * <ul>
     *   <li>v4: {@code Box(-inf, inf, shape=(376,))} (378 without the
     *       position exclusion) — the {@code cinert}, {@code cvel},
     *       {@code qfrc_actuator} and {@code cfrc_ext} blocks are included
     *       in full;</li>
     *   <li>v5: {@code Box(-inf, inf, shape=(348,))} (350 without the
     *       position exclusion) — those blocks lose their leading entries
     *       ({@code cinert[1:]}, {@code cvel[1:]}, {@code qfrc_actuator[6:]}
     *       and {@code cfrc_ext[1:]}).</li>
     * </ul>
     *
     * @param renderMode              the render mode (may be null)
     * @param spec                    the environment specification (may be null)
     * @param forwardRewardWeight     the forward-reward weight
     * @param ctrlCostWeight          the control-cost weight
     * @param healthyReward           the health bonus
     * @param terminateWhenUnhealthy  whether to terminate when unhealthy
     * @param healthyZMin             the lower bound of the healthy z range
     * @param healthyZMax             the upper bound of the healthy z range
     * @param resetNoiseScale         the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param contactCostWeight       the weight of the external-contact cost
     * @param contactCostMin          the lower clamp bound of the contact cost
     * @param contactCostMax          the upper clamp bound of the contact cost
     * @param v5                      whether the v5 semantics are used
     */
    public HumanoidEnv(String renderMode, EnvSpec<double[], double[]> spec,
                       double forwardRewardWeight, double ctrlCostWeight,
                       double healthyReward, boolean terminateWhenUnhealthy,
                       double healthyZMin, double healthyZMax,
                       double resetNoiseScale, boolean excludeCurrentPositions,
                       double contactCostWeight,
                       double contactCostMin, double contactCostMax,
                       boolean v5) {
        // ★ Python parity ★ — the `humanoid.xml` model has a fixed
        //   dimension (nq=24, nv=23, nbody=14), so the observation size
        //   can be derived without loading the model first.
        int obsSize;
        if (v5) {
            // 24 (qpos) + 23 (qvel) - 2 + 13*10 (cinert) + 13*6 (cvel)
            //     + 17 (qfrc_actuator) + 13*6 (cfrc_ext)
            obsSize = 24 + 23 + 13 * 10 + 13 * 6 + 17 + 13 * 6;
            obsSize -= 2 * (excludeCurrentPositions ? 1 : 0);
        } else {
            obsSize = excludeCurrentPositions ? 376 : 378;
        }

        super("humanoid.xml", FRAME_SKIP, obsSize,
                forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, 2 /* skipped qpos */,
                renderMode, spec, v5);
        this.healthyRewardValue = healthyReward;
        this.terminateWhenUnhealthy = terminateWhenUnhealthy;
        this.healthyZMin = healthyZMin;
        this.healthyZMax = healthyZMax;
        this.contactCostWeight = contactCostWeight;
        this.contactCostMin = contactCostMin;
        this.contactCostMax = contactCostMax;
    }

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `xy_position_before = mass_center(self.model, self.data)`
        double[] before = massCenter();

        doSimulation(action);

        double[] after = massCenter();

        double xVelocity = forwardVelocity(before[0], after[0]);
        double yVelocity = forwardVelocity(before[1], after[1]);

        double ctrlCost = controlCost(action);
        double forwardReward = forwardRewardWeight * xVelocity;
        double healthyReward = healthyReward();

        double rewards = forwardReward + healthyReward;

        double[] observation = getObs();

        // ★ Python parity ★ — the two generations differ in the cost
        //   composition:
        //   v4: `reward = rewards - ctrl_cost` (the contact cost is a
        //       known upstream bug that always evaluates to 0);
        //   v5: `costs = ctrl_cost + contact_cost;
        //        reward = rewards - costs`.
        //   The grouping matters: Python sums the two costs *first* and
        //   subtracts the sum, so the Java port must not subtract them
        //   one after the other (that would differ by 1 ulp).
        double contactCost = v5 ? contactCost() : 0.0;
        double costs = ctrlCost + contactCost;
        double reward = rewards - costs;
        boolean terminated = !isHealthy() && terminateWhenUnhealthy;

        // ★ Python parity ★ — the info dictionaries differ as well:
        //   v4: `reward_linvel` / `reward_quadctrl` / `reward_alive` plus
        //       the legacy `forward_reward` key;
        //   v5: `reward_survive` / `reward_forward` / `reward_ctrl` /
        //       `reward_contact` plus the tendon information.
        Map<String, Object> info = new LinkedHashMap<>();
        if (v5) {
            info.put("x_position", data.qpos()[0]);
            info.put("y_position", data.qpos()[1]);
            info.put("tendon_length", data.tenLength());
            info.put("tendon_velocity", data.tenVelocity());
            info.put("distance_from_origin",
                    MuJoCoMath.norm(new double[]{data.qpos()[0], data.qpos()[1]}));
            info.put("x_velocity", xVelocity);
            info.put("y_velocity", yVelocity);
            info.put("reward_survive", healthyReward);
            info.put("reward_forward", forwardReward);
            info.put("reward_ctrl", -ctrlCost);
            info.put("reward_contact", -contactCost);
        } else {
            info.put("reward_linvel", forwardReward);
            info.put("reward_quadctrl", -ctrlCost);
            info.put("reward_alive", healthyReward);
            info.put("x_position", after[0]);
            info.put("y_position", after[1]);
            info.put("distance_from_origin", MuJoCoMath.norm(new double[]{after[0], after[1]}));
            info.put("x_velocity", xVelocity);
            info.put("y_velocity", yVelocity);
            info.put("forward_reward", forwardReward);
        }

        return new StepResult<>(observation, reward, terminated, false, info);
    }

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
        info.put("tendon_length", data.tenLength());
        info.put("tendon_velocity", data.tenVelocity());
        info.put("distance_from_origin", MuJoCoMath.norm(MuJoCoMath.slice(qpos, 0, 2)));
        return info;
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

        return ObsResult.of(resetModel(), resetInfo());
    }

    /**
     * Reset the robot degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of {@code HumanoidEnv.reset_model}.</p>
     *
     * @return the observation after the reset
     */
    @Override
    public double[] resetModel() {
        double[] qpos = initQpos.clone();
        double[] dqpos = perturb(model.nq(), -resetNoiseScale, resetNoiseScale);
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += dqpos[i];
        }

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
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code HumanoidEnv._get_rew}
     * (the v5 variant):</p>
     *
     * <pre>{@code
     * def _get_rew(self, x_velocity: float, action):
     *     forward_reward = self._forward_reward_weight * x_velocity
     *     healthy_reward = self.healthy_reward
     *     rewards = forward_reward + healthy_reward
     *
     *     ctrl_cost = self.control_cost(action)
     *     contact_cost = self.contact_cost
     *     costs = ctrl_cost + contact_cost
     *
     *     reward = rewards - costs
     *
     *     reward_info = {
     *         "reward_survive": healthy_reward,
     *         "reward_forward": forward_reward,
     *         "reward_ctrl": -ctrl_cost,
     *         "reward_contact": -contact_cost,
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
        double contactCost = contactCost();
        double costs = ctrlCost + contactCost;

        this.rewardForward = forwardReward;
        this.rewardCtrl = ctrlCost;
        this.rewardContact = contactCost;
        this.rewardSurvive = healthyReward;
        return rewards - costs;
    }

    /**
     * The control cost of an action.
     *
     * <p>★ Python parity ★ — the Humanoid is one of the environments that
     * compute the control cost from the <b>applied</b> control vector
     * ({@code data.ctrl}) rather than from the raw action:</p>
     *
     * <pre>{@code
     * def control_cost(self, action):
     *     control_cost = self._ctrl_cost_weight * np.sum(np.square(self.data.ctrl))
     *     return control_cost
     * }</pre>
     *
     * <p>Because {@code data.ctrl} is a float64 array and the weight is a
     * Python float, the whole expression is evaluated in double precision.
     * The other locomotion environments use the float32 action instead,
     * which is why they produce a slightly different value.</p>
     *
     * @param action the action (ignored — the applied control is used)
     * @return the control cost
     */
    @Override
    protected double controlCost(double[] action) {
        return ctrlCostWeight * MuJoCoMath.sumSquares(data.ctrl());
    }

    /**
     * The clamped external-contact cost.
     *
     * <p>★ Python parity ★ — direct port of
     * {@code HumanoidEnv.contact_cost}:</p>
     *
     * <pre>{@code
     * def contact_cost(self):
     *     contact_forces = self.data.cfrc_ext
     *     contact_cost = self._contact_cost_weight * np.sum(np.square(contact_forces))
     *     min_cost, max_cost = self._contact_cost_range
     *     contact_cost = np.clip(contact_cost, min_cost, max_cost)
     *     return contact_cost
     * }</pre>
     *
     * @return the contact cost
     */
    public double contactCost() {
        double[] contactForces = data.cfrcExt();
        double cost = contactCostWeight * MuJoCoMath.sumSquares(contactForces);
        return Math.max(contactCostMin, Math.min(contactCostMax, cost));
    }

    /** The forward-reward term of the last step. */
    private double rewardForward;

    /** The control-cost term of the last step. */
    private double rewardCtrl;

    /** The contact-cost term of the last step. */
    private double rewardContact;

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
     * The contact-cost term of the last step.
     *
     * @return the contact cost
     */
    public double getRewardContact() {
        return rewardContact;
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
     * The observation vector.
     *
     * <p>Python: the concatenation of {@code position}, {@code velocity},
     * {@code com_inertia}, {@code com_velocity}, {@code actuator_forces} and
     * {@code external_contact_forces}.</p>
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

        // ★ Python parity ★ — the observation layout changed between the
        // two generations:
        //   v4: the *full* `cinert`, `cvel`, `qfrc_actuator` and `cfrc_ext`
        //       blocks (376 elements in total);
        //   v5: the blocks are stripped of their leading entries —
        //       `cinert[1:]`, `cvel[1:]`, `qfrc_actuator[6:]` and
        //       `cfrc_ext[1:]` (348 elements in total).
        if (!v5) {
            return MuJoCoMath.concat(pos, velocity,
                    data.cinert(), data.cvel(),
                    data.qfrcActuator(), data.cfrcExt());
        }

        double[] comInertia = MuJoCoMath.slice(data.cinert(), 10, data.cinert().length);
        double[] comVelocity = MuJoCoMath.slice(data.cvel(), 6, data.cvel().length);
        double[] actuatorForces = MuJoCoMath.slice(data.qfrcActuator(), 6,
                data.qfrcActuator().length);
        double[] externalContactForces = MuJoCoMath.slice(data.cfrcExt(), 6,
                data.cfrcExt().length);

        return MuJoCoMath.concat(pos, velocity, comInertia, comVelocity,
                actuatorForces, externalContactForces);
    }

    /**
     * The XY position of the centre of mass.
     *
     * <p>Python (v4 / v5):</p>
     * <pre>{@code
     * num = np.einsum("b,bj->j", model.body_mass, data.xipos)
     * denom = model.body_mass.sum()
     * return (num / denom)[0:2]
     * }</pre>
     *
     * @return the XY position of the centre of mass
     */
    protected double[] massCenter() {
        double[] mass = model.bodyMass();
        double[] xipos = data.xipos();

        int nbody = mass.length;
        double denom = 0.0;
        for (double m : mass) {
            denom += m;
        }

        // ★ Python parity ★ — `np.einsum("b,bj->j", model.body_mass,
        //   data.xipos)` uses a SIMD dot product whose summation order is
        //   not the naive left-to-right one.
        double[] num = MuJoCoMath.einsumMassTimesPosition(mass, xipos);
        return new double[]{num[0] / denom, num[1] / denom};
    }

    /**
     * The XY position of the centre of mass, computed the way the
     * <b>legacy (v2 / v3)</b> generation does it.
     *
     * <p>Python (v2 / v3):</p>
     * <pre>{@code
     * def mass_center(model, sim):
     *     mass = np.expand_dims(model.body_mass, axis=1)
     *     xpos = sim.data.xipos
     *     return (np.sum(mass * xpos, axis=0) / np.sum(mass))[0:2].copy()
     * }</pre>
     *
     * <p>★ Python parity ★ — the legacy generation multiplies <b>first</b>
     * and sums afterwards ({@code np.sum(mass * xpos, axis=0)}), while the
     * modern one contracts with {@code np.einsum}.  The two differ in the
     * last bits: {@code einsum} accumulates with a fused multiply-add,
     * whereas {@code np.sum} adds the already-rounded products.</p>
     *
     * @return the XY position of the centre of mass
     */
    protected double[] legacyMassCenter() {
        double[] mass = model.bodyMass();
        double[] xipos = data.xipos();
        int nbody = mass.length;

        // Python: `np.sum(mass * xpos, axis=0)` — the products are rounded
        //   to double precision *before* they are accumulated.
        double wx = 0.0;
        double wy = 0.0;
        for (int i = 0; i < nbody; i++) {
            wx += mass[i] * xipos[i * 3];
            wy += mass[i] * xipos[i * 3 + 1];
        }

        // Python: `np.sum(mass)` — NumPy's pairwise summation.
        double denom = MuJoCoMath.pairwiseSum(mass);

        return new double[]{wx / denom, wy / denom};
    }

    /**
     * Whether the humanoid is still healthy.
     *
     * <p>Python: {@code min_z < self.data.qpos[2] < max_z}.</p>
     *
     * @return {@code true} when healthy
     */
    @Override
    protected boolean isHealthy() {
        double z = data.qpos()[2];
        return healthyZMin < z && z < healthyZMax;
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
