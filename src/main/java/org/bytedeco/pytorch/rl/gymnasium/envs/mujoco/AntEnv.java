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

/**
 * Ant-v4 / Ant-v5 — a quadruped robot that has to walk forward.
 *
 * <p>A 1:1 Java port of {@code gymnasium/envs/mujoco/ant_v4.py}
 * (Gymnasium 1.4.0).</p>
 *
 * <h2>Observation Space</h2>
 *
 * Type: Box(-inf, +inf, (27,), dtype=float64) — {@code [qpos[2:], qvel]}.
 * The leading XY position of the torso is excluded by default.  With
 * {@code use_contact_forces} the observation grows by 84 entries (the clipped
 * external contact forces of the 14 bodies × 6 axes).
 *
 * <h2>Action Space</h2>
 *
 * Type: Box(-1, +1, (8,), dtype=float32) — the 8 joint torques.
 *
 * <h2>Reward &amp; termination</h2>
 *
 * <pre>
 *   reward = forward_reward + healthy_reward - ctrl_cost
 *   forward_reward = (x_after - x_before) / dt
 *   healthy_reward = 1.0 if healthy else 0.0
 *   ctrl_cost      = 0.5 * sum(action^2)
 * </pre>
 *
 * <p>The episode terminates when the torso's z height leaves
 * {@code [0.2, 1.0]} or the state becomes non-finite.</p>
 *
 * @see <a href="https://gymnasium.farama.org/environments/mujoco/ant/">Gymnasium Ant</a>
 */
public class AntEnv extends ForwardLocomotionEnv {

    /** Python: {@code frame_skip = 5}. */
    private static final int FRAME_SKIP = 5;

    /** The name of the body whose XY position drives the forward reward. */
    private static final String TORSO = "torso";

    /** The lower bound of the healthy z range. */
    private final double healthyZMin;

    /** The upper bound of the healthy z range. */
    private final double healthyZMax;

    /** Whether the external contact forces are part of the observation. */
    private final boolean useContactForces;

    /** The weight of the contact cost. */
    private final double contactCostWeight;

    /** The lower bound of the clipped contact forces. */
    private final double contactForceMin;

    /** The upper bound of the clipped contact forces. */
    private final double contactForceMax;

    /** Python: {@code DEFAULT_CAMERA_CONFIG = {"distance": 4.0}}. */
    public static final double DEFAULT_CAMERA_DISTANCE = 4.0;

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public AntEnv(String renderMode, EnvSpec<double[], double[]> spec) {
        this(renderMode, spec, 0.5, false, 5e-4, 1.0, true, 0.2, 1.0, -1.0, 1.0, 0.1, true);
    }

    /**
     * Create the environment with the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in:</p>
     * <ul>
     *   <li>the contact forces in the observation: v4 includes the full
     *       {@code cfrc_ext} block (84 entries), v5 only the part after
     *       the first body (78 entries);</li>
     *   <li>the default of the contact-force switch: v4 has
     *       {@code use_contact_forces=False} (27 observation entries),
     *       v5 has {@code include_cfrc_ext_in_observation=True}
     *       (105 observation entries);</li>
     *   <li>the health bonus: v4 grants it also when the robot is
     *       unhealthy but the episode does not terminate, v5 does not;</li>
     *   <li>the position source of the info dictionary: v4 uses the
     *       torso's centre of mass, v5 the torso body's {@code xpos}.</li>
     * </ul>
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     * @param v5         {@code true} for the v5 semantics
     */
    public AntEnv(String renderMode, EnvSpec<double[], double[]> spec, boolean v5) {
        this(renderMode, spec,
                0.5,                                   // ctrl cost weight
                v5,                                    // use contact forces
                5e-4,                                  // contact cost weight
                1.0,                                   // healthy reward
                true,                                  // terminate when unhealthy
                0.2, 1.0,                              // healthy z range
                -1.0, 1.0,                             // contact force range
                0.1,                                   // reset noise scale
                true,                                  // exclude positions
                v5);
    }

    /**
     * Create the environment with explicit parameters.
     *
     * @param renderMode                the render mode (may be null)
     * @param spec                      the environment specification (may be null)
     * @param ctrlCostWeight            the control-cost weight
     * @param useContactForces          whether to include the contact forces
     * @param contactCostWeight         the contact-cost weight
     * @param healthyReward             the health bonus
     * @param terminateWhenUnhealthy    whether to terminate when unhealthy
     * @param healthyZMin               the lower bound of the healthy z range
     * @param healthyZMax               the upper bound of the healthy z range
     * @param contactForceMin           the lower clip bound of the contact forces
     * @param contactForceMax           the upper clip bound of the contact forces
     * @param resetNoiseScale           the initial-state perturbation scale
     * @param excludeCurrentPositions   whether to strip the leading XY position
     */
    public AntEnv(String renderMode, EnvSpec<double[], double[]> spec,
                  double ctrlCostWeight, boolean useContactForces, double contactCostWeight,
                  double healthyReward, boolean terminateWhenUnhealthy,
                  double healthyZMin, double healthyZMax,
                  double contactForceMin, double contactForceMax,
                  double resetNoiseScale, boolean excludeCurrentPositions) {
        this(renderMode, spec, ctrlCostWeight, useContactForces, contactCostWeight,
                healthyReward, terminateWhenUnhealthy, healthyZMin, healthyZMax,
                contactForceMin, contactForceMax, resetNoiseScale,
                excludeCurrentPositions, true);
    }

    /**
     * Create the environment with explicit parameters and an explicit
     * generation.
     *
     * @param renderMode                the render mode (may be null)
     * @param spec                      the environment specification (may be null)
     * @param ctrlCostWeight            the control-cost weight
     * @param useContactForces          whether to include the contact forces
     * @param contactCostWeight         the contact-cost weight
     * @param healthyReward             the health bonus
     * @param terminateWhenUnhealthy    whether to terminate when unhealthy
     * @param healthyZMin               the lower bound of the healthy z range
     * @param healthyZMax               the upper bound of the healthy z range
     * @param contactForceMin           the lower clip bound of the contact forces
     * @param contactForceMax           the upper clip bound of the contact forces
     * @param resetNoiseScale           the initial-state perturbation scale
     * @param excludeCurrentPositions   whether to strip the leading XY position
     * @param v5                        whether the v5 semantics are used
     */
    public AntEnv(String renderMode, EnvSpec<double[], double[]> spec,
                  double ctrlCostWeight, boolean useContactForces, double contactCostWeight,
                  double healthyReward, boolean terminateWhenUnhealthy,
                  double healthyZMin, double healthyZMax,
                  double contactForceMin, double contactForceMax,
                  double resetNoiseScale, boolean excludeCurrentPositions,
                  boolean v5) {
        super("ant.xml", FRAME_SKIP, obsSize(useContactForces, excludeCurrentPositions, v5),
                1.0 /* forward reward weight */, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, 2 /* skipped qpos */,
                renderMode, spec, v5);
        this.useContactForces = useContactForces;
        this.contactCostWeight = contactCostWeight;
        this.healthyRewardValue = healthyReward;
        this.terminateWhenUnhealthy = terminateWhenUnhealthy;
        this.healthyZMin = healthyZMin;
        this.healthyZMax = healthyZMax;
        this.contactForceMin = contactForceMin;
        this.contactForceMax = contactForceMax;
    }

    /** The health bonus granted while healthy. */
    private final double healthyRewardValue;

    /** Whether the episode terminates when the robot becomes unhealthy. */

    /**
     * The observation size for the given configuration.
     *
     * <p>Python: {@code obs_size = 27; if not exclude_current_positions:
     * obs_shape += 2; if use_contact_forces: obs_shape += 84}.</p>
     *
     * <p>★ Python parity ★ — v4 appends the <i>full</i> {@code cfrc_ext}
     * block (14 bodies × 6 axes = 84 entries), v5 appends only the part
     * after the first body (13 × 6 = 78 entries).</p>
     *
     * @param useContactForces        whether the contact forces are included
     * @param excludeCurrentPositions whether the leading XY is stripped
     * @param v5                      whether the v5 semantics are used
     * @return the observation size
     */
    private static int obsSize(boolean useContactForces, boolean excludeCurrentPositions,
                                boolean v5) {
        // ★ Python parity (v4) ★ —
        //   `obs_shape = 27` — the Ant's qpos has 15 entries and its qvel 14,
        //   so 29 entries minus the 2 excluded XY positions gives 27.
        int n = 27;
        if (!excludeCurrentPositions) {
            n += 2;
        }
        if (useContactForces) {
            n += v5 ? 78 : 84;
        }
        return n;
    }

    /**
     * The reward of a step and its individual terms.
     *
     * <p>★ Python parity ★ — direct port of {@code AntEnv._get_rew}
     * (the v5 variant):</p>
     *
     * <pre>{@code
     * def _get_rew(self, x_velocity: float, action):
     *     forward_reward = x_velocity * self._forward_reward_weight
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
     *         "reward_forward": forward_reward,
     *         "reward_ctrl": -ctrl_cost,
     *         "reward_contact": -contact_cost,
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
        double contactCost = contactCost();
        double costs = ctrlCost + contactCost;

        this.rewardForward = forwardReward;
        this.rewardCtrl = ctrlCost;
        this.rewardContact = contactCost;
        this.rewardSurvive = healthyReward;
        return rewards - costs;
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

    @Override
    public StepResult<double[]> step(double[] action) {
        // Python: `xy_position_before = self.get_body_com("torso")[:2].copy()`
        //   (v5: `self.data.body(self._main_body).xpos[:2].copy()` — the
        //   default `main_body` is the integer 1, which is the torso.)
        double[] before = bodyCom(TORSO);

        doSimulation(action);

        // Python: `xy_position_after = self.get_body_com("torso")[:2].copy()`
        double[] after = bodyCom(TORSO);

        // Python: `xy_velocity = (xy_position_after - xy_position_before) / self.dt`
        double xVelocity = forwardVelocity(before[0], after[0]);
        double yVelocity = forwardVelocity(before[1], after[1]);

        double forwardReward = forwardRewardWeight * xVelocity;
        double healthyReward = healthyReward();

        double rewards = forwardReward + healthyReward;
        double ctrlCost = controlCost(action);

        boolean terminated = !isHealthy() && terminateWhenUnhealthy;

        double[] observation = getObs();

        // ★ Python parity ★ — the two generations differ in the cost
        //   composition:
        //   v4: the contact cost is only added when
        //        `use_contact_forces` is enabled;
        //   v5: the contact cost is always part of the costs.
        double contactCost = 0.0;
        if (!v5) {
            if (useContactForces) {
                contactCost = contactCost();
            }
        } else {
            contactCost = contactCost();
        }
        double costs = ctrlCost + contactCost;
        double reward = rewards - costs;

        // ★ Python parity ★ — the info dictionaries differ as well:
        //   v4: `reward_forward` / `reward_ctrl` / `reward_survive` plus
        //       the legacy `forward_reward` key, and the positions come
        //       from the torso's centre of mass;
        //   v5: `reward_forward` / `reward_ctrl` / `reward_contact` /
        //       `reward_survive`, and the positions come from the torso
        //       body's `xpos`.
        Map<String, Object> info = new LinkedHashMap<>();
        if (v5) {
            info.put("x_position", data.qpos()[0]);
            info.put("y_position", data.qpos()[1]);
            info.put("distance_from_origin",
                    MuJoCoMath.norm(new double[]{data.qpos()[0], data.qpos()[1]}));
            info.put("x_velocity", xVelocity);
            info.put("y_velocity", yVelocity);
            info.put("reward_forward", forwardReward);
            info.put("reward_ctrl", -ctrlCost);
            info.put("reward_contact", -contactCost);
            info.put("reward_survive", healthyReward);
        } else {
            info.put("reward_forward", forwardReward);
            info.put("reward_ctrl", -ctrlCost);
            info.put("reward_survive", healthyReward);
            info.put("x_position", after[0]);
            info.put("y_position", after[1]);
            info.put("distance_from_origin",
                    MuJoCoMath.norm(new double[]{after[0], after[1]}));
            info.put("x_velocity", xVelocity);
            info.put("y_velocity", yVelocity);
            info.put("forward_reward", forwardReward);

            if (useContactForces) {
                // ★ Python overwrites "reward_ctrl" with the contact cost ★
                info.put("reward_ctrl", -contactCost);
            }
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
     * <p>★ Python parity ★ — direct port of {@code AntEnv.reset_model}:</p>
     *
     * <pre>{@code
     * qpos = self.init_qpos + self.np_random.uniform(low=-s, high=s, size=self.model.nq)
     * qvel = self.init_qvel + self._reset_noise_scale * self.np_random.standard_normal(self.model.nv)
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

        // Python: `qvel = self.init_qvel + self._reset_noise_scale * self.np_random.standard_normal(nv)`
        double[] qvel = initQvel.clone();
        double[] dqvel = velocityPerturbation();
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
        }

        setState(qpos, qvel);

        return getObs();
    }

    /**
     * The perturbation of the initial velocity.
     *
     * <p>Python's Ant uses a scaled standard normal (unlike the uniform draw
     * of most other environments): {@code qvel = init_qvel + s * N(0, 1)}.</p>
     *
     * @return the perturbation
     */
    @Override
    protected double[] velocityPerturbation() {
        double[] g = ctx.standardNormal(model.nv());
        double[] out = new double[model.nv()];
        for (int i = 0; i < out.length; i++) {
            out[i] = resetNoiseScale * g[i];
        }
        return out;
    }

    /**
     * The observation vector.
     *
     * <p>Python: {@code np.concatenate((position[2:], velocity))} plus the
     * clipped contact forces when they are enabled.</p>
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

        if (useContactForces) {
            // ★ Python parity ★ —
            //   v4: `self.contact_forces.flat.copy()` (the full block)
            //   v5: `self.contact_forces[1:].flatten()` (the first body is
            //       dropped)
            double[] forces = contactForces();
            if (v5) {
                forces = MuJoCoMath.slice(forces, 6, forces.length);
            }
            return MuJoCoMath.concat(pos, velocity, forces);
        }
        return MuJoCoMath.concat(pos, velocity);
    }

    /**
     * The clipped external contact forces.
     *
     * <p>Python: {@code np.clip(self.data.cfrc_ext, min_value, max_value)}.</p>
     *
     * @return the clipped contact forces
     */
    protected double[] contactForces() {
        return MuJoCoMath.clip(data.cfrcExt(), contactForceMin, contactForceMax);
    }

    /**
     * The contact cost.
     *
     * <p>Python: {@code self._contact_cost_weight * np.sum(np.square(contact_forces))}.</p>
     *
     * @return the contact cost
     */
    protected double contactCost() {
        return contactCostWeight * MuJoCoMath.sumSquares(contactForces());
    }

    /**
     * Whether the robot is still healthy.
     *
     * <p>Python: {@code np.isfinite(state).all() and min_z <= state[2] <= max_z}
     * — note that {@code state[2]} is the torso z height, because the state
     * vector is {@code [qpos…, qvel…]} and the Ant's first qpos entries are
     * the torso x/y position.</p>
     *
     * @return {@code true} when healthy
     */
    @Override
    protected boolean isHealthy() {
        double[] state = stateVector();
        boolean finite = allFinite(state);
        return finite && healthyZMin <= state[2] && state[2] <= healthyZMax;
    }

    /**
     * The health bonus.
     *
     * <p>Python: {@code float(self.is_healthy or self._terminate_when_unhealthy)
     * * self._healthy_reward} — note the {@code or}, so the bonus is granted
     * even when the robot is unhealthy as long as the episode does not
     * terminate.</p>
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
