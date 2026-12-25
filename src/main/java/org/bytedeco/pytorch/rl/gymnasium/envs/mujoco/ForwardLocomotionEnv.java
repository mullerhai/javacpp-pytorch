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
 * Shared behaviour of the "forward locomotion" MuJoCo environments
 * (HalfCheetah, Hopper, Walker2d, Swimmer, Ant, Humanoid).
 *
 * <p>All of them share the same skeleton:</p>
 * <ul>
 *   <li>the observation is {@code [qpos…, qvel…]} (with the leading XY
 *       position optionally stripped) and sometimes the contact forces;</li>
 *   <li>the reward is
 *       {@code forward_reward + healthy_reward - ctrl_cost (+ contact_cost)};</li>
 *   <li>the episode ends when the robot becomes unhealthy.</li>
 * </ul>
 *
 * <p>What differs between the members is the exact reward composition, the
 * health predicate and the observation layout, so those are the extension
 * points of this class.</p>
 */
public abstract class ForwardLocomotionEnv extends MujocoEnv {

    /** Weight of the forward-velocity reward. */
    protected final double forwardRewardWeight;

    /** Weight of the control cost. */
    protected final double ctrlCostWeight;

    /** Scale of the initial-state perturbation. */
    protected final double resetNoiseScale;

    /** Whether the leading XY position is stripped from the observation. */
    protected final boolean excludeCurrentPositions;

    /** Number of leading {@code qpos} entries that the observation drops. */
    protected final int skippedQpos;

    /**
     * Whether the episode terminates when the robot becomes unhealthy.
     *
     * <p>★ Python parity ★ — Python's {@code _terminate_when_unhealthy}
     * flag, which drives both the {@code terminated} property and the
     * healthy reward.</p>
     */
    protected boolean terminateWhenUnhealthy = false;

    /**
     * Whether the v5 semantics are used.
     *
     * <p>★ Python parity ★ — the v4 and v5 generations of the locomotion
     * environments differ in two places:</p>
     * <ul>
     *   <li>the health bonus:
     *       <ul>
     *         <li>v4: {@code float(is_healthy or _terminate_when_unhealthy)
     *             * healthy_reward}</li>
     *         <li>v5: {@code is_healthy * healthy_reward}</li>
     *       </ul>
     *   </li>
     *   <li>the {@code info} dictionary: v4 reports
     *       {@code reward_forward} / {@code reward_ctrl} / {@code reward_survive},
     *       v5 reports the same three keys plus the position information.</li>
     * </ul>
     *
     * <p>The default constructors of the individual environments use the
     * <b>v5</b> semantics, because those are the current upstream
     * versions.</p>
     */
    protected boolean v5 = true;

    /**
     * Select the v4 or the v5 semantics.
     *
     * <p>★ Python parity ★ — the two upstream generations differ in the
     * health bonus and in the {@code info} dictionary; see
     * {@link #v5} for the details.</p>
     *
     * @param v5 {@code true} for the v5 semantics, {@code false} for v4
     * @return this environment, for chaining
     */
    public ForwardLocomotionEnv withV5(boolean v5) {
        this.v5 = v5;
        return this;
    }

    /**
     * Whether the v5 semantics are used.
     *
     * @return {@code true} when the v5 semantics apply
     */
    public boolean isV5() {
        return v5;
    }

    /**
     * Create a locomotion environment.
     *
     * @param modelXmlName          the MJCF file name
     * @param frameSkip             the number of MuJoCo steps per Gymnasium step
     * @param obsSize               the observation size
     * @param forwardRewardWeight   the forward-reward weight
     * @param ctrlCostWeight        the control-cost weight
     * @param resetNoiseScale       the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param skippedQpos           how many leading {@code qpos} entries to drop
     * @param renderMode            the render mode (may be null)
     * @param spec                  the environment specification (may be null)
     */
    protected ForwardLocomotionEnv(String modelXmlName, int frameSkip, int obsSize,
                                   double forwardRewardWeight, double ctrlCostWeight,
                                   double resetNoiseScale, boolean excludeCurrentPositions,
                                   int skippedQpos,
                                   String renderMode, EnvSpec<double[], double[]> spec) {
        this(modelXmlName, frameSkip, obsSize, forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, skippedQpos, renderMode, spec, true);
    }

    /**
     * Create a locomotion environment with an explicit generation.
     *
     * @param modelXmlName          the MJCF file name
     * @param frameSkip             the number of MuJoCo steps per Gymnasium step
     * @param obsSize               the observation size
     * @param forwardRewardWeight   the forward-reward weight
     * @param ctrlCostWeight        the control-cost weight
     * @param resetNoiseScale       the initial-state perturbation scale
     * @param excludeCurrentPositions whether to strip the leading XY position
     * @param skippedQpos           how many leading {@code qpos} entries to drop
     * @param renderMode            the render mode (may be null)
     * @param spec                  the environment specification (may be null)
     * @param v5                    whether the v5 semantics are used
     */
    protected ForwardLocomotionEnv(String modelXmlName, int frameSkip, int obsSize,
                                   double forwardRewardWeight, double ctrlCostWeight,
                                   double resetNoiseScale, boolean excludeCurrentPositions,
                                   int skippedQpos,
                                   String renderMode, EnvSpec<double[], double[]> spec,
                                   boolean v5) {
        super(modelXmlName, frameSkip,
                new DoubleBox(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY, new long[]{obsSize}),
                // ★ The action space is derived from the model's control range,
                //   exactly like Python's `MujocoEnv._set_action_space()`.
                null,
                renderMode, spec);
        this.forwardRewardWeight = forwardRewardWeight;
        this.ctrlCostWeight = ctrlCostWeight;
        this.resetNoiseScale = resetNoiseScale;
        this.excludeCurrentPositions = excludeCurrentPositions;
        this.skippedQpos = skippedQpos;
        this.v5 = v5;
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

        double[] observation = resetModel();

        return ObsResult.of(observation, resetInfo());
    }

    /**
     * Reset the robot degrees of freedom ({@code qpos} and {@code qvel}).
     *
     * <p>★ Python parity ★ — direct port of {@code reset_model}.  The
     * perturbation of {@code qpos} is always a uniform draw; the
     * perturbation of {@code qvel} differs between the members and is
     * provided by {@link #velocityPerturbation()}.</p>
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

        // The velocity perturbation differs between the members: some use a
        // uniform draw, others a scaled standard normal.
        double[] qvel = initQvel.clone();
        double[] dqvel = velocityPerturbation();
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
        }

        setState(qpos, qvel);

        return getObs();
    }

    /**
     * The perturbation added to the initial velocity vector.
     *
     * <p>Python's {@code reset_model} either uses a uniform draw or a scaled
     * standard normal, depending on the environment.</p>
     *
     * @return the perturbation
     */
    protected abstract double[] velocityPerturbation();

    /**
     * The observation vector.
     *
     * @return the observation
     */
    protected abstract double[] getObs();

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * @return the info
     */
    protected Map<String, Object> resetInfo() {
        // ★ Python parity ★ — upstream returns a *fresh* `{}` on every call.
        return new LinkedHashMap<>();
    }

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * <p>★ Python parity ★ — the v4 environments return an empty
     * dictionary, the v5 ones return the position information:</p>
     * <ul>
     *   <li>HalfCheetah: {@code x_position};</li>
     *   <li>Hopper / Walker2d: {@code x_position},
     *       {@code z_distance_from_origin};</li>
     *   <li>Ant / Swimmer: {@code x_position}, {@code y_position},
     *       {@code distance_from_origin}.</li>
     * </ul>
     *
     * @return the info
     */
    @Override
    public Map<String, Object> getResetInfo() {
        return resetInfo();
    }

    /**
     * The v5 reset info of the locomotion family.
     *
     * @return the info
     */
    protected Map<String, Object> v5ResetInfo() {
        Map<String, Object> info = new LinkedHashMap<>();
        double[] qpos = data.qpos();
        info.put("x_position", qpos[0]);
        info.put("z_distance_from_origin", qpos[skippedQpos] - initQpos[skippedQpos]);
        return info;
    }

    /**
     * Whether the episode has terminated.
     *
     * <p>★ Python parity ★ — direct port of the v4 {@code terminated}
     * property:</p>
     *
     * <pre>{@code
     * @property
     * def terminated(self):
     *     terminated = not self.is_healthy if self._terminate_when_unhealthy else False
     *     return terminated
     * }</pre>
     *
     * @return {@code true} when the episode has terminated
     */
    public boolean terminated() {
        return !isHealthy() && terminateWhenUnhealthy;
    }

    /**
     * Whether the robot is still healthy.
     *
     * @return {@code true} when healthy
     */
    protected abstract boolean isHealthy();

    /**
     * The health bonus granted this step.
     *
     * <p>★ Python parity ★ — the v4 and v5 generations differ here:</p>
     * <pre>{@code
     * # v4
     * def healthy_reward(self):
     *     return float(self.is_healthy or self._terminate_when_unhealthy) * self._healthy_reward
     * # v5
     * def healthy_reward(self):
     *     return self.is_healthy * self._healthy_reward
     * }</pre>
     *
     * @return the bonus
     */
    protected abstract double healthyReward();

    /**
     * The control cost of an action.
     *
     * <p>Python: {@code self._ctrl_cost_weight * np.sum(np.square(action))}.
     * The action space is float32, so NumPy's NEP 50 rules keep the whole
     * expression in float32.</p>
     *
     * @param action the action
     * @return the control cost
     */
    protected double controlCost(double[] action) {
        float[] a = new float[action.length];
        for (int i = 0; i < action.length; i++) {
            a[i] = (float) action[i];
        }
        float sum = MuJoCoMath.sumSquaresF32(a);
        // ★ NEP 50: `1e-3 * float32` rounds the constant to float32 first.
        return (float) ctrlCostWeight * sum;
    }

    /**
     * The forward velocity used by the reward.
     *
     * <p>Python computes the displacement over one Gymnasium step and divides
     * it by {@code dt}.</p>
     *
     * @param before the position before the step
     * @param after  the position after the step
     * @return the velocity
     */
    protected double forwardVelocity(double before, double after) {
        return (after - before) / dt();
    }

    /**
     * Build the {@code info} dictionary of a locomotion step.
     *
     * <p>★ Python parity ★ — the v4 and v5 generations report different
     * keys:</p>
     * <ul>
     *   <li>v4: {@code x_position}, {@code x_velocity} only;</li>
     *   <li>v5: {@code x_position}, {@code x_velocity},
     *       {@code z_distance_from_origin} and the three reward
     *       components {@code reward_forward}, {@code reward_ctrl} and
     *       {@code reward_survive}.</li>
     * </ul>
     *
     * @param xPosition       the final x position
     * @param xVelocity       the forward velocity
     * @param forwardReward   the forward-reward term
     * @param ctrlCost        the control-cost term
     * @param healthyReward   the survival-reward term
     * @param zDistance       the distance of the torso from its origin
     * @return the info dictionary
     */
    protected Map<String, Object> stepInfo(double xPosition, double xVelocity,
                                           double forwardReward, double ctrlCost,
                                           double healthyReward, double zDistance) {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("x_position", xPosition);
        if (v5) {
            info.put("z_distance_from_origin", zDistance);
        }
        info.put("x_velocity", xVelocity);
        if (v5) {
            info.put("reward_forward", forwardReward);
            info.put("reward_ctrl", -ctrlCost);
            info.put("reward_survive", healthyReward);
        }
        return info;
    }
}
