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
 * Shared behaviour of the <b>legacy (v2)</b> MuJoCo environments.
 *
 * <p>★ Why a separate base class ★ — the {@code -v2} generation of the
 * MuJoCo environments predates the big v3 rewrite.  It is much simpler than
 * its modern descendants:</p>
 *
 * <ul>
 *   <li>there is <b>no</b> health predicate: the episode either never
 *       terminates ({@code HalfCheetah}, {@code Swimmer}) or terminates on a
 *       hand-written condition ({@code Hopper}: {@code height > 0.7} and
 *       {@code |angle| < 0.2});</li>
 *   <li>there is <b>no</b> parameterisation: every weight is hard-coded in
 *       the {@code step()} method;</li>
 *   <li>the survival bonus is a constant, not a property;</li>
 *   <li>the {@code info} dictionary uses the old key names
 *       ({@code reward_run} / {@code reward_fwd} / {@code reward_ctrl})
 *       instead of the modern {@code reward_forward} / {@code reward_survive}
 *       / {@code reward_ctrl};</li>
 *   <li>the observation is always {@code [qpos[1:] or qpos[2:], qvel]} with
 *       a hard-coded clipping of the velocities.</li>
 * </ul>
 *
 * <p>The upstream sources of this generation live in the
 * {@code gymnasium-robotics} project (the {@code gymnasium} package itself
 * raises an {@code ImportError} for every {@code -v2} / {@code -v3} id,
 * because they were moved out of the core package).</p>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public abstract class LegacyMujocoEnv extends MujocoEnv {

    /**
     * Create a legacy MuJoCo environment.
     *
     * @param modelXmlName     the MJCF file name
     * @param frameSkip        the number of MuJoCo steps per Gymnasium step
     * @param obsSize          the observation size
     * @param renderMode       the render mode (may be null)
     * @param spec             the environment specification (may be null)
     */
    protected LegacyMujocoEnv(String modelXmlName, int frameSkip, int obsSize,
                              String renderMode, EnvSpec<double[], double[]> spec) {
        super(modelXmlName, frameSkip,
                new DoubleBox(Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY,
                        new long[]{obsSize}),
                null, renderMode, spec);
    }

    /**
     * The observation vector.
     *
     * @return the observation
     */
    protected abstract double[] getObs();

    /**
     * The reward terms of the last step.
     *
     * <p>★ Python parity ★ — the v2 environments report the reward
     * components under the legacy names.</p>
     */
    protected static Map<String, Object> legacyInfo(String forwardKey, double forwardReward,
                                                     double ctrlReward, double ctrlCost) {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put(forwardKey, forwardReward);
        info.put("reward_ctrl", ctrlReward);
        return info;
    }

    /**
     * Reset the environment.
     *
     * <p>★ Python parity ★ — the legacy environments reset the simulation
     * data and then perturb {@code qpos} / {@code qvel}.  The velocity
     * perturbation differs between the members (a uniform draw or a scaled
     * standard normal), so it is delegated to
     * {@link #legacyVelocityPerturbation()}.</p>
     *
     * @param seed    the random seed (negative for "do not reseed")
     * @param options the reset options (may be null)
     * @return the observation and the info
     */
    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Python parity ★ — `mujoco.mj_resetData(model, data)`.
        resetSimulationData();

        return ObsResult.of(resetModel(), getResetInfo());
    }

    /**
     * The {@code info} dictionary returned by {@code reset()}.
     *
     * <p>★ Python parity ★ — the legacy environments return an empty
     * dictionary on reset.</p>
     *
     * @return the info
     */
    @Override
    public Map<String, Object> getResetInfo() {
        return new LinkedHashMap<>();
    }

    /**
     * Reset the robot degrees of freedom.
     *
     * <p>★ Python parity ★ — the legacy environments use a uniform draw for
     * {@code qpos} with a member-specific scale.</p>
     *
     * @return the observation after the reset
     */
    @Override
    public double[] resetModel() {
        double[] qpos = initQpos.clone();
        double[] dqpos = perturb(model.nq(), -resetNoiseScale(), resetNoiseScale());
        for (int i = 0; i < qpos.length; i++) {
            qpos[i] += dqpos[i];
        }

        double[] qvel = initQvel.clone();
        double[] dqvel = legacyVelocityPerturbation();
        for (int i = 0; i < qvel.length; i++) {
            qvel[i] += dqvel[i];
        }

        setState(qpos, qvel);

        return getObs();
    }

    /**
     * The scale of the initial {@code qpos} perturbation.
     *
     * @return the scale
     */
    protected abstract double resetNoiseScale();

    /**
     * The perturbation added to the initial velocity vector.
     *
     * @return the perturbation
     */
    protected abstract double[] legacyVelocityPerturbation();

    /**
     * The control cost of an action.
     *
     * <p>★ Python parity ★ — the legacy environments compute the control
     * cost in <b>float32</b>, because the action space is
     * {@code Box(float32)} and NumPy's NEP 50 rules keep the whole
     * {@code weight * sum(square(action))} expression in float32.</p>
     *
     * @param action the action
     * @param weight the cost weight
     * @return the control cost
     */
    protected static double legacyControlCost(double[] action, double weight) {
        float[] a = new float[action.length];
        for (int i = 0; i < action.length; i++) {
            a[i] = (float) action[i];
        }
        float sum = MuJoCoMath.sumSquaresF32(a);
        return (float) weight * sum;
    }

    /**
     * The control cost of an action, using the member's weight.
     *
     * @param action the action
     * @return the control cost
     */
    protected abstract double controlCost(double[] action);

    /**
     * The forward velocity used by the reward.
     *
     * @param before the position before the step
     * @param after  the position after the step
     * @return the velocity
     */
    protected double legacyForwardVelocity(double before, double after) {
        return (after - before) / dt();
    }
}
