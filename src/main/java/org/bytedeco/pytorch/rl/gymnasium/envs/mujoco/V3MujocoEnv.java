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
 * Shared behaviour of the <b>v3</b> MuJoCo environments.
 *
 * <p>★ Why the v3 generation deserves its own base class ★ — upstream
 * Gymnasium moved the {@code -v2} / {@code -v3} environments into the
 * {@code gymnasium-robotics} project, so the core package raises an
 * {@code ImportError} for those ids.  The {@code -v3} generation is the
 * first "modern" one — it has the health predicate, the parameterised
 * weights and the {@code info} dictionary — but it still differs from the
 * {@code -v4} generation in a few well-defined places:</p>
 *
 * <ul>
 *   <li>{@code Ant-v3} always includes the contact forces in the
 *       observation (111 entries) and always charges the contact cost,
 *       while {@code Ant-v4} makes both optional
 *       ({@code use_contact_forces=False});</li>
 *   <li>{@code Humanoid-v3} charges the contact cost and reports the
 *       legacy reward keys ({@code reward_linvel} / {@code reward_quadctrl}
 *       / {@code reward_alive} / {@code reward_impact}), while
 *       {@code Humanoid-v4} dropped the contact cost (an upstream bug that
 *       made it always zero);</li>
 *   <li>{@code Humanoid-v3} observes the full inertia / velocity / force
 *       blocks (376 entries), while {@code Humanoid-v5} reduced them
 *       (348 entries);</li>
 *   <li>{@code Hopper-v3} / {@code Walker2d-v3} / {@code HalfCheetah-v3}
 *       / {@code Swimmer-v3} are byte-for-byte identical to their
 *       {@code -v4} counterparts — the only change was the migration from
 *       the {@code mujoco_py} API to the {@code mujoco} API.</li>
 * </ul>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public abstract class V3MujocoEnv extends ForwardLocomotionEnv {

    /**
     * Create a v3 locomotion environment.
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
    protected V3MujocoEnv(String modelXmlName, int frameSkip, int obsSize,
                          double forwardRewardWeight, double ctrlCostWeight,
                          double resetNoiseScale, boolean excludeCurrentPositions,
                          int skippedQpos,
                          String renderMode, EnvSpec<double[], double[]> spec) {
        super(modelXmlName, frameSkip, obsSize, forwardRewardWeight, ctrlCostWeight,
                resetNoiseScale, excludeCurrentPositions, skippedQpos, renderMode, spec,
                // ★ The v3 generation uses the *v4* health-bonus semantics
                //   (`float(is_healthy or _terminate_when_unhealthy) * bonus`),
                //   not the stricter v5 rule.
                false);
    }

    @Override
    public ObsResult<double[]> reset(int seed, Options options) {
        if (seed >= 0) {
            ctx.seed(seed);
        }
        ctx.resetSteps();

        // ★ Python parity ★ — `mujoco.mj_resetData(model, data)`.
        resetSimulationData();

        return ObsResult.of(resetModel(), resetInfo());
    }

    @Override
    protected Map<String, Object> resetInfo() {
        // ★ Python parity ★ — the v3 environments return an empty
        //   dictionary on reset.
        return new LinkedHashMap<>();
    }

    /**
     * The {@code info} dictionary of a v3 step.
     *
     * <p>★ Python parity ★ — the v3 generation uses the legacy key names
     * {@code reward_forward} / {@code reward_ctrl} / {@code reward_survive}
     * (or {@code reward_linvel} / {@code reward_quadctrl} /
     * {@code reward_alive} for the humanoid) and additionally reports the
     * position information.</p>
     *
     * @param forwardReward the forward-reward term
     * @param ctrlCost      the control-cost term
     * @param healthyReward the survival-reward term
     * @param xPosition     the final x position
     * @param yPosition     the final y position
     * @param xVelocity     the forward velocity
     * @param yVelocity     the lateral velocity
     * @return the info dictionary
     */
    protected Map<String, Object> v3StepInfo(double forwardReward, double ctrlCost,
                                             double healthyReward, double xPosition,
                                             double yPosition, double xVelocity,
                                             double yVelocity) {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("reward_forward", forwardReward);
        info.put("reward_ctrl", -ctrlCost);
        info.put("reward_survive", healthyReward);
        info.put("x_position", xPosition);
        info.put("y_position", yPosition);
        info.put("distance_from_origin", MuJoCoMath.norm(new double[]{xPosition, yPosition}));
        info.put("x_velocity", xVelocity);
        info.put("y_velocity", yVelocity);
        info.put("forward_reward", forwardReward);
        return info;
    }

    /**
     * The step of a v3 locomotion environment.
     *
     * @param action the action
     * @return the step result
     */
    @Override
    public abstract StepResult<double[]> step(double[] action);
}
