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

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Hopper-v3 — the hopper of the "gymnasium-robotics" generation.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/hopper_v3.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v3} generation is
 * <b>byte-for-byte identical</b> to {@code Hopper-v4}: the only change was
 * the migration from the {@code mujoco_py} API to the {@code mujoco} API.
 * This class therefore reuses the {@link HopperEnv} implementation with
 * the v4 semantics and only overrides the metadata.</p>
 *
 * <p>The upstream sources live in the {@code gymnasium-robotics} project,
 * because the core {@code gymnasium} package raises an
 * {@code ImportError} for every {@code -v2} / {@code -v3} id:</p>
 *
 * <pre>{@code
 * class HopperEnv(MuJocoPyEnv, utils.EzPickle):
 *     def __init__(self, xml_file="hopper.xml", forward_reward_weight=1.0,
 *                  ctrl_cost_weight=1e-3, healthy_reward=1.0,
 *                  terminate_when_unhealthy=True,
 *                  healthy_state_range=(-100.0, 100.0),
 *                  healthy_z_range=(0.7, float("inf")),
 *                  healthy_angle_range=(-0.2, 0.2),
 *                  reset_noise_scale=5e-3,
 *                  exclude_current_positions_from_observation=True, **kwargs):
 *         ...
 * }</pre>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class HopperV3Env extends HopperEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HopperV3Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v3 defaults are exactly the v4 ones.
        super(renderMode, spec,
                1.0,        // forward reward weight
                1e-3,       // control cost weight
                1.0,        // healthy reward
                true,       // terminate when unhealthy
                -100.0, 100.0, // healthy state range
                0.7, Double.POSITIVE_INFINITY, // healthy z range
                -0.2, 0.2,  // healthy angle range
                5e-3,       // reset noise scale
                true,       // exclude the current positions
                // ★ The v3 generation uses the v4 health-bonus semantics.
                false);
    }
}
