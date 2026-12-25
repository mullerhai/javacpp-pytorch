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

import org.bytedeco.pytorch.rl.gymnasium.core.EnvSpec;

/**
 * Walker2d-v3 — the bipedal walker of the "gymnasium-robotics" generation.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/walker2d_v3.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v3} generation is <b>byte-for-byte
 * identical</b> to {@code Walker2d-v4}: the only change was the migration
 * from the {@code mujoco_py} API to the {@code mujoco} API.  This class
 * therefore reuses the {@link Walker2dEnv} implementation with the v4
 * semantics.</p>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class Walker2dV3Env extends Walker2dEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public Walker2dV3Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v3 defaults are exactly the v4 ones.
        super(renderMode, spec,
                1.0,    // forward reward weight
                1e-3,   // control cost weight
                1.0,    // healthy reward
                true,   // terminate when unhealthy
                0.8, 2.0,   // healthy z range
                -1.0, 1.0,  // healthy angle range
                5e-3,   // reset noise scale
                true,   // exclude the current positions
                // ★ The v3 generation uses the v4 semantics.
                false);
    }
}
