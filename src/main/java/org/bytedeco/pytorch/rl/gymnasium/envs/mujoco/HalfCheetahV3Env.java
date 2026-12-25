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
 * HalfCheetah-v3 — the half cheetah of the "gymnasium-robotics" generation.
 *
 * <p>★ Python parity ★ — direct port of
 * {@code gymnasium_robotics/envs/mujoco/half_cheetah_v3.py}.</p>
 *
 * <p>★ Semantics ★ — the {@code -v3} generation is <b>byte-for-byte
 * identical</b> to {@code HalfCheetah-v4}: the only change was the
 * migration from the {@code mujoco_py} API to the {@code mujoco} API.
 * This class therefore reuses the {@link HalfCheetahEnv} implementation
 * with the v4 semantics.</p>
 *
 * <p>★ Note ★ — the core {@code gymnasium} package raises an
 * {@code ImportError} for {@code HalfCheetah-v3}, because the {@code -v2}
 * and {@code -v3} environments were moved into the
 * {@code gymnasium-robotics} project.</p>
 *
 * @see <a href="https://github.com/Farama-Foundation/Gymnasium-Robotics">Gymnasium-Robotics</a>
 */
public class HalfCheetahV3Env extends HalfCheetahEnv {

    /**
     * Create the environment with Python's default parameters.
     *
     * @param renderMode the render mode (may be null)
     * @param spec       the environment specification (may be null)
     */
    public HalfCheetahV3Env(String renderMode, EnvSpec<double[], double[]> spec) {
        // ★ Python parity ★ — the v3 defaults are exactly the v4 ones.
        super(renderMode, spec,
                1.0,   // forward reward weight
                0.1,   // control cost weight
                0.1,   // reset noise scale
                true,  // exclude the current positions
                // ★ The v3 generation uses the v4 info dictionary.
                false);
    }
}
