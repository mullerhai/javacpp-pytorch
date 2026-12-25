/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;

/**
 * Identity environment for testing purposes (MultiBinary space).
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/identity_env.py:100-112}
 * （{@code class IdentityEnvMultiBinary(IdentityEnv[np.ndarray])}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class IdentityEnvMultiBinary(IdentityEnv[np.ndarray]):
 *     def __init__(self, dim=1, ep_length=100):
 *         space = spaces.MultiBinary(dim)
 *         super().__init__(ep_length=ep_length, space=space)
 * }</pre>
 */
public class IdentityEnvMultiBinary extends IdentityEnv {

    public IdentityEnvMultiBinary() {
        this(1, 100);
    }

    /**
     * @param dim      the size of the dimensions you want to learn
     * @param epLength the length of each episode in timesteps
     */
    public IdentityEnvMultiBinary(int dim, int epLength) {
        super(null, new MultiBinary(dim), epLength);
    }
}
