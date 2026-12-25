/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiDiscrete;

/**
 * Identity environment for testing purposes (MultiDiscrete space).
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/identity_env.py:88-98}
 * （{@code class IdentityEnvMultiDiscrete(IdentityEnv[np.ndarray])}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class IdentityEnvMultiDiscrete(IdentityEnv[np.ndarray]):
 *     def __init__(self, dim=1, ep_length=100):
 *         space = spaces.MultiDiscrete([dim, dim])
 *         super().__init__(ep_length=ep_length, space=space)
 * }</pre>
 *
 * <p><b>1:1 约束</b>：空间固定为 <b>两个</b>分量 {@code [dim, dim]}，
 * 而不是 {@code dim} 个分量。</p>
 */
public class IdentityEnvMultiDiscrete extends IdentityEnv {

    public IdentityEnvMultiDiscrete() {
        this(1, 100);
    }

    /**
     * @param dim      the size of the dimensions you want to learn
     * @param epLength the length of each episode in timesteps
     */
    public IdentityEnvMultiDiscrete(int dim, int epLength) {
        super(null, new MultiDiscrete(new int[]{dim, dim}), epLength);
    }
}
