/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;

/**
 * Identity environment for testing purposes (Box observation/action space).
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/identity_env.py:64-86}
 * （{@code class IdentityEnvBox(IdentityEnv[np.ndarray])}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class IdentityEnvBox(IdentityEnv[np.ndarray]):
 *     def __init__(self, low=-1.0, high=1.0, eps=0.05, ep_length=100):
 *         space = spaces.Box(low=low, high=high, shape=(1,), dtype=np.float32)
 *         super().__init__(ep_length=ep_length, space=space)
 *         self.eps = eps
 *
 *     def _get_reward(self, action):
 *         return 1.0 if (self.state - self.eps) <= action <= (self.state + self.eps) else 0.0
 * }</pre>
 *
 * <p><b>1:1 约束</b>：奖励判定是<b>区间</b>判定（{@code state ± eps}），
 * 而不是精确相等 —— 这与基类的 {@code np.all(state == action)} 不同。</p>
 */
public class IdentityEnvBox extends IdentityEnv {

    /** the epsilon bound for correct value。 */
    public final float eps;

    public IdentityEnvBox() {
        this(-1.0f, 1.0f, 0.05f, 100);
    }

    /**
     * @param low      the lower bound of the box dim
     * @param high     the upper bound of the box dim
     * @param eps      the epsilon bound for correct value
     * @param epLength the length of each episode in timesteps
     */
    public IdentityEnvBox(float low, float high, float eps, int epLength) {
        super(null, new Box(low, high, new long[]{1}), epLength);
        this.eps = eps;
    }

    @Override
    protected float getReward(Object action) {
        if (!(state instanceof float[]) || !(action instanceof float[])) {
            return 0.0f;
        }
        float s = ((float[]) state)[0];
        float a = ((float[]) action)[0];
        return ((s - eps) <= a && a <= (s + eps)) ? 1.0f : 0.0f;
    }
}
