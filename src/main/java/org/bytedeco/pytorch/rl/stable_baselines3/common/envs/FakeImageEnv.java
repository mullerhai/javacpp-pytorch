/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Fake image environment for testing purposes, it mimics Atari games.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/identity_env.py:114-159}
 * （{@code class FakeImageEnv(gym.Env)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * class FakeImageEnv(gym.Env):
 *     def __init__(self, action_dim=6, screen_height=84, screen_width=84,
 *                  n_channels=1, discrete=True, channel_first=False):
 *         self.observation_shape = (screen_height, screen_width, n_channels)
 *         if channel_first:
 *             self.observation_shape = (n_channels, screen_height, screen_width)
 *         self.observation_space = spaces.Box(low=0, high=255, shape=self.observation_shape, dtype=np.uint8)
 *         if discrete:
 *             self.action_space = spaces.Discrete(action_dim)
 *         else:
 *             self.action_space = spaces.Box(low=-1, high=1, shape=(5,), dtype=np.float32)
 *         self.ep_length = 10
 *         self.current_step = 0
 *
 *     def reset(self, *, seed=None, options=None):
 *         self.current_step = 0
 *         return self.observation_space.sample(), {}
 *
 *     def step(self, action):
 *         reward = 0.0
 *         self.current_step += 1
 *         terminated = False
 *         truncated = self.current_step >= self.ep_length
 *         return self.observation_space.sample(), reward, terminated, truncated, {}
 * }</pre>
 *
 * <p><b>1:1 约束</b>：观测是 {@code uint8} 区间的图像（0..255），
 * 非离散动作时 action space 是 <b>5 维</b> Box（不是 actionDim 维）。</p>
 */
public class FakeImageEnv implements Env<float[], Object> {

    /** the observation shape。 */
    public final long[] observationShape;

    /** the length of each episode in timesteps（固定 10）。 */
    public final int epLength = 10;

    /** the current step within the episode。 */
    protected int currentStep = 0;

    private final Box observationSpace;
    private final Space<?> actionSpace;

    public FakeImageEnv() {
        this(6, 84, 84, 1, true, false);
    }

    /**
     * @param actionDim    Number of discrete actions
     * @param screenHeight Height of the image
     * @param screenWidth  Width of the image
     * @param nChannels    Number of color channels
     * @param discrete     Create discrete action space instead of continuous
     * @param channelFirst Put channels on first axis instead of last
     */
    public FakeImageEnv(int actionDim, int screenHeight, int screenWidth,
                        int nChannels, boolean discrete, boolean channelFirst) {
        if (channelFirst) {
            this.observationShape = new long[]{nChannels, screenHeight, screenWidth};
        } else {
            this.observationShape = new long[]{screenHeight, screenWidth, nChannels};
        }
        this.observationSpace = new Box(0f, 255f, observationShape);
        if (discrete) {
            this.actionSpace = new Discrete(actionDim);
        } else {
            this.actionSpace = new Box(-1f, 1f, new long[]{5});
        }
        this.currentStep = 0;
    }

    @Override
    public Space<float[]> getObservationSpace() {
        return observationSpace;
    }

    @Override
    @SuppressWarnings("unchecked")
    public Space<Object> getActionSpace() {
        return (Space<Object>) actionSpace;
    }

    @Override
    public ObsResult<float[]> reset(int seed, Options options) {
        currentStep = 0;
        return new ObsResult<>(observationSpace.sample(), new HashMap<>());
    }

    @Override
    public StepResult<float[]> step(Object action) {
        float reward = 0.0f;
        currentStep += 1;
        boolean terminated = false;
        boolean truncated = currentStep >= epLength;
        return new StepResult<>(observationSpace.sample(), reward, terminated, truncated, new HashMap<>());
    }

    @Override
    public void close() {
    }

    /**
     * Render the environment.
     *
     * <p><b>对应 Python：{@code FakeImageEnv.render}
     * （{@code common/envs/identity_env.py:158-159}）。</b></p>
     *
     * <pre>{@code
     * def render(self, mode: str = "human") -> None:
     *     pass
     * }</pre>
     *
     * <p>Python 侧是空实现（测试用的哑环境不渲染）。</p>
     *
     * @param mode the render mode
     * @return always {@code null}
     */
    public Object render(String mode) {
        return null;
    }
}
