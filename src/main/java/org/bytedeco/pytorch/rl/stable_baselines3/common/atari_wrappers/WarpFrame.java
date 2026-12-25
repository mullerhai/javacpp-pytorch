/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;

/**
 * Convert to grayscale and warp frames to 84x84 (default)
 * as done in the Nature paper and later work.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:221-256}
 * （{@code class WarpFrame(gym.ObservationWrapper)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, env, width=84, height=84):
 *     super().__init__(env)
 *     self.width = width
 *     self.height = height
 *     assert isinstance(env.observation_space, spaces.Box)
 *     self.observation_space = spaces.Box(low=0, high=255, shape=(self.height, self.width, 1),
 *                                         dtype=env.observation_space.dtype)
 *
 * def observation(self, frame):
 *     frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
 *     frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
 *     return frame[:, :, None]
 * }</pre>
 *
 * <p><b>1:1 约束</b>：输出观测形状是 {@code (height, width, 1)}（channel last），
 * 值域 0..255（uint8 语义）。</p>
 *
 * <p><b>Java 侧实现说明</b>：Python 依赖 OpenCV 的
 * {@code cvtColor(RGB2GRAY)} + {@code resize(INTER_AREA)}。Java 侧默认使用
 * {@link AtariWrappers.DefaultFrameProcessor}（通道平均 + 最近邻降采样），
 * 用户可以通过 {@link #WarpFrame(Env, int, int, AtariWrappers.FrameProcessor)}
 * 注入基于 OpenCV（{@code org.bytedeco.opencv}）的真实实现。</p>
 */
public class WarpFrame<Obs, Act> extends org.bytedeco.pytorch.rl.gymnasium.core.ObservationWrapper<float[], Integer> {

    /** New frame width。 */
    protected final int width;

    /** New frame height。 */
    protected final int height;

    /** the image-processing backend。 */
    protected final AtariWrappers.FrameProcessor processor;

    /** 源观测的通道数。 */
    protected final int srcChannels;

    public WarpFrame(Env<Obs, Act> env, int width, int height) {
        this(env, width, height, new AtariWrappers.DefaultFrameProcessor());
    }

    /**
     * @param env       Environment to wrap
     * @param width     New frame width
     * @param height    New frame height
     * @param processor the image-processing backend
     */
    @SuppressWarnings("unchecked")
    public WarpFrame(Env<Obs, Act> env, int width, int height, AtariWrappers.FrameProcessor processor) {
        super((Env<float[], Integer>) (Env<?, ?>) env);
        this.width = width;
        this.height = height;
        this.processor = processor;
        long[] shape = env.getObservationSpace() == null ? null : env.getObservationSpace().getShape();
        int channels = 1;
        if (shape != null && shape.length >= 3) {
            channels = (int) shape[shape.length - 1];
        }
        this.srcChannels = channels;
        // Python: `self.observation_space = spaces.Box(low=0, high=255,
        //         shape=(self.height, self.width, 1), dtype=env.observation_space.dtype)`
        setObservationSpace(new Box(0f, 255f, new long[]{height, width, 1}));
    }

    /** @return the frame width */
    public int getWidth() {
        return width;
    }

    /** @return the frame height */
    public int getHeight() {
        return height;
    }

    /**
     * Returns the current observation from a frame.
     *
     * @param frame environment frame
     * @return the observation
     */
    @Override
    public float[] observation(float[] frame) {
        return processor.process(frame, srcWidth(), srcHeight(), srcChannels);
    }

    /**
     * Step the inner environment and warp the resulting frame.
     *
     * <p><b>对应 Python：{@code WarpFrame.observation}
     * （{@code stable_baselines3/common/atari_wrappers.py:245-255}）。</b></p>
     *
     * <p>Python 的 {@code ObservationWrapper} 在 {@code step}/{@code reset}
     * 之后调用 {@code observation(...)}。这里的观测类型是 {@code float[]}，
     * 而内层环境的观测类型未知，因此先转成 float 数组再交给
     * {@link #observation(float[])}。</p>
     */
    @Override
    @SuppressWarnings("unchecked")
    public StepResult<float[]> step(Integer action) {
        StepResult<Obs> r = ((Env<Obs, Act>) (Env<?, ?>) env).step((Act) action);
        float[] obs = observation(MaxAndSkipEnv.toFloatArray(r.observation()));
        return new StepResult<>(obs, r.reward(), r.terminated(), r.truncated(), r.info());
    }

    @Override
    @SuppressWarnings("unchecked")
    public ObsResult<float[]> reset(int seed, Options options) {
        ObsResult<Obs> r = ((Env<Obs, Act>) (Env<?, ?>) env).reset(seed, options);
        float[] obs = observation(MaxAndSkipEnv.toFloatArray(r.observation()));
        return new ObsResult<>(obs, r.info());
    }

    // ── helpers ──────────────────────────────────────────────

    private int srcWidth() {
        long[] shape = env.getObservationSpace() == null ? null : env.getObservationSpace().getShape();
        if (shape == null || shape.length < 2) {
            return width;
        }
        return (int) shape[1];
    }

    private int srcHeight() {
        long[] shape = env.getObservationSpace() == null ? null : env.getObservationSpace().getShape();
        if (shape == null || shape.length < 2) {
            return height;
        }
        return (int) shape[0];
    }
}
