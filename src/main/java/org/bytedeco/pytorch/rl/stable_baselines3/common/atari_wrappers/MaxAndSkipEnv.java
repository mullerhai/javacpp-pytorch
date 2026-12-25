/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;

/**
 * Return only every {@code skip}-th frame (frameskipping)
 * and return the max between the two last frames.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:153-199}
 * （{@code class MaxAndSkipEnv(gym.Wrapper)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, env, skip=4):
 *     super().__init__(env)
 *     self._obs_buffer = np.zeros((2, *env.observation_space.shape), dtype=env.observation_space.dtype)
 *     self._skip = skip
 *
 * def step(self, action):
 *     total_reward = 0.0
 *     terminated = truncated = False
 *     for i in range(self._skip):
 *         obs, reward, terminated, truncated, info = self.env.step(action)
 *         done = terminated or truncated
 *         if i == self._skip - 2:
 *             self._obs_buffer[0] = obs
 *         if i == self._skip - 1:
 *             self._obs_buffer[1] = obs
 *         total_reward += float(reward)
 *         if done:
 *             break
 *     max_frame = self._obs_buffer.max(axis=0)
 *     return max_frame, total_reward, terminated, truncated, info
 * }</pre>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>奖励是<b>累加</b>的（不是平均）；</li>
 *   <li>观测取<b>最后两帧的逐元素最大值</b>；</li>
 *   <li>done 时提前跳出循环。</li>
 * </ul>
 */
public class MaxAndSkipEnv<Obs, Act> extends Wrapper<Obs, Act> {

    /** Number of {@code skip}-th frame。 */
    protected final int skip;

    /** most recent raw observations (for max pooling across time steps)。 */
    protected float[] obsBuffer0;

    /** the second-most-recent raw observation。 */
    protected float[] obsBuffer1;

    public MaxAndSkipEnv(Env<Obs, Act> env) {
        this(env, 4);
    }

    /**
     * @param env  Environment to wrap
     * @param skip Number of {@code skip}-th frame
     */
    public MaxAndSkipEnv(Env<Obs, Act> env, int skip) {
        super(env);
        this.skip = skip;
        long[] shape = env.getObservationSpace() == null ? null : env.getObservationSpace().getShape();
        int size = 0;
        if (shape != null) {
            for (long s : shape) {
                size *= (int) s;
            }
        }
        this.obsBuffer0 = new float[size];
        this.obsBuffer1 = new float[size];
    }

    /** @return the frame skip factor */
    public int getSkip() {
        return skip;
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<Obs> step(Act action) {
        double totalReward = 0.0;
        boolean terminated = false;
        boolean truncated = false;
        StepResult<Obs> last = null;

        for (int i = 0; i < skip; i++) {
            StepResult<Obs> r = env.step(action);
            last = r;
            terminated = r.terminated();
            truncated = r.truncated();
            boolean done = terminated || truncated;

            float[] obs = toFloatArray(r.observation());
            if (i == skip - 2) {
                System.arraycopy(obs, 0, obsBuffer0, 0, Math.min(obs.length, obsBuffer0.length));
            }
            if (i == skip - 1) {
                System.arraycopy(obs, 0, obsBuffer1, 0, Math.min(obs.length, obsBuffer1.length));
            }
            totalReward += r.reward();
            if (done) {
                break;
            }
        }

        // Note that the observation on the done=True frame doesn't matter
        float[] maxFrame = maxFrame();

        @SuppressWarnings("unchecked")
        StepResult<Obs> out = new StepResult<>((Obs) maxFrame, totalReward, terminated, truncated,
                last == null ? new java.util.HashMap<>() : last.info());
        return out;
    }

    @Override
    public ObsResult<Obs> reset(int seed, Options options) {
        return env.reset(seed, options);
    }

    // ── helpers ──────────────────────────────────────────────

    /**
     * Compute the element-wise max of the two buffered observations.
     *
     * @return the max-pooled frame
     */
    protected float[] maxFrame() {
        int n = Math.min(obsBuffer0.length, obsBuffer1.length);
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] = Math.max(obsBuffer0[i], obsBuffer1[i]);
        }
        return out;
    }

    /**
     * Convert an observation to a float array.
     *
     * @param obs the observation
     * @return the float array
     */
    protected static float[] toFloatArray(Object obs) {
        if (obs instanceof float[]) {
            return (float[]) obs;
        }
        if (obs instanceof int[]) {
            int[] a = (int[]) obs;
            float[] f = new float[a.length];
            for (int i = 0; i < a.length; i++) {
                f[i] = a[i];
            }
            return f;
        }
        if (obs instanceof double[]) {
            double[] a = (double[]) obs;
            float[] f = new float[a.length];
            for (int i = 0; i < a.length; i++) {
                f[i] = (float) a[i];
            }
            return f;
        }
        if (obs instanceof org.bytedeco.pytorch.Tensor) {
            org.bytedeco.pytorch.Tensor t = (org.bytedeco.pytorch.Tensor) obs;
            int n = (int) t.numel();
            float[] arr = new float[n];
            for (int i = 0; i < n; i++) {
                try {
                    arr[i] = t.reshape(-1).select(0, (long) i).item_float();
                } catch (Throwable e) {
                    arr[i] = 0f;
                }
            }
            return arr;
        }
        return new float[0];
    }
}
