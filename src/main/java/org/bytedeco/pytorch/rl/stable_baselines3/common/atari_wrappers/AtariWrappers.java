/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.atari_wrappers;

import java.util.Random;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.RewardWrapper;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Wrapper;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Common Atari environment preprocessing wrappers.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py}。</b></p>
 *
 * <p>本文件保留原有的聚合入口（{@link ClipRewardEnv}、{@link FrameProcessor}、
 * {@link DefaultFrameProcessor}、{@link NoopResetEnv}、{@link #wrapAtari}），
 * 1:1 的独立类（{@link StickyActionEnv}、{@link NoopResetEnv}、
 * {@link FireResetEnv}、{@link EpisodicLifeEnv}、{@link MaxAndSkipEnv}、
 * {@link WarpFrame}、{@link AtariWrapper}）位于同包的独立文件中。</p>
 */
public final class AtariWrappers {

    private AtariWrappers() {
    }

    /**
     * Clip the reward to {+1, 0, -1} by its sign.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:201-220}
     * （{@code class ClipRewardEnv(gym.RewardWrapper)}）。</b></p>
     */
    public static class ClipRewardEnv<Obs, Act> extends RewardWrapper<Obs, Act> {

        public ClipRewardEnv(Env<Obs, Act> env) {
            super(env);
        }

        /**
         * Bin a reward to {@code {+1, 0, -1}} by its sign.
         *
         * <p><b>对应 Python：{@code ClipRewardEnv.reward}
         * （{@code common/atari_wrappers.py:212-219}）。</b></p>
         *
         * <pre>{@code
         * def reward(self, reward: SupportsFloat) -> float:
         *     return np.sign(float(reward))
         * }</pre>
         *
         * @param reward the raw reward
         * @return {@code +1}, {@code 0} or {@code -1}
         */
        @Override
        public double reward(double reward) {
            return Math.signum(reward);
        }
    }

    /**
     * Hook for users to plug in their preferred image-processing backend.
     */
    public interface FrameProcessor {
        /**
         * @param frame    the raw frame
         * @param width    the source width
         * @param height   the source height
         * @param channels the number of channels
         * @return the processed (grayscale, resized) frame
         */
        float[] process(float[] frame, int width, int height, int channels);
    }

    /**
     * Default processor: averages channels and downsamples to the target size
     * with nearest-neighbour sampling.
     */
    public static class DefaultFrameProcessor implements FrameProcessor {

        @Override
        public float[] process(float[] frame, int width, int height, int channels) {
            if (frame == null || width <= 0 || height <= 0) {
                return new float[0];
            }
            int target = Math.min(width, height);
            float[] out = new float[target * target];
            double xScale = (double) width / target;
            double yScale = (double) height / target;
            for (int y = 0; y < target; y++) {
                int srcY = Math.min(height - 1, (int) (y * yScale));
                for (int x = 0; x < target; x++) {
                    int srcX = Math.min(width - 1, (int) (x * xScale));
                    float sum = 0f;
                    for (int c = 0; c < channels; c++) {
                        int idx = (srcY * width + srcX) * channels + c;
                        if (idx >= 0 && idx < frame.length) {
                            sum += frame[idx];
                        }
                    }
                    out[y * target + x] = sum / Math.max(1, channels);
                }
            }
            return out;
        }
    }

    /**
     * Sample initial states by taking random number of no-ops on reset.
     *
     * <p><b>对应 Python：{@code stable_baselines3/common/atari_wrappers.py:41-70}
     * （{@code class NoopResetEnv(gym.Wrapper)}）。</b></p>
     *
     * <p>Python 语义：</p>
     * <pre>{@code
 * def reset(self, **kwargs):
 *     self.env.reset(**kwargs)
 *     if self.override_num_noops is not None:
 *         noops = self.override_num_noops
 *     else:
 *         noops = self.unwrapped.np_random.integers(1, self.noop_max + 1)
 *     assert noops > 0
 *     obs = np.zeros(0)
 *     info = {}
 *     for _ in range(noops):
 *         obs, _, terminated, truncated, info = self.env.step(self.noop_action)
 *         if terminated or truncated:
 *             obs, info = self.env.reset(**kwargs)
 *     return obs, info
 * }</pre>
     *
     * <p><b>1:1 约束</b>：no-op 次数是 <b>[1, noop_max]</b> 的<b>闭区间</b>
     * （Python 的 {@code integers(1, noop_max+1)} 是闭区间），
     * 且至少为 1。</p>
     */
    public static class NoopResetEnv<Obs, Act> extends Wrapper<Obs, Act> {

        private final int noopMax;
        private final int noopAction;
        private final Random random;

        /** 覆盖 no-op 次数（{@code null} 表示随机）。 */
        private Integer overrideNumNoops;

        public NoopResetEnv(Env<Obs, Act> env, int noopMax) {
            this(env, noopMax, 0, new Random());
        }

        /**
         * @param env        Environment to wrap
         * @param noopMax    Maximum value of no-ops to run
         * @param noopAction No-op is assumed to be action 0
         * @param random     the random source (for reproducibility)
         */
        public NoopResetEnv(Env<Obs, Act> env, int noopMax, int noopAction, Random random) {
            super(env);
            this.noopMax = noopMax;
            this.noopAction = noopAction;
            this.random = random == null ? new Random() : random;
            if (env instanceof AtariEnv) {
                String first = ((AtariEnv) env).getActionMeanings().get(0);
                if (!"NOOP".equals(first)) {
                    throw new IllegalArgumentException(
                            "Expected the first action meaning to be NOOP, got " + first);
                }
            }
        }

        /** @return the override for the number of no-ops */
        public Integer getOverrideNumNoops() {
            return overrideNumNoops;
        }

        /** @param overrideNumNoops the override for the number of no-ops */
        public void setOverrideNumNoops(Integer overrideNumNoops) {
            this.overrideNumNoops = overrideNumNoops;
        }

        @Override
        @SuppressWarnings("unchecked")
        public ObsResult<Obs> reset(int seed, Options options) {
            env.reset(seed, options);
            int noops;
            if (overrideNumNoops != null) {
                noops = overrideNumNoops;
            } else {
                // Python: np_random.integers(1, noop_max + 1) —— 闭区间
                noops = 1 + random.nextInt(Math.max(1, noopMax));
            }
            if (noops <= 0) {
                throw new IllegalStateException("noops must be > 0");
            }
            ObsResult<Obs> result = null;
            for (int i = 0; i < noops; i++) {
                StepResult<Obs> r = env.step((Act) Integer.valueOf(noopAction));
                result = new ObsResult<>(r.observation(), r.info());
                if (r.terminated() || r.truncated()) {
                    result = env.reset(seed, options);
                }
            }
            return result != null ? result : env.reset(seed, options);
        }

        @Override
        public StepResult<Obs> step(Act action) {
            return env.step(action);
        }
    }

    /**
     * Apply the standard sb3 Atari preprocessing pipeline.
     *
     * @param env the environment to wrap
     * @param <Obs> the observation type
     * @param <Act> the action type
     * @return the wrapped environment
     */
    public static <Obs, Act> Env<Obs, Act> wrapAtari(Env<Obs, Act> env) {
        Env<Obs, Act> clipped = new ClipRewardEnv<>(env);
        Env<Obs, Act> noop = new NoopResetEnv<>(clipped, 30);
        return noop;
    }
}
