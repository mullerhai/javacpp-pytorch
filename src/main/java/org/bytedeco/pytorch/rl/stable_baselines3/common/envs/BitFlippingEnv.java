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
package org.bytedeco.pytorch.rl.stable_baselines3.common.envs;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.MultiBinary;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;

/**
 * Simple bit flipping env, useful to test HER.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/envs/bit_flipping_env.py:1-186}
 * （{@code class BitFlippingEnv(Env)}）。</b></p>
 *
 * <p>The goal is to flip all the bits to get a vector of ones.
 * In the continuous variant, if the ith action component has a value > 0,
 * then the ith bit will be flipped. Uses a {@code MultiBinary} observation space
 * by default.</p>
 *
 * <p><b>Python 语义要点</b>：</p>
 * <ul>
 *   <li>观测是 Dict：{@code observation} / {@code achieved_goal} /
 *       {@code desired_goal}；</li>
 *   <li>{@code desired_goal} 恒为全 1；</li>
 *   <li>{@code max_steps} 默认等于 {@code n_bits}；</li>
 *   <li>奖励是<b>欺骗性</b>的：只有达成目标时才是 0，否则是 -1；</li>
 *   <li>{@code terminated = (reward == 0)}，{@code truncated = (current_step >= max_steps)}，
 *       {@code info["is_success"] = terminated}。</li>
 * </ul>
 */
public class BitFlippingEnv implements Env<Map<String, Object>, Object> {
    /** Number of bits to flip。 */
    private final int nBits;

    /** Whether to use the continuous actions version or not。 */
    private final boolean continuous;

    /** Max number of steps（默认等于 {@code nBits}）。 */
    private final int maxSteps;

    /** Whether to use the discrete observation version or not。 */
    private final boolean discreteObsSpace;

    /** Whether to use an image observation version or not。 */
    private final boolean imageObsSpace;

    /** Whether to use channel-first or last image。 */
    private final boolean channelFirst;

    /** The render mode。 */
    private final String renderMode;

    /** The shape of the observation when using image space。 */
    private final long[] imageShape;

    /** The current (binary) state。 */
    private int[] state;

    /** The desired goal（恒为全 1）。 */
    private final int[] desiredGoal;

    /** The current step counter。 */
    private int currentStep;

    private final Random rng = new Random();

    public BitFlippingEnv(int nBits) {
        this(nBits, false, nBits, false, false, true, "human");
    }

    public BitFlippingEnv(int nBits, int maxSteps) {
        this(nBits, false, maxSteps, false, false, true, "human");
    }

    /**
     * @param nBits            Number of bits to flip
     * @param continuous       Whether to use the continuous actions version or not
     * @param maxSteps         Max number of steps（{@code null} → {@code nBits}）
     * @param discreteObsSpace Whether to use the discrete observation version
     * @param imageObsSpace    Whether to use an image observation version
     * @param channelFirst     Whether to use channel-first or last image
     * @param renderMode       the render mode
     */
    public BitFlippingEnv(int nBits, boolean continuous, Integer maxSteps,
                          boolean discreteObsSpace, boolean imageObsSpace,
                          boolean channelFirst, String renderMode) {
        if (discreteObsSpace && imageObsSpace) {
            throw new IllegalArgumentException("Cannot use both discrete and image observation spaces");
        }
        this.nBits = nBits;
        this.continuous = continuous;
        this.maxSteps = (maxSteps == null) ? nBits : maxSteps;
        this.discreteObsSpace = discreteObsSpace;
        this.imageObsSpace = imageObsSpace;
        this.channelFirst = channelFirst;
        this.renderMode = (renderMode == null) ? "human" : renderMode;
        this.imageShape = channelFirst ? new long[]{1, 36, 36} : new long[]{36, 36, 1};
        this.state = new int[nBits];
        this.desiredGoal = new int[nBits];
        java.util.Arrays.fill(this.desiredGoal, 1);
    }

    @Override
    public Space<Map<String, Object>> getObservationSpace() {
        Map<String, Space<?>> subs = new LinkedHashMap<>();
        if (discreteObsSpace) {
            // In the discrete case, the agent acts on the binary
            // representation of the observation
            subs.put("observation", new Discrete(1 << nBits));
            subs.put("achieved_goal", new Discrete(1 << nBits));
            subs.put("desired_goal", new Discrete(1 << nBits));
        } else if (imageObsSpace) {
            // When using image as input, one image contains the bits
            // 0 -> 0, 1 -> 255 and the rest is filled with zeros
            float[] low = new float[(int) (imageShape[0] * imageShape[1] * imageShape[2])];
            float[] high = new float[low.length];
            java.util.Arrays.fill(high, 255f);
            subs.put("observation", new Box(low, high, imageShape.clone()));
            subs.put("achieved_goal", new Box(low, high, imageShape.clone()));
            subs.put("desired_goal", new Box(low, high, imageShape.clone()));
        } else {
            subs.put("observation", new MultiBinary(nBits));
            subs.put("achieved_goal", new MultiBinary(nBits));
            subs.put("desired_goal", new MultiBinary(nBits));
        }
        @SuppressWarnings({"unchecked", "rawtypes"})
        Space<Map<String, Object>> dict = (Space) new Dict(subs);
        return dict;
    }

    @Override
    @SuppressWarnings({"unchecked", "rawtypes"})
    public Space<Object> getActionSpace() {
        if (continuous) {
            float[] low = new float[nBits];
            float[] high = new float[nBits];
            java.util.Arrays.fill(low, -1f);
            java.util.Arrays.fill(high, 1f);
            return (Space) new Box(low, high, new long[]{nBits});
        }
        return (Space) new Discrete(nBits);
    }

    @Override
    public ObsResult<Map<String, Object>> reset(int seed, Options options) {
        if (seed >= 0) {
            rng.setSeed(seed);
        }
        currentStep = 0;
        state = new int[nBits];
        for (int i = 0; i < nBits; i++) {
            state[i] = rng.nextBoolean() ? 1 : 0;
        }
        return new ObsResult<>(getObs(), new LinkedHashMap<>());
    }

    @Override
    public StepResult<Map<String, Object>> step(Object action) {
        if (continuous) {
            float[] a = toFloatArray(action);
            for (int i = 0; i < nBits && i < a.length; i++) {
                if (a[i] > 0) {
                    state[i] = 1 - state[i];
                }
            }
        } else {
            int idx = toInt(action);
            if (idx >= 0 && idx < nBits) {
                state[idx] = 1 - state[idx];
            }
        }
        Map<String, Object> obs = getObs();
        float[] rewards = computeReward(obs.get("achieved_goal"), obs.get("desired_goal"), null);
        float reward = rewards.length > 0 ? rewards[0] : 0f;
        boolean terminated = (reward == 0f);
        currentStep += 1;
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("is_success", terminated);
        boolean truncated = currentStep >= maxSteps;
        return new StepResult<>(obs, reward, terminated, truncated, info);
    }

    // ──────────────────────────────────────────────────────────
    // Python: convert_if_needed (bit_flipping_env.py:76-96)
    // ──────────────────────────────────────────────────────────

    /**
     * Convert to discrete space if needed.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:76-96}
     * （{@code convert_if_needed}）。</b></p>
     *
     * <p>Python 语义：</p>
     * <ul>
     *   <li>离散观测 → 把状态编码成一个整数
     *       {@code sum(state[i] * 2**i)}；</li>
     *   <li>图像观测 → 把 0/1 放大成 0/255 的灰度图，其余补 0；</li>
     *   <li>其余 → 原样返回。</li>
     * </ul>
     *
     * @param state the binary state
     * @return the converted state
     */
    public Object convertIfNeeded(int[] state) {
        if (discreteObsSpace) {
            long acc = 0;
            for (int i = 0; i < state.length; i++) {
                acc += (long) state[i] * (1L << i);
            }
            return (int) acc;
        }
        if (imageObsSpace) {
            int size = (int) (imageShape[0] * imageShape[1] * imageShape[2]);
            float[] image = new float[size];
            for (int i = 0; i < state.length && i < size; i++) {
                image[i] = state[i] * 255f;
            }
            // Reshape to the image shape (channel-first or channel-last)
            if (channelFirst) {
                // (1, 36, 36)
                float[] out = new float[size];
                int h = (int) imageShape[1];
                int w = (int) imageShape[2];
                for (int i = 0; i < state.length && i < h * w; i++) {
                    out[i] = state[i] * 255f;
                }
                return out;
            }
            return image;
        }
        float[] out = new float[state.length];
        for (int i = 0; i < state.length; i++) {
            out[i] = state[i];
        }
        return out;
    }

    // ──────────────────────────────────────────────────────────
    // Python: convert_to_bit_vector (bit_flipping_env.py:98-117)
    // ──────────────────────────────────────────────────────────

    /**
     * Convert to bit vector if needed.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:98-117}
     * （{@code convert_to_bit_vector}）。</b></p>
     *
     * @param state     the state to be converted（an integer or an array）
     * @param batchSize the batch size
     * @return the state converted into a bit vector
     */
    public float[] convertToBitVector(Object state, int batchSize) {
        if (state instanceof Integer) {
            int v = (Integer) state;
            float[] bits = new float[nBits];
            for (int i = 0; i < nBits; i++) {
                bits[i] = ((v >> i) & 1) > 0 ? 1f : 0f;
            }
            return bits;
        }
        if (state instanceof float[]) {
            float[] arr = (float[]) state;
            if (imageObsSpace) {
                float[] bits = new float[nBits];
                for (int i = 0; i < nBits && i < arr.length; i++) {
                    bits[i] = arr[i] / 255f;
                }
                return bits;
            }
            float[] bits = new float[arr.length];
            for (int i = 0; i < arr.length; i++) {
                bits[i] = arr[i];
            }
            return bits;
        }
        if (state instanceof int[]) {
            int[] arr = (int[]) state;
            float[] bits = new float[arr.length];
            for (int i = 0; i < arr.length; i++) {
                bits[i] = arr[i];
            }
            return bits;
        }
        return new float[nBits];
    }

    // ──────────────────────────────────────────────────────────
    // Python: _make_observation_space (bit_flipping_env.py:119-168)
    // ──────────────────────────────────────────────────────────

    /**
     * Helper to create the observation space.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:119-168}
     * （{@code _make_observation_space}）。</b></p>
     *
     * @param discreteObsSpace whether to use the discrete observation version
     * @param imageObsSpace    whether to use the image observation version
     * @param nBits            the number of bits
     * @return the environment observation space
     */
    public Space<Map<String, Object>> makeObservationSpace(boolean discreteObsSpace, boolean imageObsSpace, int nBits) {
        Map<String, Space<?>> subs = new LinkedHashMap<>();
        if (discreteObsSpace && imageObsSpace) {
            throw new IllegalArgumentException("Cannot use both discrete and image observation spaces");
        }
        if (discreteObsSpace) {
            subs.put("observation", new Discrete(1 << nBits));
            subs.put("achieved_goal", new Discrete(1 << nBits));
            subs.put("desired_goal", new Discrete(1 << nBits));
        } else if (imageObsSpace) {
            float[] low = new float[(int) (imageShape[0] * imageShape[1] * imageShape[2])];
            float[] high = new float[low.length];
            java.util.Arrays.fill(high, 255f);
            subs.put("observation", new Box(low, high, imageShape.clone()));
            subs.put("achieved_goal", new Box(low, high, imageShape.clone()));
            subs.put("desired_goal", new Box(low, high, imageShape.clone()));
        } else {
            subs.put("observation", new MultiBinary(nBits));
            subs.put("achieved_goal", new MultiBinary(nBits));
            subs.put("desired_goal", new MultiBinary(nBits));
        }
        @SuppressWarnings({"unchecked", "rawtypes"})
        Space<Map<String, Object>> dict = (Space) new Dict(subs);
        return dict;
    }

    // ──────────────────────────────────────────────────────────
    // Python: _get_obs (bit_flipping_env.py:170-183)
    // ──────────────────────────────────────────────────────────

    /**
     * Helper to create the observation.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:170-183}
     * （{@code _get_obs}）。</b></p>
     *
     * @return the current observation
     */
    public Map<String, Object> getObs() {
        Map<String, Object> obs = new LinkedHashMap<>();
        obs.put("observation", convertIfNeeded(state.clone()));
        obs.put("achieved_goal", convertIfNeeded(state.clone()));
        obs.put("desired_goal", convertIfNeeded(desiredGoal.clone()));
        return obs;
    }

    // ──────────────────────────────────────────────────────────
    // Python: compute_reward (bit_flipping_env.py:209-227)
    // ──────────────────────────────────────────────────────────

    /**
     * The (deceptive) reward function.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:209-227}
     * （{@code compute_reward}）。</b></p>
     *
     * <p>Python 语义：距离非 0 时奖励为 -1，达到目标时为 0。</p>
     *
     * @param achievedGoal the achieved goal
     * @param desiredGoal  the desired goal
     * @param info         extra info（未使用）
     * @return the reward(s)
     */
    public float[] computeReward(Object achievedGoal, Object desiredGoal, Map<String, Object> info) {
        float[] achieved = convertToBitVector(achievedGoal, 1);
        float[] desired = convertToBitVector(desiredGoal, 1);
        float[] rewards = new float[1];
        double distance = 0.0;
        int n = Math.min(achieved.length, desired.length);
        for (int i = 0; i < n; i++) {
            double d = achieved[i] - desired[i];
            distance += d * d;
        }
        distance = Math.sqrt(distance);
        rewards[0] = (distance > 0) ? -1f : 0f;
        return rewards;
    }

    /**
     * Compatibility shim — the Python-style method name.
     *
     * @param achieved the achieved goal
     * @param desired  the desired goal
     * @param info     extra info
     * @return the reward(s)
     */
    public float[] compute_reward(Object achieved, Object desired, Map<String, Object> info) {
        return computeReward(achieved, desired, info);
    }

    /**
     * Vectorised reward computation that takes torch {@link Tensor}s. Used by HER.
     *
     * <p>Both {@code achieved} and {@code desired} are expected to be shape {@code [N, nBits]}.
     * Returns a tensor of shape {@code [N]}.</p>
     *
     * @param achieved the achieved goals
     * @param desired  the desired goals
     * @param infos    the per-sample infos
     * @return the rewards
     */
    public Tensor compute_reward(Tensor achieved, Tensor desired, java.util.List<?> infos) {
        long[] shape;
        try {
            shape = achieved.sizes().vec().get();
        } catch (Throwable t) {
            return torch.zeros(new long[]{1});
        }
        int n = (int) shape[0];
        float[] a = Utils.tensorToFloatArray(achieved.reshape(-1));
        float[] d = Utils.tensorToFloatArray(desired.reshape(-1));
        float[] out = new float[n];
        for (int b = 0; b < n; b++) {
            boolean match = true;
            for (int i = 0; i < nBits; i++) {
                int idx = b * nBits + i;
                if (idx >= a.length || idx >= d.length || a[idx] != d[idx]) {
                    match = false;
                    break;
                }
            }
            out[b] = match ? 0f : -1f;
        }
        return Utils.fromArray(out);
    }

    // ──────────────────────────────────────────────────────────
    // Python: render / close / seed
    // ──────────────────────────────────────────────────────────

    /**
     * Render the environment.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:229-236}
     * （{@code render}）。</b></p>
     *
     * @return the rendered state, or {@code null}
     */
    public Object render() {
        if ("rgb_array".equals(renderMode)) {
            float[] out = new float[state.length];
            for (int i = 0; i < state.length; i++) {
                out[i] = state[i];
            }
            return out;
        }
        System.out.println(java.util.Arrays.toString(state));
        return null;
    }

    @Override
    public void close() {
    }

    /**
     * Seed the internal observation space's RNG.
     *
     * <p><b>对应 Python：{@code common/envs/bit_flipping_env.py:74-75}
     * （{@code seed}）。</b></p>
     *
     * @param seed the seed
     */
    public void seed(int seed) {
        rng.setSeed(seed);
    }

    public int getNBits() { return nBits; }
    public int getMaxSteps() { return maxSteps; }
    public boolean isContinuous() { return continuous; }
    public boolean isDiscreteObsSpace() { return discreteObsSpace; }
    public boolean isImageObsSpace() { return imageObsSpace; }
    public boolean isChannelFirst() { return channelFirst; }
    public int getCurrentStep() { return currentStep; }
    public int[] getState() { return state.clone(); }
    public int[] getDesiredGoal() { return desiredGoal.clone(); }
    public long[] getImageShape() { return imageShape.clone(); }

    /**
     * Dict-compatibility shim: provides a tensor-format observation in the format used by
     * the {@code DictReplayBuffer}.
     *
     * @param obs the observation map
     * @return the tensor observation map
     */
    @SuppressWarnings("unchecked")
    public Map<String, Tensor> toTensorObs(Map<String, Object> obs) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : obs.entrySet()) {
            Object v = e.getValue();
            Tensor t;
            if (v instanceof float[]) {
                t = Utils.fromArray((float[]) v);
                try {
                    t = t.reshape(new long[]{1, ((float[]) v).length});
                } catch (Throwable ex) {
                }
            } else if (v instanceof int[]) {
                float[] f = new float[((int[]) v).length];
                for (int i = 0; i < f.length; i++) {
                    f[i] = ((int[]) v)[i];
                }
                t = Utils.fromArray(f);
                try {
                    t = t.reshape(new long[]{1, f.length});
                } catch (Throwable ex) {
                }
            } else if (v instanceof Integer) {
                t = Utils.fromArray(new float[]{(Integer) v});
            } else {
                t = torch.zeros(new long[]{1, 1});
            }
            out.put(e.getKey(), t);
        }
        return out;
    }

    private static float[] toFloatArray(Object action) {
        if (action instanceof float[]) {
            return (float[]) action;
        }
        if (action instanceof Tensor) {
            return Utils.tensorToFloatArray(((Tensor) action).reshape(-1));
        }
        return new float[0];
    }

    private static int toInt(Object action) {
        if (action instanceof Number) {
            return ((Number) action).intValue();
        }
        if (action instanceof float[]) {
            float[] a = (float[]) action;
            return a.length > 0 ? (int) a[0] : -1;
        }
        return -1;
    }
}
