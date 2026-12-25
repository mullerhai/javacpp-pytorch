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
package org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.ScalarOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Dict;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;
import org.bytedeco.pytorch.global.torch;

/**
 * A moving-average normalizing wrapper for vectorized environments. Maintains running
 * statistics for observations and discounted returns, and supports either Box or Dict
 * observation spaces.
 *
 * <p>Mirrors Python's {@code stable_baselines3.common.vec_env.vec_normalize.VecNormalize}.</p>
 *
 * <h2>Defaults</h2>
 *
 * <ul>
 *   <li>{@code norm_obs=true}, {@code norm_reward=true}</li>
 *   <li>{@code clip_obs=10.0}, {@code clip_reward=10.0}</li>
 *   <li>{@code gamma=0.99}, {@code epsilon=1e-8}</li>
 * </ul>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv normalized = new VecNormalize(env);                   // default config
 * normalized.setTraining(false);                                // freeze stats at eval time
 * normalized.save("vec_normalize.stats");
 * VecEnv loaded = VecNormalize.load("vec_normalize.stats", env);
 * }</pre>
 */
public class VecNormalize extends VecEnvWrapper {

    /** Whether to update the running stats in {@link #step(Tensor[])}. */
    protected boolean training = true;

    /** Whether to apply observation normalization. */
    protected boolean normObs = true;

    /** Whether to apply reward normalization. */
    protected boolean normReward = true;

    /** Max abs value after observation normalization. */
    protected float clipObs = 10.0f;

    /** Max abs value after reward normalization. */
    protected float clipReward = 10.0f;

    /** Discount factor for the return tracker. */
    protected float gamma = 0.99f;

    /** Numerical-stability epsilon. */
    protected float epsilon = 1e-8f;

    /** Keys to normalize when the observation space is a Dict. */
    protected String[] normObsKeys;

    /** Per-key observation RMS (null when observation space is Box). */
    protected Map<String, RunningMeanStdTensor> obsRmsDict;

    /** Observation RMS (non-null when observation space is Box). */
    protected RunningMeanStdTensor obsRms;

    /** Reward RMS. */
    protected RunningMeanStdTensor retRms;

    /** Per-env discounted return tracker. */
    protected float[] returns;

    /** Cached last raw observation (for {@link #getOriginalObs()}). */
    protected Tensor[] oldObs;

    /** Cached last raw reward array (for {@link #getOriginalReward()}). */
    protected Tensor oldReward;

    public VecNormalize(VecEnv env) {
        this(env, true, true, true, 10.0f, 10.0f, 0.99f, 1e-8f, null);
    }

    public VecNormalize(VecEnv env, boolean training, boolean normObs, boolean normReward,
                         float clipObs, float clipReward, float gamma, float epsilon,
                         String[] normObsKeys) {
        super(env);
        this.training = training;
        this.normObs = normObs;
        this.normReward = normReward;
        this.clipObs = clipObs;
        this.clipReward = clipReward;
        this.gamma = gamma;
        this.epsilon = epsilon;

        this.returns = new float[env.getNumEnvs()];

        if (normObs) {
            sanityChecks(normObsKeys);
            Space<?> obsSpace = env.getObservationSpace();
            if (obsSpace instanceof Dict) {
                Dict dict = (Dict) obsSpace;
                Map<String, Space<?>> subs = dict.getSpaces();
                if (normObsKeys == null) {
                    this.normObsKeys = subs.keySet().toArray(new String[0]);
                } else {
                    this.normObsKeys = normObsKeys.clone();
                }
                this.obsRmsDict = new LinkedHashMap<>();
                for (String key : this.normObsKeys) {
                    Space<?> sub = subs.get(key);
                    if (!(sub instanceof Box)) {
                        throw new IllegalArgumentException(
                            "VecNormalize only supports Box observation spaces, got " + sub.getClass());
                    }
                    Box b = (Box) sub;
                    this.obsRmsDict.put(key, new RunningMeanStdTensor(b.getShape()));
                }
            } else if (obsSpace instanceof Box) {
                Box b = (Box) obsSpace;
                this.obsRms = new RunningMeanStdTensor(b.getShape());
            } else {
                throw new IllegalArgumentException(
                    "VecNormalize only supports Box and Dict observation spaces, got " + obsSpace.getClass());
            }
        }
        this.retRms = new RunningMeanStdTensor(new long[0]);
    }

    /**
     * @param normObsKeys keys to normalize when the obs space is Dict.
     * @throws IllegalArgumentException if the keys don't match Box subspaces.
     */
    private void sanityChecks(String[] normObsKeys) {
        Space<?> obsSpace = venv.getObservationSpace();
        if (obsSpace instanceof Dict) {
            Dict dict = (Dict) obsSpace;
            if (normObsKeys != null) {
                for (String key : normObsKeys) {
                    if (!dict.getSpaces().containsKey(key)) {
                        throw new IllegalArgumentException("norm_obs_keys contains unknown key " + key);
                    }
                    if (!(dict.getSpace(key) instanceof Box)) {
                        throw new IllegalArgumentException(
                            "VecNormalize only supports Box observation spaces; key " + key + " is not a Box");
                    }
                }
            }
        } else if (obsSpace instanceof Box) {
            if (normObsKeys != null) {
                throw new IllegalArgumentException("norm_obs_keys is only valid for Dict observation spaces");
            }
        } else {
            throw new IllegalArgumentException(
                "VecNormalize only supports Box and Dict observation spaces, got " + obsSpace.getClass());
        }
    }

    @Override
    public Tensor[] reset() {
        Tensor[] obs = venv.reset();
        this.oldObs = obs;
        java.util.Arrays.fill(returns, 0f);
        if (training && normObs) {
            updateStats(obs);
        }
        return normalizeObs(obs);
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] raw = (StepResult<Tensor>[]) venv.step(actions);

        float[] rewards = new float[raw.length];
        boolean[] dones = new boolean[raw.length];
        for (int i = 0; i < raw.length; i++) {
            rewards[i] = (float) raw[i].reward();
            dones[i] = raw[i].terminated() || raw[i].truncated();
        }
        this.oldObs = extractObs(raw);

        if (training && normObs) updateStats(oldObs);
        if (training) _updateReward(rewards);

        Tensor[] normalizedObs = normalizeObs(oldObs);
        float[] normalizedReward = normalizeRewardArray(rewards);

        // Normalize the terminal observations for any env where info carries them.
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] out = new StepResult[raw.length];
        for (int i = 0; i < raw.length; i++) {
            StepResult<Tensor> r = raw[i];
            java.util.Map<String, Object> info = r.info();
            if (info != null && info.containsKey("terminal_observation")) {
                Object term = info.get("terminal_observation");
                if (term instanceof Tensor) {
                    Tensor[] single = new Tensor[]{(Tensor) term};
                    Tensor normalized = normalizeObs(single)[0];
                    java.util.Map<String, Object> newInfo = new java.util.HashMap<>(info);
                    newInfo.put("terminal_observation", normalized);
                    out[i] = new StepResult<>(normalizedObs[i], normalizedReward[i],
                        r.terminated(), r.truncated(), newInfo);
                    continue;
                }
            }
            if (dones[i]) returns[i] = 0f;
            out[i] = new StepResult<>(normalizedObs[i],
                normalizedReward[i],
                r.terminated(), r.truncated(), info);
        }
        this.oldReward = torch.zeros(new long[]{rewards.length});
        for (int i = 0; i < rewards.length; i++) {
            this.oldReward.select(0, (long) i).fill_(new Scalar(rewards[i]));
        }
        return out;
    }

    private static Tensor[] extractObs(StepResult<Tensor>[] results) {
        Tensor[] arr = new Tensor[results.length];
        for (int i = 0; i < results.length; i++) arr[i] = results[i].observation();
        return arr;
    }

    /** Update the per-key observation RMS with a fresh batch of observations. */
    private void updateStats(Tensor[] obs) {
        if (obsRms != null) {
            obsRms.update(obs);
        } else if (obsRmsDict != null && obs != null) {
            for (int i = 0; i < obs.length; i++) {
                if (obs[i] == null) continue;
                java.util.Map<String, Tensor> dict = toDict(obs[i]);
                if (dict == null) continue;
                for (String key : obsRmsDict.keySet()) {
                    Tensor v = dict.get(key);
                    if (v != null) obsRmsDict.get(key).update(v);
                }
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static java.util.Map<String, Tensor> toDict(Tensor t) {
        try {
            java.lang.reflect.Method m = t.getClass().getMethod("asMap");
            Object o = m.invoke(t);
            if (o instanceof java.util.Map) return (java.util.Map<String, Tensor>) o;
        } catch (Throwable ignored) {}
        return null;
    }

    /** Apply observation normalization (no stat updates). */
    public Tensor[] normalizeObs(Tensor[] obs) {
        if (obs == null || !normObs) return obs;
        Tensor[] out = new Tensor[obs.length];
        for (int i = 0; i < obs.length; i++) {
            out[i] = _normalizeObs(obs[i]);
        }
        return out;
    }

    /**
     * Apply observation normalization to a single (batched) tensor.
     *
     * <p><b>对应 Python：{@code VecNormalize.normalize_obs} 对单个张量的用法
     * （{@code common/vec_env/vec_normalize.py}）。</b></p>
     *
     * @param obs the observations, shaped {@code [batch, ...]}
     * @return the normalized observations
     */
    public Tensor normalizeObsTensor(Tensor obs) {
        return _normalizeObs(obs);
    }

    /**
     * Apply reward normalization to a single reward.
     *
     * <p><b>对应 Python：{@code VecNormalize.normalize_reward} 对单个标量的用法。</b></p>
     *
     * @param reward the reward
     * @return the normalized reward
     */
    public float normalizeRewardScalar(float reward) {
        if (!normReward || retRms == null) {
            return reward;
        }
        float var = retRms.getVar().item_float();
        double scale = 1.0 / Math.sqrt(var + epsilon);
        return (float) Math.max(-clipReward, Math.min(clipReward, reward * scale));
    }

    private Tensor _normalizeObs(Tensor obs) {
        if (obs == null || !normObs) return obs;
        if (obsRms != null) {
            Tensor mean = obsRms.getMean();
            Tensor var = obsRms.getVar();
            Tensor std = sqrtWithEpsilon(var);
            Tensor normalized = obs.sub(mean).div(std);
            return clamp(normalized, -clipObs, clipObs);
        } else if (obsRmsDict != null) {
            java.util.Map<String, Tensor> in = toDict(obs);
            if (in == null) return obs;
            java.util.Map<String, Tensor> out = new java.util.LinkedHashMap<>();
            for (String key : obsRmsDict.keySet()) {
                Tensor v = in.get(key);
                if (v == null) continue;
                RunningMeanStdTensor rms = obsRmsDict.get(key);
                Tensor mean = rms.getMean();
                Tensor var = rms.getVar();
                Tensor std = sqrtWithEpsilon(var);
                out.put(key, clamp(v.sub(mean).div(std), -clipObs, clipObs));
            }
            return obs;
        }
        return obs;
    }

    /** Apply reward normalization (no stat updates). */
    public float[] normalizeRewardArray(float[] rewards) {
        if (!normReward) return rewards;
        float var = retRms.getVar().item_float();
        double scale = 1.0 / Math.sqrt(var + epsilon);
        float[] out = new float[rewards.length];
        for (int i = 0; i < rewards.length; i++) {
            out[i] = (float) Math.max(-clipReward, Math.min(clipReward, rewards[i] * scale));
        }
        return out;
    }

    /** Update the running return tracker and the reward RMS. */
    private void _updateReward(float[] rewards) {
        for (int i = 0; i < rewards.length; i++) {
            returns[i] = returns[i] * gamma + rewards[i];
        }
        retRms.update(floatArrayToTensor(returns));
    }

    /** Build a 1-D {@link Tensor} from a {@code float[]} for the reward RMS update. */
    private static Tensor floatArrayToTensor(float[] arr) {
        Tensor t = torch.zeros(new long[]{arr.length});
        for (int i = 0; i < arr.length; i++) {
            t.select(0, (long) i).fill_(new Scalar(arr[i]));
        }
        return t;
    }

    /** Inverse of {@link #normalizeObs(Tensor[])}; useful for logging / evaluation. */
    public Tensor[] unnormalizeObs(Tensor[] obs) {
        if (obs == null || !normObs) return obs;
        Tensor[] out = new Tensor[obs.length];
        for (int i = 0; i < obs.length; i++) {
            out[i] = _unnormalizeObs(obs[i]);
        }
        return out;
    }

    private Tensor _unnormalizeObs(Tensor obs) {
        if (obs == null || !normObs) return obs;
        if (obsRms != null) {
            Tensor mean = obsRms.getMean();
            Tensor var = obsRms.getVar();
            Tensor std = sqrtWithEpsilon(var);
            return obs.mul(std).add(mean);
        } else if (obsRmsDict != null) {
            java.util.Map<String, Tensor> in = toDict(obs);
            if (in == null) return obs;
            java.util.Map<String, Tensor> out = new java.util.LinkedHashMap<>();
            for (String key : obsRmsDict.keySet()) {
                Tensor v = in.get(key);
                if (v == null) continue;
                RunningMeanStdTensor rms = obsRmsDict.get(key);
                Tensor mean = rms.getMean();
                Tensor var = rms.getVar();
                Tensor std = sqrtWithEpsilon(var);
                out.put(key, v.mul(std).add(mean));
            }
            return obs;
        }
        return obs;
    }

    public float[] unnormalizeRewardArray(float[] rewards) {
        if (!normReward || rewards == null) return rewards;
        float var = retRms.getVar().item_float();
        double scale = Math.sqrt(var + epsilon);
        float[] out = new float[rewards.length];
        for (int i = 0; i < rewards.length; i++) out[i] = (float) (rewards[i] * scale);
        return out;
    }

    public Tensor[] getOriginalObs() {
        return oldObs == null ? null : oldObs.clone();
    }

    public Tensor getOriginalReward() {
        return oldReward;
    }

    /**
     * The wrapped (unnormalized) vectorized environment.
     *
     * <p><b>对应 Python：{@code VecNormalize.venv} 属性
     * （{@code common/vec_env/vec_normalize.py}）。</b></p>
     *
     * @return the inner {@link VecEnv}
     */
    public VecEnv getVenv() {
        return venv;
    }

    /**
     * The set of keys that are normalized.
     *
     * <p><b>对应 Python：{@code VecNormalize.norm_obs_keys} 属性。</b></p>
     *
     * @return the normalized observation keys ({@code null} means all)
     */
    public String[] getNormObsKeys() {
        return normObsKeys == null ? null : normObsKeys.clone();
    }

    /** @return whether observations are normalized */
    public boolean isNormObs() { return normObs; }

    /** @return whether rewards are normalized */
    public boolean isNormReward() { return normReward; }

    /** @return the observation clip range */
    public float getClipObs() { return clipObs; }

    /** @return the reward clip range */
    public float getClipReward() { return clipReward; }

    // ──────────────────────────────────────────────────────────
    // Python: VecNormalize.__getstate__ / __setstate__ / set_venv
    //         (vec_normalize.py:128-172)
    // ──────────────────────────────────────────────────────────

    /**
     * Get the picklable state of this wrapper.
     *
     * <p><b>对应 Python：{@code VecNormalize.__getstate__}
     * （{@code common/vec_env/vec_normalize.py:128-138}）。</b></p>
     *
     * <p>Python 语义：复制 {@code __dict__}，然后<b>删除</b>
     * {@code venv} / {@code class_attributes}（不可 pickle）以及
     * {@code returns}（依赖上面两者）。</p>
     *
     * @return a state map suitable for {@link #setState(Map)}
     */
    public Map<String, Object> getState() {
        Map<String, Object> state = new LinkedHashMap<>();
        state.put("training", training);
        state.put("norm_obs", normObs);
        state.put("norm_reward", normReward);
        state.put("clip_obs", clipObs);
        state.put("clip_reward", clipReward);
        state.put("gamma", gamma);
        state.put("epsilon", epsilon);
        state.put("norm_obs_keys", normObsKeys == null ? null : normObsKeys.clone());
        state.put("obs_rms", obsRms);
        state.put("obs_rms_dict", obsRmsDict);
        state.put("ret_rms", retRms);
        // Python 显式排除：venv / class_attributes / returns
        return state;
    }

    /**
     * Restore a previously-saved state.
     *
     * <p><b>对应 Python：{@code VecNormalize.__setstate__}
     * （{@code common/vec_env/vec_normalize.py:141-152}）。</b></p>
     *
     * <p>Python 语义：向后兼容 —— 若 state 里没有 {@code norm_obs_keys}
     * 而 observation space 是 Dict，则用 Dict 的全部 key 补上；
     * 然后更新 {@code __dict__}；最后把 {@code venv} 置为 {@code None}
     * —— <b>用户必须随后调用 {@link #setVenv(VecEnv)}</b>。</p>
     *
     * @param state the state produced by {@link #getState()}
     */
    @SuppressWarnings("unchecked")
    public void setState(Map<String, Object> state) {
        if (state == null) return;

        // 向后兼容：Python 用 state["observation_space"] 判断 Dict
        if (!state.containsKey("norm_obs_keys") || state.get("norm_obs_keys") == null) {
            Object obsSpace = state.get("observation_space");
            if (obsSpace instanceof Dict) {
                state.put("norm_obs_keys",
                        ((Dict) obsSpace).getSpaces().keySet().toArray(new String[0]));
            }
        }
        if (state.containsKey("training")) training = (Boolean) state.get("training");
        if (state.containsKey("norm_obs")) normObs = (Boolean) state.get("norm_obs");
        if (state.containsKey("norm_reward")) normReward = (Boolean) state.get("norm_reward");
        if (state.containsKey("clip_obs")) clipObs = ((Number) state.get("clip_obs")).floatValue();
        if (state.containsKey("clip_reward")) clipReward = ((Number) state.get("clip_reward")).floatValue();
        if (state.containsKey("gamma")) gamma = ((Number) state.get("gamma")).floatValue();
        if (state.containsKey("epsilon")) epsilon = ((Number) state.get("epsilon")).floatValue();
        if (state.containsKey("norm_obs_keys")) {
            Object k = state.get("norm_obs_keys");
            this.normObsKeys = k instanceof String[] ? ((String[]) k).clone() : null;
        }
        if (state.containsKey("obs_rms")) obsRms = (RunningMeanStdTensor) state.get("obs_rms");
        if (state.containsKey("obs_rms_dict")) {
            obsRmsDict = (Map<String, RunningMeanStdTensor>) state.get("obs_rms_dict");
        }
        if (state.containsKey("ret_rms")) retRms = (RunningMeanStdTensor) state.get("ret_rms");

        // Python: self.venv = None —— 必须先 set_venv 再使用
        this.returns = null;
    }

    /**
     * Attach the vectorized environment to wrap.
     *
     * <p><b>对应 Python：{@code VecNormalize.set_venv}
     * （{@code common/vec_env/vec_normalize.py:155-172}）。</b></p>
     *
     * <p>Python 语义：若已经绑定过 venv 就抛错；否则设置 venv / num_envs /
     * class_attributes / render_mode，检查 observation space 形状一致，
     * 并把 returns 初始化为全零。</p>
     *
     * @param venv the environment to wrap
     * @throws IllegalArgumentException if a venv is already attached
     */
    public void setVenv(VecEnv venv) {
        if (this.venv != null) {
            throw new IllegalArgumentException(
                    "Trying to set venv of already initialized VecNormalize wrapper.");
        }
        this.venv = venv;
        this.returns = new float[venv.getNumEnvs()];
    }

    /**
     * Normalize a reward array.
     *
     * <p><b>对应 Python：{@code VecNormalize.normalize_reward}
     * （{@code common/vec_env/vec_normalize.py:250-258}）。</b></p>
     *
     * <p>Python 语义：{@code clip(reward / sqrt(var + eps), -clip, clip)}，
     * 并且<b>不会</b>更新统计量。</p>
     *
     * @param reward the rewards
     * @return the normalized rewards
     */
    public float[] normalizeReward(float[] reward) {
        if (reward == null) return null;
        if (!normReward) return reward;
        float var = retRms.getVar().item_float();
        double scale = 1.0 / Math.sqrt(var + epsilon);
        float[] out = new float[reward.length];
        for (int i = 0; i < reward.length; i++) {
            out[i] = (float) Math.max(-clipReward, Math.min(clipReward, reward[i] * scale));
        }
        return out;
    }

    /**
     * Un-normalize a reward array.
     *
     * <p><b>对应 Python：{@code VecNormalize.unnormalize_reward}
     * （{@code common/vec_env/vec_normalize.py:274-277}）。</b></p>
     *
     * <p>Python 语义：{@code reward * sqrt(var + eps)}。</p>
     *
     * @param reward the normalized rewards
     * @return the original-scale rewards
     */
    public float[] unnormalizeReward(float[] reward) {
        if (reward == null || !normReward) return reward;
        float var = retRms.getVar().item_float();
        double scale = Math.sqrt(var + epsilon);
        float[] out = new float[reward.length];
        for (int i = 0; i < reward.length; i++) out[i] = (float) (reward[i] * scale);
        return out;
    }

    /** sqrt(var + eps), implemented without in-place ops that may alias. */
    private Tensor sqrtWithEpsilon(Tensor var) {
        if (var == null) return null;
        return var.add(new Scalar(epsilon)).sqrt();
    }

    /** Clamp helper matching Python's np.clip with float bounds. */
    private static Tensor clamp(Tensor t, float lo, float hi) {
        return t.clamp(new ScalarOptional(new Scalar(lo)), new ScalarOptional(new Scalar(hi)));
    }

    /**
     * Save the running statistics (mean/var/count) to {@code path} via Java serialization.
     * Replaces Python's pickle-based {@code VecNormalize.save}.
     */
    public void save(String path) {
        try {
            File f = new File(path);
            if (f.getParentFile() != null) f.getParentFile().mkdirs();
            try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(f))) {
                oos.writeBoolean(training);
                oos.writeBoolean(normObs);
                oos.writeBoolean(normReward);
                oos.writeFloat(clipObs);
                oos.writeFloat(clipReward);
                oos.writeFloat(gamma);
                oos.writeFloat(epsilon);
                oos.writeObject(returns);
                oos.writeObject(normObsKeys);
                oos.writeObject(obsRms);
                oos.writeObject(obsRmsDict);
                oos.writeObject(retRms);
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed to save VecNormalize to " + path, e);
        }
    }

    /**
     * Load previously-saved statistics and re-attach them to a new VecEnv instance.
     */
    @SuppressWarnings("unchecked")
    public static VecNormalize load(String path, VecEnv env) {
        VecNormalize vn = new VecNormalize(env, false, false, false, 10.0f, 10.0f, 0.99f, 1e-8f, null);
        try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(new File(path)))) {
            vn.training = ois.readBoolean();
            vn.normObs = ois.readBoolean();
            vn.normReward = ois.readBoolean();
            vn.clipObs = ois.readFloat();
            vn.clipReward = ois.readFloat();
            vn.gamma = ois.readFloat();
            vn.epsilon = ois.readFloat();
            vn.returns = (float[]) ois.readObject();
            vn.normObsKeys = (String[]) ois.readObject();
            vn.obsRms = (RunningMeanStdTensor) ois.readObject();
            vn.obsRmsDict = (Map<String, RunningMeanStdTensor>) ois.readObject();
            vn.retRms = (RunningMeanStdTensor) ois.readObject();
        } catch (IOException | ClassNotFoundException e) {
            throw new RuntimeException("Failed to load VecNormalize from " + path, e);
        }
        return vn;
    }

    public void setTraining(boolean training) { this.training = training; }
    public boolean isTraining() { return training; }

    public void setNormObs(boolean normObs) { this.normObs = normObs; }
    public void setNormReward(boolean normReward) { this.normReward = normReward; }
    public void setClipObs(float clipObs) { this.clipObs = clipObs; }
    public void setClipReward(float clipReward) { this.clipReward = clipReward; }
    public void setGamma(float gamma) { this.gamma = gamma; }
    public void setEpsilon(float epsilon) { this.epsilon = epsilon; }

    public RunningMeanStdTensor getObsRms() { return obsRms; }
    public RunningMeanStdTensor getRetRms() { return retRms; }
    public Map<String, RunningMeanStdTensor> getObsRmsDict() { return obsRmsDict; }
}