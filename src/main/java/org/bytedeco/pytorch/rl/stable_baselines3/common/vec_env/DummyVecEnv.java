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

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Random;
import java.util.function.Supplier;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Dummy vectorized environment.
 *
 * <p>
 * Runs each sub-env sequentially in the current process. This is the easiest and slowest
 * choice — use {@link SubprocVecEnv} when you want true parallelism.
 * </p>
 *
 * <p>
 * The class extends {@link BaseVecEnv} which provides default {@code envMethod},
 * {@code getAttr}, and {@code unwrap} implementations via reflection.
 * </p>
 */
public class DummyVecEnv extends BaseVecEnv {

    private final Env<Tensor, Tensor>[] envs;

    /**
     * The seeds that will be handed to the environments at the next reset.
     *
     * <p>Python: {@code VecEnv.seed(seed)} stores
     * {@code self._seeds = [seed + idx]} and {@code DummyVecEnv.reset()}
     * passes them to {@code env.reset(seed=...)} before clearing them
     * ({@code _reset_seeds()}).</p>
     */
    private int[] nextSeeds;

    @SuppressWarnings("unchecked")
    public DummyVecEnv(Supplier<Env<Tensor, Tensor>>[] envFactories) {
        super(
            envFactories.length,
            envFactories.length > 0 ? envFactories[0].get().getObservationSpace() : null,
            envFactories.length > 0 ? envFactories[0].get().getActionSpace() : null
        );
        this.envs = new Env[numEnvs];
        this.obsBuffer = new Tensor[numEnvs];

        for (int i = 0; i < numEnvs; i++) {
            this.envs[i] = envFactories[i].get();
        }

        // Keep the (possibly more specific) sub-env space if BaseVecEnv's cached one differs.
        if (numEnvs > 0) {
            this.observationSpace = envs[0].getObservationSpace();
            this.actionSpace = envs[0].getActionSpace();
        }
    }

    /**
     * Unwrap to expose the first underlying env. Used by HER's envMethod fallback path.
     */
    @Override
    public Object unwrap() {
        return envs.length > 0 ? envs[0] : this;
    }

    /**
     * Invoke {@code methodName} on the first sub-env and return its result.
     *
     * <p>Overrides the default reflective implementation for efficiency.</p>
     */
    @Override
    public List<Object> envMethod(String methodName, Object[] args, int[] indices) {
        if (envs == null || envs.length == 0) {
            return Collections.emptyList();
        }
        Env<Tensor, Tensor> target = envs[0];
        try {
            Class<?>[] paramTypes = new Class<?>[args == null ? 0 : args.length];
            for (int i = 0; i < paramTypes.length; i++) {
                paramTypes[i] = args[i] == null ? Object.class : args[i].getClass();
            }
            Method m;
            try {
                m = target.getClass().getMethod(methodName, paramTypes);
            } catch (NoSuchMethodException nsme) {
                m = findCompatibleMethod(target.getClass(), methodName, paramTypes);
            }
            if (m == null) return Collections.singletonList(null);
            Object res = m.invoke(target, args == null ? new Object[0] : args);
            if (indices == null || indices.length == 0) {
                return Collections.singletonList(res);
            }
            List<Object> out = new ArrayList<>(indices.length);
            for (int idx : indices) out.add(res);
            return out;
        } catch (Throwable t) {
            return Collections.singletonList(null);
        }
    }

    private static Method findCompatibleMethod(Class<?> cls, String name, Class<?>[] paramTypes) {
        for (Method m : cls.getMethods()) {
            if (!m.getName().equals(name) || m.getParameterTypes().length != paramTypes.length) continue;
            Class<?>[] mp = m.getParameterTypes();
            boolean ok = true;
            for (int i = 0; i < mp.length; i++) {
                if (!mp[i].isAssignableFrom(paramTypes[i])) { ok = false; break; }
            }
            if (ok) return m;
        }
        return null;
    }

    @Override
    public List<Object> getAttrs(String name) {
        List<Object> out = new ArrayList<>(envs.length);
        for (Env<Tensor, Tensor> env : envs) {
            out.add(getEnvAttr(env, name));
        }
        return out;
    }

    /** Read a single attribute by reflection. */
    public static Object getEnvAttr(Object env, String name) {
        if (env == null) return null;
        try {
            Field f = findFieldInherit(env.getClass(), name);
            if (f != null) {
                f.setAccessible(true);
                return f.get(env);
            }
            Method getter = env.getClass().getMethod(
                "get" + Character.toUpperCase(name.charAt(0)) + name.substring(1));
            return getter.invoke(env);
        } catch (Throwable t) {
            return null;
        }
    }

    /** Set a single attribute by reflection. */
    public static void setEnvAttr(Object env, String name, Object value) {
        if (env == null) return;
        try {
            Field f = findFieldInherit(env.getClass(), name);
            if (f != null) {
                f.setAccessible(true);
                f.set(env, value);
                return;
            }
            Method setter = env.getClass().getMethod(
                "set" + Character.toUpperCase(name.charAt(0)) + name.substring(1),
                value == null ? Object.class : value.getClass());
            setter.invoke(env, value);
        } catch (Throwable ignored) {}
    }

    private static Field findFieldInherit(Class<?> cls, String name) {
        for (Class<?> c = cls; c != null; c = c.getSuperclass()) {
            try { return c.getDeclaredField(name); } catch (NoSuchFieldException ignored) {}
        }
        return null;
    }

    @Override
    public Tensor[] reset() {
        Tensor[] observations = new Tensor[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            try {
                // ★ Python parity ★ — Python passes `seed=self._seeds[env_idx]`
                // to `env.reset(seed=...)`; the seed is consumed once and
                // then cleared (`_reset_seeds()`).  The Java port passed a
                // hard-coded `0`, so **every** environment reset used seed 0
                // instead of the seeded value — the initial state was
                // different from Python's, and the whole rollout diverged.
                int s = (nextSeeds != null && i < nextSeeds.length) ? nextSeeds[i] : 0;
                ObsResult<Tensor> result = envs[i].reset(s, null);
                observations[i] = result.observation();
            } catch (Throwable t) {
                observations[i] = org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
            }
            // Python: DummyVecEnv.reset() → self._save_obs(env_idx, obs)
            saveObs(i, observations[i]);
        }
        // Python: `self._reset_seeds()` — the seeds are used only once.
        this.nextSeeds = null;
        return observations;
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] results = new StepResult[numEnvs];

        if (actions.length == 1) {
            for (int i = 0; i < numEnvs; i++) {
                results[i] = envs[i].step(actions[0]);
            }
        } else if (actions.length == numEnvs) {
            for (int i = 0; i < numEnvs; i++) {
                results[i] = envs[i].step(actions[i]);
            }
        } else {
            throw new IllegalArgumentException("Invalid number of actions: " + actions.length);
        }

        // ★★ Python-SB3 parity: the auto-reset ★★
        //
        // Python's `DummyVecEnv.step_wait()` ends with
        //
        //     for i, done in enumerate(dones):
        //         if done:
        //             obs, self.reset_infos[i] = self.envs[i].reset()
        //         else:
        //             obs, self.reset_infos[i] = self.envs[i].step(action), {}
        //
        // i.e. **the environment is reset immediately when the episode
        // terminates**, and the *reset* observation is what the algorithm
        // sees — not the terminal observation of the dead episode.
        //
        // Without this the environment would keep simulating the fallen
        // robot forever: every subsequent step would immediately report
        // "terminated" again (the robot is already on the floor), so the
        // episode length would collapse to 1 and the policy could never
        // learn anything.
        //
        // This is exactly what broke the Unitree Go2 / G1 training runs.
        for (int i = 0; i < numEnvs; i++) {
            StepResult<Tensor> r = results[i];
            if (r != null && (r.terminated() || r.truncated())) {
                try {
                    ObsResult<Tensor> reset = envs[i].reset(-1, null);
                    // The reset observation replaces the terminal one.
                    results[i] = new StepResult<>(
                            reset.observation(),
                            r.reward(),
                            r.terminated(),
                            r.truncated(),
                            r.info() == null ? new HashMap<>() : r.info());
                } catch (Throwable t) {
                    // Keep the terminal result — the algorithm can handle it.
                }
            }
        }

        return results;
    }

    @Override
    public void close() {
        for (Env<Tensor, Tensor> env : envs) {
            env.close();
        }
    }

    @Override
    public void seed(int seed) {
        // ★ Python parity ★ — `VecEnv.seed(seed)` is:
        //
        //     self._seeds = [seed + idx for idx in range(self.num_envs)]
        //
        // The seeds are *stored* and only handed to the environments at the
        // **next reset** (Gymnasium 0.26+ semantics).  The Java port instead
        // drew pseudo-random seeds from a `java.util.Random` and reset the
        // environments immediately, so the environments ran with completely
        // different initial states than Python's and every downstream
        // rollout diverged.
        this.nextSeeds = new int[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            this.nextSeeds[i] = seed + i;
        }
    }

    // ──────────────────────────────────────────────────────────
    // Python: DummyVecEnv._get_target_envs / _save_obs / _obs_from_buf
    //         (dummy_vec_env.py:106-113, 140-142)
    // ──────────────────────────────────────────────────────────

    /**
     * Get the sub-environments selected by {@code indices}.
     *
     * <p><b>对应 Python：{@code DummyVecEnv._get_target_envs}
     * （{@code common/vec_env/dummy_vec_env.py:140-142}）。</b></p>
     *
     * <pre>{@code
     * def _get_target_envs(self, indices: VecEnvIndices) -> list[gym.Env]:
     *     indices = self._get_indices(indices)
     *     return [self.envs[i] for i in indices]
     * }</pre>
     *
     * @param indices the env indices ({@code null} means all)
     * @return the selected sub-environments
     */
    public List<Env<Tensor, Tensor>> getTargetEnvs(int[] indices) {
        int[] sel = getIndices(indices);
        List<Env<Tensor, Tensor>> out = new ArrayList<>(sel.length);
        for (int i : sel) {
            if (i >= 0 && i < envs.length) {
                out.add(envs[i]);
            }
        }
        return out;
    }

    /**
     * Save one sub-env's observation into the observation buffer.
     *
     * <p><b>对应 Python：{@code DummyVecEnv._save_obs}
     * （{@code common/vec_env/dummy_vec_env.py:106-111}）。</b></p>
     *
     * <p>Python 语义：对 Dict 空间，把每个 key 的子观测写入
     * {@code buf_obs[key][env_idx]}；对非 Dict 空间，整个 obs 写入
     * {@code buf_obs[None][env_idx]}。</p>
     *
     * @param envIdx the index of the sub-env
     * @param obs   the observation to save
     */
    public void saveObs(int envIdx, Tensor obs) {
        if (obsBuffer == null || envIdx < 0 || envIdx >= obsBuffer.length) return;
        obsBuffer[envIdx] = obs;
    }

    /**
     * Build the observation from the buffer.
     *
     * <p><b>对应 Python：{@code DummyVecEnv._obs_from_buf}
     * （{@code common/vec_env/dummy_vec_env.py:113-114}）。</b></p>
     *
     * <pre>{@code
     * def _obs_from_buf(self) -> VecEnvObs:
     *     return dict_to_obs(self.observation_space, deepcopy(self.buf_obs))
     * }</pre>
     *
     * @return the stacked observation
     */
    public Tensor obsFromBuf() {
        if (obsBuffer == null || obsBuffer.length == 0) return null;
        try {
            return VecEnvUtil.stackObs(java.util.Arrays.asList(obsBuffer));
        } catch (Throwable t) {
            return obsBuffer[0];
        }
    }

    /** The per-env observation buffer used by {@link #saveObs} / {@link #obsFromBuf}. */
    protected Tensor[] obsBuffer;
}
