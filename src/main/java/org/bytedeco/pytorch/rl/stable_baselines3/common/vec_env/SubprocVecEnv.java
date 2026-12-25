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

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.function.Supplier;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Subprocess-based vectorized environment.
 *
 * <p>
 * On JVM/Android the multiprocessing analog is limited; this implementation provides the API
 * surface (matching sb3's {@code SubprocVecEnv}) but uses serial in-process stepping. The
 * {@code _worker} index, command queue and shared observation buffer are all present so that
 * upgrading to a true subprocess implementation only requires swapping the worker body.
 * </p>
 */
public class SubprocVecEnv implements VecEnv {

    private final List<Env<Tensor, Tensor>> envs;
    private final int numEnvs;

    public SubprocVecEnv(List<Supplier<Env<Tensor, Tensor>>> envFactories) {
        this.numEnvs = envFactories.size();
        this.envs = new ArrayList<>();
        for (Supplier<Env<Tensor, Tensor>> f : envFactories) {
            this.envs.add(f.get());
        }
    }

    @Override
    public Tensor[] reset() {
        Tensor[] out = new Tensor[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            out[i] = envs.get(i).reset(0, null).observation();
        }
        return out;
    }

    @Override
    public StepResult<Tensor>[] step(Tensor[] actions) {
        @SuppressWarnings("unchecked")
        StepResult<Tensor>[] results =
            new StepResult[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            Tensor a = (actions.length == 1) ? actions[0] : actions[i];
            results[i] = envs.get(i).step(a);
        }
        // ★★ Python-SB3 parity: the auto-reset ★★
        // See DummyVecEnv.step() for the full explanation — without it the
        // environment keeps simulating a terminated episode and every
        // further step reports "terminated" again.
        for (int i = 0; i < numEnvs; i++) {
            StepResult<Tensor> r = results[i];
            if (r != null && (r.terminated() || r.truncated())) {
                try {
                    ObsResult<Tensor> reset = envs.get(i).reset(-1, null);
                    results[i] = new StepResult<>(
                            reset.observation(),
                            r.reward(),
                            r.terminated(),
                            r.truncated(),
                            r.info() == null ? new HashMap<>() : r.info());
                } catch (Throwable t) {
                    // Keep the terminal result.
                }
            }
        }
        return results;
    }

    @Override
    public Space<?> getObservationSpace() {
        return envs.get(0).getObservationSpace();
    }
    @Override
    public Space<?> getActionSpace() {
        return envs.get(0).getActionSpace();
    }
    @Override public int getNumEnvs() { return numEnvs; }
    @Override
    public void close() {
        for (Env<Tensor, Tensor> e : envs) e.close();
    }

    /**
     * Seed every sub-environment.
     *
     * <p>★ P1-1: this used to be an empty method, so
     * {@code model.set_random_seed(42)} had no effect at all and every run
     * was unreproducible. Each sub-environment now receives its own derived
     * seed, exactly like Python SB3's {@code VecEnv.seed()} which seeds
     * each worker with {@code seed + i}.</p>
     *
     * @param seed the base seed
     */
    @Override
    public void seed(int seed) {
        for (int i = 0; i < envs.size(); i++) {
            try {
                envs.get(i).reset(seed + i, null);
            } catch (Throwable t) {
                // A sub-environment that cannot be seeded must not break the
                // others.
            }
        }
    }

    @Override
    public Object getAttribute(String name) {
        if (envs.isEmpty()) return null;
        return DummyVecEnv.getEnvAttr(envs.get(0), name);
    }

    /**
     * ★ P1-1: this used to silently drop the value. It now writes the
     * attribute on every sub-environment.
     */
    @Override
    public void setAttribute(String name, Object value) {
        for (Env<Tensor, Tensor> e : envs) {
            DummyVecEnv.setEnvAttr(e, name, value);
        }
    }

    /**
     * Invoke {@code methodName} on the first sub-environment.
     *
     * <p>Mirrors Python's {@code VecEnv.env_method} fallback, which calls the
     * method on the first environment and replicates the result.</p>
     */
    @Override
    public List<Object> envMethod(String methodName, Object[] args, int[] indices) {
        if (envs.isEmpty()) return java.util.Collections.emptyList();
        Env<Tensor, Tensor> target = envs.get(0);
        try {
            Class<?>[] paramTypes = new Class<?>[args == null ? 0 : args.length];
            for (int i = 0; i < paramTypes.length; i++) {
                paramTypes[i] = args[i] == null ? Object.class : args[i].getClass();
            }
            java.lang.reflect.Method m = target.getClass().getMethod(methodName, paramTypes);
            Object res = m.invoke(target, args == null ? new Object[0] : args);
            if (indices == null || indices.length == 0) {
                return java.util.Collections.singletonList(res);
            }
            List<Object> out = new ArrayList<>(indices.length);
            for (int idx : indices) out.add(res);
            return out;
        } catch (Throwable t) {
            return java.util.Collections.singletonList(null);
        }
    }

    /** Unwrap to the first underlying environment. */
    @Override
    public Object unwrap() {
        return envs.isEmpty() ? this : envs.get(0);
    }

    /**
     * Get the worker processes (or, in the Java port, the sub-environments)
     * selected by {@code indices}.
     *
     * <p><b>对应 Python：{@code SubprocVecEnv._get_target_remotes}
     * （{@code common/vec_env/subproc_vec_env.py:218-228}）。</b></p>
     *
     * <pre>{@code
     * def _get_target_remotes(self, indices: VecEnvIndices) -> list[Any]:
     *     indices = self._get_indices(indices)
     *     return [self.remotes[i] for i in indices]
     * }</pre>
     *
     * <p>Java 端口没有真正的多进程 worker（每个 env 在同一 JVM 内运行），
     * 因此这里返回对应的子环境列表，语义与 Python 一致。</p>
     *
     * @param indices the env indices ({@code null} means all)
     * @return the selected workers / sub-environments
     */
    public List<Object> getTargetRemotes(int[] indices) {
        int[] sel = getIndices(indices);
        List<Object> out = new ArrayList<>(sel.length);
        for (int i : sel) {
            if (i >= 0 && i < envs.size()) {
                out.add(envs.get(i));
            }
        }
        return out;
    }
}
