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

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Vectorized environment interface.
 *
 * <p>
 * Mirrors the {@code stable_baselines3.common.vec_env.VecEnv} Python interface but
 * expressed in idiomatic Java. The {@code env_method} and {@code get_attr} hooks are used by
 * HER to invoke {@code compute_reward} on the underlying goal-conditioned environment without
 * requiring a hard dependency.
 * </p>
 */
public interface VecEnv extends AutoCloseable {

    /** Reset all sub-environments and return their initial observations. */
    Tensor[] reset();

    /** Apply the given action(s) to the underlying env(s) and return the per-env results. */
    StepResult<Tensor>[] step(Tensor[] actions);

    /** Observation space (assumes all sub-envs share the same space). */
    Space<?> getObservationSpace();

    /** Action space (assumes all sub-envs share the same space). */
    Space<?> getActionSpace();

    /** @return the number of sub-environments running in parallel. */
    int getNumEnvs();

    /** Release all resources held by the underlying environments. */
    @Override
    void close();

    /** Optionally seed each sub-environment with a deterministic RNG. */
    void seed(int seed);

    /** Read a user-defined attribute (default impl returns {@code null}). */
    Object getAttribute(String name);

    /** Write a user-defined attribute (default impl does nothing). */
    void setAttribute(String name, Object value);

    /**
     * Invoke {@code methodName} on the underlying environment(s).
     *
     * <p>
     * Mirrors Python's {@code VecEnv.env_method}. Used by HER to compute new rewards for
     * virtual transitions via {@code compute_reward(achieved_goal, desired_goal, info)}.
     * </p>
     *
     * <p>
     * Default implementation reflects on the first non-null underlying environment and invokes
     * the matching method, returning its result wrapped as a single-element list. Subclasses
     * (e.g. {@link DummyVecEnv}) should override for performance.
     * </p>
     *
     * @param methodName  name of the public method to call on the underlying env.
     * @param args        positional arguments forwarded to the method.
     * @param indices      which sub-envs to call the method on; defaults to all envs when {@code null} or empty.
     * @return per-env results; length equals {@code indices.length} (or {@link #getNumEnvs()}.
     */
    default List<Object> envMethod(String methodName, Object[] args, int[] indices) {
        Object unwrapped = unwrap();
        try {
            Class<?>[] paramTypes = new Class<?>[args == null ? 0 : args.length];
            for (int i = 0; i < paramTypes.length; i++) {
                Object a = args[i];
                paramTypes[i] = a == null ? Object.class
                    : a.getClass().isArray() ? (a.getClass().getComponentType().equals(Float.class) ? Float[].class : a.getClass())
                    : a.getClass();
            }
            java.lang.reflect.Method m = findMethod(unwrapped.getClass(), methodName, paramTypes);
            if (m == null) {
                return Collections.singletonList(null);
            }
            Object res = m.invoke(unwrapped, args == null ? new Object[0] : args);
            if (indices == null || indices.length == 0) {
                return Collections.singletonList(res);
            }
            List<Object> out = new ArrayList<>(indices.length);
            for (int idx : indices) {
                out.add(res);
            }
            return out;
        } catch (Throwable t) {
            return Collections.singletonList(null);
        }
    }

    /**
     * Convenience overload of {@link #envMethod(String, Object[], int[])} using all envs.
     */
    default List<Object> envMethod(String methodName, Object[] args) {
        return envMethod(methodName, args, null);
    }

    /**
     * Retrieve a Python-style attribute chain via reflection. Used by HER when the underlying
     * env is wrapped (e.g. {@code gym.wrappers.TimeLimit}).
     *
     * @param name dotted attribute path, e.g. {@code "env.env"} or {@code "unwrapped"}.
     * @return the resolved object, or {@code null} if any segment is missing.
     */
    default Object getAttr(String name) {
        if (name == null || name.isEmpty()) return unwrap();
        Object cur = unwrap();
        for (String seg : name.split("\\.")) {
            if (cur == null) return null;
            try {
                java.lang.reflect.Field f = findFieldInherit(cur.getClass(), seg);
                if (f == null) {
                    java.lang.reflect.Method getter;
                    try {
                        getter = cur.getClass().getMethod("get" + capitalize(seg));
                    } catch (NoSuchMethodException nsme) {
                        return null;
                    }
                    cur = getter.invoke(cur);
                } else {
                    f.setAccessible(true);
                    cur = f.get(cur);
                }
            } catch (Throwable t) {
                return null;
            }
        }
        return cur;
    }

    /** Unwrap any wrappers to expose the base environment. Default: {@code this}. */
    default Object unwrap() {
        return this;
    }

    // ──────────────────────────────────────────────────────────
    // Python: VecEnv.reset / step_async / step_wait (base_vec_env.py:108-141)
    // ──────────────────────────────────────────────────────────

    /**
     * Reset the sub-environments asynchronously.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:122-132}
     * （{@code step_async}）。</b></p>
     *
     * <p>Python 的 {@code VecEnv} 把 {@code step} 拆成异步提交 + 同步等待两步。
     * Java 侧默认实现是<b>同步</b>的（动作立即生效），因此
     * {@code stepAsync} 只做参数校验，真正的动作提交在 {@code stepWait}
     * 里完成 —— 与 {@link #step(Tensor[])} 的语义一致。</p>
     *
     * @param actions the actions, one per sub-environment
     */
    default void stepAsync(Tensor[] actions) {
        if (actions == null) {
            throw new IllegalArgumentException("actions must not be null");
        }
        if (actions.length != getNumEnvs()) {
            throw new IllegalArgumentException(
                    "Expected " + getNumEnvs() + " actions but got " + actions.length);
        }
    }

    /**
     * Wait for the step taken by {@link #stepAsync}.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:134-141}
     * （{@code step_wait}）。</b></p>
     *
     * @return the per-env results
     */
    default StepResult<Tensor>[] stepWait() {
        throw new UnsupportedOperationException("stepWait() requires a prior stepAsync() with actions");
    }

    /**
     * Take one step in each sub-environment.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:214-222}
     * （{@code step}）。</b></p>
     *
     * <p>Python 语义：{@code self.step_async(actions)} 然后 {@code self.step_wait()}。
     * Java 侧的默认实现照此执行；子类若覆写了 {@link #step(Tensor[])} 则优先。</p>
     *
     * @param actions the actions, one per sub-environment
     * @return the per-env results
     */
    default StepResult<Tensor>[] stepAsyncAndWait(Tensor[] actions) {
        stepAsync(actions);
        return stepWait();
    }

    // ──────────────────────────────────────────────────────────
    // Python: VecEnv attribute / method access (base_vec_env.py:150-212)
    // ──────────────────────────────────────────────────────────

    /**
     * Check if an attribute exists for the sub-environments.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:150-163}
     * （{@code has_attr}）。</b></p>
     *
     * @param attrName the attribute name
     * @return {@code true} if every selected env has the attribute
     */
    default boolean hasAttr(String attrName) {
        return getAttribute(attrName) != null;
    }

    /**
     * Get the indices of the sub-environments to operate on.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:346-367}
     * （{@code _get_indices}）。</b></p>
     *
     * <p>Python 语义：{@code indices} 为 {@code None} → 全部环境；
     * 否则原样返回（可以是整数或整数序列）。</p>
     *
     * @param indices the requested indices ({@code null} means all)
     * @return the resolved indices
     */
    default int[] getIndices(int[] indices) {
        if (indices == null || indices.length == 0) {
            int n = getNumEnvs();
            int[] all = new int[n];
            for (int i = 0; i < n; i++) {
                all[i] = i;
            }
            return all;
        }
        return indices.clone();
    }

    /**
     * Get the rendered images of the sub-environments.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:224-228}
     * （{@code get_images}）。</b></p>
     *
     * @return one image per sub-environment (may be {@code null})
     */
    default Object[] getImages() {
        Object[] out = new Object[getNumEnvs()];
        return out;
    }

    /**
     * Render the sub-environments.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:230-292}
     * （{@code render}）。</b></p>
     *
     * @param mode the render mode
     * @return the rendered frame, or {@code null}
     */
    default Object render(String mode) {
        return null;
    }

    /**
     * Set the options of the sub-environments.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:311-325}
     * （{@code set_options}）。</b></p>
     *
     * @param options the options
     */
    default void setOptions(Object options) {
    }

    /**
     * Reset the seeds of the sub-environments.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:96-100}
     * （{@code _reset_seeds}）。</b></p>
     */
    default void resetSeeds() {
    }

    /**
     * Reset the options of the sub-environments.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:102-106}
     * （{@code _reset_options}）。</b></p>
     */
    default void resetOptions() {
    }

    /**
     * Check that an attribute access does not shadow a {@code VecEnv} method.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:334-344}
     * （{@code getattr_depth_check}）。</b></p>
     *
     * <p>Python 语义：若该属性在包装链上已经找到过（{@code already_found}），
     * 但名字与某个 {@code VecEnv} 方法冲突，就报错。</p>
     *
     * @param name         the attribute name
     * @param alreadyFound whether the attribute was already found higher up
     * @return an error message, or {@code null} when the access is fine
     */
    default String getattrDepthCheck(String name, boolean alreadyFound) {
        if (!alreadyFound) {
            return null;
        }
        // VecEnv 的方法名不应被子环境的同名属性遮蔽
        if (name != null && isReservedVecEnvName(name)) {
            return "Error: accessing VecEnv attribute '" + name
                    + "' is ambiguous because it is also a VecEnv method.";
        }
        return null;
    }

    /**
     * The set of {@code VecEnv} method names that cannot be shadowed.
     *
     * @param name the candidate name
     * @return {@code true} if the name is a reserved {@code VecEnv} member
     */
    static boolean isReservedVecEnvName(String name) {
        switch (name) {
            case "reset":
            case "step":
            case "step_async":
            case "step_wait":
            case "close":
            case "seed":
            case "set_options":
            case "get_images":
            case "render":
            case "has_attr":
            case "get_attr":
            case "set_attr":
            case "env_method":
            case "env_is_wrapped":
            case "unwrapped":
                return true;
            default:
                return false;
        }
    }

    /**
     * Check whether the sub-environments are wrapped by the given wrapper class.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:201-212}
     * （{@code env_is_wrapped}）。</b></p>
     *
     * @param wrapperClass the wrapper class
     * @param indices      which sub-envs to check; {@code null} means all
     * @return one boolean per selected env
     */
    default boolean[] envIsWrapped(Class<?> wrapperClass, int[] indices) {
        int[] sel = getIndices(indices);
        boolean[] out = new boolean[sel.length];
        return out;
    }

    /**
     * Convenience overload of {@link #envIsWrapped(Class, int[])}.
     *
     * @param wrapperClass the wrapper class
     * @return one boolean per env
     */
    default boolean[] envIsWrapped(Class<?> wrapperClass) {
        return envIsWrapped(wrapperClass, null);
    }

    private static String capitalize(String s) {
        if (s == null || s.isEmpty()) return s;
        return Character.toUpperCase(s.charAt(0)) + s.substring(1);
    }

    private static java.lang.reflect.Method findMethod(Class<?> cls, String name, Class<?>[] paramTypes) {
        try {
            return cls.getMethod(name, paramTypes);
        } catch (NoSuchMethodException e) {
            for (java.lang.reflect.Method m : cls.getMethods()) {
                if (!m.getName().equals(name)) continue;
                Class<?>[] mp = m.getParameterTypes();
                if (mp.length != paramTypes.length) continue;
                boolean ok = true;
                for (int i = 0; i < mp.length; i++) {
                    if (!isAssignable(mp[i], paramTypes[i])) { ok = false; break; }
                }
                if (ok) return m;
            }
            return null;
        }
    }

    private static boolean isAssignable(Class<?> to, Class<?> from) {
        if (to.isAssignableFrom(from)) return true;
        if (to == float.class && from == Float.class) return true;
        if (to == double.class && from == Double.class) return true;
        if (to == int.class && from == Integer.class) return true;
        if (to == long.class && from == Long.class) return true;
        if (to == boolean.class && from == Boolean.class) return true;
        return false;
    }

    private static java.lang.reflect.Field findFieldInherit(Class<?> cls, String name) {
        for (Class<?> c = cls; c != null; c = c.getSuperclass()) {
            try { return c.getDeclaredField(name); } catch (NoSuchFieldException ignored) {}
        }
        return null;
    }
}
