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

import java.util.List;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Composition-style wrapper around a {@link VecEnv}.
 *
 * <p>
 * Mirrors Python's {@code stable_baselines3.common.vec_env.VecEnvWrapper}. Use this when
 * you want to add cross-cutting behaviour (recording, normalisation, monitoring, ...) without
 * subclassing.
 * </p>
 *
 * <h2>Usage</h2>
 *
 * <pre>{@code
 * VecEnv base = new DummyVecEnv(envFactories);
 * VecEnv wrapper = new VecEnvWrapper(base) {
 *     @Override public StepResult<Tensor>[] step(Tensor[] actions) {
 *         StepResult<Tensor>[] r = super.step(actions);
 *         // ... modify ...
 *         return r;
 *     }
 * };
 * }</pre>
 */
public class VecEnvWrapper extends BaseVecEnv {

    /** The wrapped env. */
    protected VecEnv venv;

    public VecEnvWrapper(VecEnv venv) {
        super(
            venv == null ? 0 : venv.getNumEnvs(),
            venv == null ? null : venv.getObservationSpace(),
            venv == null ? null : venv.getActionSpace()
        );
        if (venv == null) {
            throw new IllegalArgumentException("VecEnvWrapper requires a non-null VecEnv");
        }
        this.venv = venv;
    }

    @Override
    public Tensor[] reset() {
        return venv.reset();
    }

    @Override
    @SuppressWarnings("unchecked")
    public StepResult<Tensor>[] step(Tensor[] actions) {
        return (StepResult<Tensor>[]) venv.step(actions);
    }

    @Override
    public Space<?> getObservationSpace() {
        return venv.getObservationSpace();
    }

    @Override
    public Space<?> getActionSpace() {
        return venv.getActionSpace();
    }

    @Override
    public int getNumEnvs() {
        return venv.getNumEnvs();
    }

    @Override
    public void close() {
        venv.close();
    }

    @Override
    public void seed(int seed) {
        venv.seed(seed);
    }

    @Override
    public Object getAttribute(String name) {
        return venv.getAttribute(name);
    }

    @Override
    public void setAttribute(String name, Object value) {
        venv.setAttribute(name, value);
    }

    @Override
    public Object unwrap() {
        Object inner = venv;
        int safety = 0;
        while (inner instanceof VecEnvWrapper && safety++ < 64) {
            inner = ((VecEnvWrapper) inner).venv;
        }
        return inner == null ? this : inner;
    }

    // ──────────────────────────────────────────────────────────
    // Python: VecEnvWrapper (base_vec_env.py:369-490)
    // ──────────────────────────────────────────────────────────

    /**
     * Submit the actions asynchronously.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:384-386}。</b></p>
     *
     * @param actions the actions
     */
    @Override
    public void stepAsync(Tensor[] actions) {
        venv.stepAsync(actions);
    }

    /**
     * Wait for the step.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:391-393}。</b></p>
     *
     * @return the per-env results
     */
    @Override
    public StepResult<Tensor>[] stepWait() {
        return venv.stepWait();
    }

    /**
     * Set the options of the wrapped env.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:398-399}。</b></p>
     *
     * @param options the options
     */
    @Override
    public void setOptions(Object options) {
        venv.setOptions(options);
    }

    /**
     * Get the rendered images of the wrapped env.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:407-408}。</b></p>
     *
     * @return one image per env
     */
    @Override
    public Object[] getImages() {
        return venv.getImages();
    }

    /**
     * Check whether the wrapped env has the given attribute.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:410-411}。</b></p>
     *
     * @param attrName the attribute name
     * @return {@code true} if the attribute exists
     */
    @Override
    public boolean hasAttr(String attrName) {
        return venv.hasAttr(attrName);
    }

    /**
     * Get the attribute from the wrapped env.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:413-414}。</b></p>
     *
     * @param attrName the attribute name
     * @return the attribute value
     */
    public Object getAttrValue(String attrName) {
        return venv.getAttribute(attrName);
    }

    /**
     * Set the attribute on the wrapped env.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:416-417}。</b></p>
     *
     * @param attrName the attribute name
     * @param value    the value
     */
    public void setAttrValue(String attrName, Object value) {
        venv.setAttribute(attrName, value);
    }

    /**
     * Invoke a method on the wrapped env.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:419-420}。</b></p>
     *
     * @param methodName the method name
     * @param args       the arguments
     * @param indices    the env indices
     * @return the per-env results
     */
    @Override
    public List<Object> envMethod(String methodName, Object[] args, int[] indices) {
        return venv.envMethod(methodName, args, indices);
    }

    /**
     * Check whether the wrapped envs are wrapped by the given wrapper class.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:422-423}。</b></p>
     *
     * @param wrapperClass the wrapper class
     * @param indices      the env indices
     * @return one boolean per selected env
     */
    @Override
    public boolean[] envIsWrapped(Class<?> wrapperClass, int[] indices) {
        return venv.envIsWrapped(wrapperClass, indices);
    }

    /**
     * Get all the attributes of the wrapped env (Python's {@code __getattr__}).
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:425-439}
     * （{@code __getattr__}）。</b></p>
     *
     * <p>Python 的语义：包装器上的未知属性会<b>递归</b>转发到被包装的 env。</p>
     *
     * @param name the attribute name
     * @return the resolved value, or {@code null}
     */
    public Object getAttrRecursive(String name) {
        Object inner = venv;
        int safety = 0;
        while (inner != null && safety++ < 64) {
            Object found = null;
            try {
                java.lang.reflect.Method m = inner.getClass().getMethod("getAttribute", String.class);
                found = m.invoke(inner, name);
            } catch (Throwable ignored) {
            }
            if (found != null) {
                return found;
            }
            if (inner instanceof VecEnvWrapper) {
                inner = ((VecEnvWrapper) inner).venv;
            } else {
                break;
            }
        }
        return null;
    }

    /**
     * Get all the attributes of the wrapped env.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:441-448}
     * （{@code _get_all_attributes}）。</b></p>
     *
     * @return all the attributes of the wrapped env
     */
    public java.util.Map<String, Object> getAllAttributes() {
        java.util.Map<String, Object> out = new java.util.LinkedHashMap<>();
        Object inner = venv;
        int safety = 0;
        while (inner != null && safety++ < 64) {
            try {
                java.lang.reflect.Method m = inner.getClass().getMethod("getAllAttributes");
                Object res = m.invoke(inner);
                if (res instanceof java.util.Map) {
                    @SuppressWarnings("unchecked")
                    java.util.Map<String, Object> m2 = (java.util.Map<String, Object>) res;
                    out.putAll(m2);
                }
            } catch (Throwable ignored) {
            }
            if (inner instanceof VecEnvWrapper) {
                inner = ((VecEnvWrapper) inner).venv;
            } else {
                break;
            }
        }
        return out;
    }

    /**
     * Depth check for attribute access.
     *
     * <p><b>对应 Python：{@code common/vec_env/base_vec_env.py:468-488}
     * （{@code getattr_depth_check}）。</b></p>
     *
     * @param name         the attribute name
     * @param alreadyFound whether the attribute was already found
     * @return an error message, or {@code null}
     */
    @Override
    public String getattrDepthCheck(String name, boolean alreadyFound) {
        return venv.getattrDepthCheck(name, alreadyFound);
    }
}