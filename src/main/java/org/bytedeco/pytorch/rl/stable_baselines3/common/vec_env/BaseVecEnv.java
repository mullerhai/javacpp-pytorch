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

import java.util.Arrays;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Abstract base class for {@link VecEnv} implementations.
 *
 * <p>
 * Mirrors Python's {@code stable_baselines3.common.vec_env.base_vec_env.VecEnvWrapper}
 * but using an abstract class so that subclasses can override only what they need. The
 * {@link VecEnvWrapper} below uses composition (has-a) instead of inheritance (is-a);
 * {@code BaseVecEnv} is the is-a foundation for raw implementations.
 * </p>
 *
 * <p>
 * Subclasses MUST provide at least:
 * </p>
 * <ul>
 *   <li>{@link #reset()}</li>
 *   <li>{@link #step(Tensor[])}</li>
 *   <li>{@link #getObservationSpace()}</li>
 *   <li>{@link #getActionSpace()}</li>
 *   <li>{@link #getNumEnvs()}</li>
 * </ul>
 *
 * <p>
 * The {@code envMethod}, {@code getAttr} and {@code unwrap} methods have sensible defaults
 * that work for most env wrappers via reflection.
 * </p>
 */
public abstract class BaseVecEnv implements VecEnv {

    /** Number of parallel environments. */
    protected final int numEnvs;

    /** Observation space (cached). */
    protected Space<?> observationSpace;

    /** Action space (cached). */
    protected Space<?> actionSpace;

    /**
     * @param numEnvs         number of parallel sub-environments.
     * @param observationSpace shared observation space.
     * @param actionSpace     shared action space.
     */
    protected BaseVecEnv(int numEnvs, Space<?> observationSpace, Space<?> actionSpace) {
        if (numEnvs <= 0) {
            throw new IllegalArgumentException("numEnvs must be > 0");
        }
        this.numEnvs = numEnvs;
        this.observationSpace = observationSpace;
        this.actionSpace = actionSpace;
    }

    @Override
    public abstract Tensor[] reset();

    @Override
    public abstract StepResult<Tensor>[] step(Tensor[] actions);

    @Override
    public Space<?> getObservationSpace() {
        return observationSpace;
    }

    @Override
    public Space<?> getActionSpace() {
        return actionSpace;
    }

    @Override
    public int getNumEnvs() {
        return numEnvs;
    }

    @Override
    public void seed(int seed) {
        // default: no-op; subclasses can override
    }

    @Override
    public Object getAttribute(String name) {
        try {
            return getClass().getField(name).get(this);
        } catch (Throwable t) {
            return null;
        }
    }

    @Override
    public void setAttribute(String name, Object value) {
        try {
            java.lang.reflect.Field f = getClass().getField(name);
            f.set(this, value);
        } catch (Throwable t) {
            // ignore
        }
    }

    @Override
    public void close() {
        // default: no-op
    }

    /**
     * Default {@code unwrap()} returns {@code this}; subclasses should override to unwrap any
     * underlying wrappers.
     */
    @Override
    public Object unwrap() {
        return this;
    }

    /**
     * Get an attribute on the i-th sub-env (when applicable). Default reflects on
     * {@code this}.
     */
    public Object getEnvAttribute(int envIdx, String name) {
        Object value = getAttribute(name);
        if (value != null) return value;
        try {
            return Arrays.asList(new Object[getNumEnvs()]).get(envIdx);
        } catch (Throwable t) {
            return null;
        }
    }

    /**
     * Set an attribute on the i-th sub-env. Default implementation no-ops.
     */
    public void setEnvAttribute(int envIdx, String name, Object value) {
        setAttribute(name, value);
    }

    /**
     * Call a method on every sub-env and return the per-env results. Default delegates to
     * {@link #envMethod(String, Object[], int[])} for env 0 only.
     */
    public java.util.List<Object> envMethods(String methodName, Object[] args) {
        return envMethod(methodName, args, new int[]{0});
    }

    /**
     * Get an attribute from every sub-env. Default returns a single-element list.
     */
    public java.util.List<Object> getAttrs(String name) {
        return java.util.Collections.singletonList(getAttribute(name));
    }
}