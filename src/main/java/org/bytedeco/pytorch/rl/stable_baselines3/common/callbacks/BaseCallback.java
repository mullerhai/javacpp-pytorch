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
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.util.LinkedHashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.Logger;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Base class for callback.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:32-146}
 * （{@code class BaseCallback(ABC)}）。</b></p>
 *
 * <p>Python 的结构是 <b>模板方法</b>：公开方法 {@code on_xxx} 负责维护状态，
 * 然后调用下划线开头的钩子 {@code _on_xxx} 供子类重写。</p>
 *
 * <pre>{@code
 * def on_step(self) -> bool:
 *     self.n_calls += 1
 *     self.num_timesteps = self.model.num_timesteps
 *     return self._on_step()
 * }</pre>
 *
 * <p><b>1:1 约束</b>：</p>
 * <ul>
 *   <li>{@code nCalls} 每调用一次 {@code onStep} 加一；</li>
 *   <li>{@code numTimesteps} 在 {@code onTrainingStart} / {@code onStep} 时
 *       从 {@code model.getNumTimesteps()} 同步；</li>
 *   <li>{@code locals} / {@code globals} 保存的是<b>引用</b>，Python 里
 *       {@code on_training_start} 直接赋值（后续自动更新）。Java 无法持有
 *       Python 风格的引用语义，因此这里保存引用并通过
 *       {@link #updateLocals(Map)} 显式同步（等价于 Python 的
 *       {@code update_locals}）。</li>
 * </ul>
 */
public abstract class BaseCallback implements AutoCloseable {

    /** The RL model。 */
    protected BaseAlgorithm model;

    /** Number of time the callback was called。 */
    protected int nCalls = 0;

    /** n_envs * n times env.step() was called。 */
    protected long numTimesteps = 0;

    /** Verbosity level: 0 for no output, 1 for info messages, 2 for debug messages。 */
    protected int verbose;

    /** 本地变量（rollout 收集期间）。 */
    protected final Map<String, Object> locals = new LinkedHashMap<>();

    /** 全局变量。 */
    protected final Map<String, Object> globals = new LinkedHashMap<>();

    /** Sometimes, for event callback, it is useful to have access to the parent object。 */
    protected BaseCallback parent;

    /** 是否继续训练（Java 侧扩展，便于 {@link #reset()} 复用）。 */
    protected boolean continueTraining = true;

    /** 回调执行顺序（Java 侧扩展）。 */
    protected int callbackOrder = 0;

    public BaseCallback() {
        this(0);
    }

    /**
     * @param verbose Verbosity level: 0 for no output, 1 for info messages, 2 for debug messages
     */
    public BaseCallback(int verbose) {
        this.verbose = verbose;
    }

    // ── properties ───────────────────────────────────────────

    /**
     * @return the training environment
     * @throws IllegalStateException 当 {@code model.getEnv()} 返回 {@code null}
     */
    public VecEnv getTrainingEnv() {
        VecEnv trainingEnv = model == null ? null : model.getEnv();
        if (trainingEnv == null) {
            throw new IllegalStateException(
                    "`model.get_env()` returned None, you must initialize the model with an environment to use callbacks");
        }
        return trainingEnv;
    }

    /**
     * @return the model logger
     */
    public Logger getLogger() {
        return model == null ? null : model.getLogger();
    }

    /** @return the RL model */
    public BaseAlgorithm getModel() {
        return model;
    }

    /** @return the number of times the callback was called */
    public int getNCalls() {
        return nCalls;
    }

    /** @return the number of timesteps */
    public long getNumTimesteps() {
        return numTimesteps;
    }

    /** @return the parent callback (for event callbacks) */
    public BaseCallback getParent() {
        return parent;
    }

    /** @param parent the parent callback */
    public void setParent(BaseCallback parent) {
        this.parent = parent;
    }

    /** @return the local variables */
    public Map<String, Object> getLocals() {
        return locals;
    }

    /** @return the global variables */
    public Map<String, Object> getGlobals() {
        return globals;
    }

    // ── lifecycle (Python: public methods) ────────────────────

    /**
     * Initialize the callback by saving references to the RL model and the training environment for convenience.
     *
     * @param model the RL model
     */
    public void initCallback(BaseAlgorithm model) {
        this.model = model;
        initCallback();
    }

    /**
     * Hook called after the model reference has been stored.
     * <p><b>对应 Python：{@code _init_callback}。</b></p>
     */
    protected void initCallback() {
        // no-op by default
    }

    /**
     * @param locals  the local variables
     * @param globals the global variables
     */
    public void onTrainingStart(Map<String, Object> locals, Map<String, Object> globals) {
        // Those are reference and will be updated automatically
        if (locals != null) {
            this.locals.putAll(locals);
        }
        if (globals != null) {
            this.globals.putAll(globals);
        }
        // Update num_timesteps in case training was done before
        if (model != null) {
            this.numTimesteps = model.getNumTimesteps();
        }
        onTrainingStartHook();
    }

    /**
     * Hook for training-start logic.
     * <p><b>对应 Python：{@code _on_training_start}。</b></p>
     */
    protected void onTrainingStartHook() {
        // no-op by default
    }

    /**
     * @return the rollout start hook
     */
    public void onRolloutStart() {
        onRolloutStartHook();
    }

    /**
     * Hook for rollout-start logic.
     * <p><b>对应 Python：{@code _on_rollout_start}。</b></p>
     */
    protected void onRolloutStartHook() {
        // no-op by default
    }

    /**
     * This method will be called by the model after each call to {@code env.step()}.
     * For child callback (of an {@link EventCallback}), this will be called when the event is triggered.
     *
     * @return If the callback returns false, training is aborted early
     */
    public boolean onStep() {
        nCalls++;
        if (model != null) {
            this.numTimesteps = model.getNumTimesteps();
        }
        return onStepHook();
    }

    /**
     * The per-step hook — subclasses must override this
     * (or override {@link #onStep()} directly).
     * <p><b>对应 Python：{@code _on_step}。</b></p>
     *
     * @return {@code false} to abort training
     */
    protected boolean onStepHook() {
        return continueTraining;
    }

    /**
     * Called at the end of training.
     */
    public void onTrainingEnd() {
        onTrainingEndHook();
    }

    /**
     * Hook for training-end logic.
     * <p><b>对应 Python：{@code _on_training_end}。</b></p>
     */
    protected void onTrainingEndHook() {
        // no-op by default
    }

    /**
     * Called at the end of a rollout.
     */
    public void onRolloutEnd() {
        onRolloutEndHook();
    }

    /**
     * Hook for rollout-end logic.
     * <p><b>对应 Python：{@code _on_rollout_end}。</b></p>
     */
    protected void onRolloutEndHook() {
        // no-op by default
    }

    /**
     * Update the references to the local variables.
     *
     * @param locals the local variables during rollout collection
     */
    public void updateLocals(Map<String, Object> locals) {
        if (locals != null) {
            this.locals.putAll(locals);
        }
        updateChildLocals(locals);
    }

    /**
     * Update the references to the local variables on sub callbacks.
     *
     * @param locals the local variables during rollout collection
     */
    protected void updateChildLocals(Map<String, Object> locals) {
        // no-op by default
    }

    // ── Java-side extensions ─────────────────────────────────

    /** @return the callback execution order */
    public int getCallbackOrder() {
        return callbackOrder;
    }

    /** @param order the callback execution order */
    public void setCallbackOrder(int order) {
        this.callbackOrder = order;
    }

    /** Reset the callback state so it can be reused. */
    public void reset() {
        continueTraining = true;
        nCalls = 0;
        locals.clear();
        globals.clear();
    }

    @Override
    public void close() {
    }
}
