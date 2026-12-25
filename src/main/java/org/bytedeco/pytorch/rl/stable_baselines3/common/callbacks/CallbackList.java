/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm;

/**
 * Class for chaining callbacks.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:192-241}
 * （{@code class CallbackList(BaseCallback)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>{@code _on_step} 会<b>遍历所有</b>子回调（不短路），任一子回调返回
 *       {@code false} 即停止训练 —— 注意 Python 用的是
 *       {@code continue_training = callback.on_step() and continue_training}，
 *       <b>所有</b>子回调都会被调用。</li>
 *   <li>{@code _init_callback} 会把 {@code self.parent} 透传给所有子回调
 *       （修复 upstream issue #1791）。</li>
 * </ul>
 *
 * <p>Java 侧额外提供 {@link #getCallbackOrder()} 排序（Python 无此特性，
 * 是本项目对 {@code CallbackList} 的企业级增强）。</p>
 */
public class CallbackList extends BaseCallback {

    /** The chained callbacks。 */
    private final List<BaseCallback> callbacks;

    /**
     * @param callbacks A list of callbacks that will be called sequentially
     */
    public CallbackList(List<BaseCallback> callbacks) {
        this.callbacks = new ArrayList<>(callbacks == null ? java.util.Collections.emptyList() : callbacks);
        this.callbacks.sort(Comparator.comparingInt(BaseCallback::getCallbackOrder));
    }

    /** @return the chained callbacks */
    public List<BaseCallback> getCallbacks() {
        return callbacks;
    }

    @Override
    protected void initCallback() {
        for (BaseCallback callback : callbacks) {
            callback.initCallback(model);

            // Fix for https://github.com/DLR-RM/stable-baselines3/issues/1791
            // pass through the parent callback to all children
            callback.setParent(this.parent);
        }
    }

    @Override
    protected void onTrainingStartHook() {
        for (BaseCallback callback : callbacks) {
            callback.onTrainingStart(locals, globals);
        }
    }

    @Override
    public void onRolloutStart() {
        for (BaseCallback callback : callbacks) {
            callback.onRolloutStart();
        }
    }

    @Override
    protected boolean onStepHook() {
        boolean continueTraining = true;
        for (BaseCallback callback : callbacks) {
            // Return False (stop training) if at least one callback returns False
            // 注意：Python 这里不会短路，所有子回调都会被调用。
            continueTraining = callback.onStep() && continueTraining;
        }
        return continueTraining;
    }

    @Override
    protected void onRolloutEndHook() {
        for (BaseCallback callback : callbacks) {
            callback.onRolloutEnd();
        }
    }

    @Override
    protected void onTrainingEndHook() {
        for (BaseCallback callback : callbacks) {
            callback.onTrainingEnd();
        }
    }

    @Override
    protected void updateChildLocals(Map<String, Object> locals) {
        for (BaseCallback callback : callbacks) {
            callback.updateLocals(locals);
        }
    }

    @Override
    public void reset() {
        super.reset();
        for (BaseCallback callback : callbacks) {
            callback.reset();
        }
    }
}
