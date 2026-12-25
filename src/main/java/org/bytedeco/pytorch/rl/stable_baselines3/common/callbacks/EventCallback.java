/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.util.Map;

/**
 * Base class for triggering callback on event.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:148-190}
 * （{@code class EventCallback(BaseCallback)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, callback=None, verbose=0):
 *     super().__init__(verbose=verbose)
 *     self.callback = callback
 *     if callback is not None:
 *         self.callback.parent = self
 *
 * def init_callback(self, model):
 *     super().init_callback(model)
 *     if self.callback is not None:
 *         self.callback.init_callback(self.model)
 *
 * def _on_training_start(self):
 *     if self.callback is not None:
 *         self.callback.on_training_start(self.locals, self.globals)
 *
 * def _on_event(self) -> bool:
 *     if self.callback is not None:
 *         return self.callback.on_step()
 *     return True
 *
 * def _on_step(self) -> bool:
 *     return True
 * }</pre>
 */
public class EventCallback extends BaseCallback {

    /** Callback that will be called when an event is triggered。 */
    protected BaseCallback callback;

    public EventCallback() {
        this(null, 0);
    }

    /**
     * @param callback Callback that will be called when an event is triggered
     */
    public EventCallback(BaseCallback callback) {
        this(callback, 0);
    }

    /**
     * @param callback Callback that will be called when an event is triggered
     * @param verbose  Verbosity level: 0 for no output, 1 for info messages, 2 for debug messages
     */
    public EventCallback(BaseCallback callback, int verbose) {
        super(verbose);
        this.callback = callback;
        // Give access to the parent
        if (callback != null) {
            callback.setParent(this);
        }
    }

    /** @return the child callback */
    public BaseCallback getCallback() {
        return callback;
    }

    @Override
    public void initCallback(org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm model) {
        super.initCallback(model);
        if (callback != null) {
            callback.initCallback(model);
        }
    }

    @Override
    protected void onTrainingStartHook() {
        if (callback != null) {
            callback.onTrainingStart(locals, globals);
        }
    }

    /**
     * Trigger the child callback.
     * <p><b>对应 Python：{@code _on_event}。</b></p>
     *
     * @return {@code false} to abort training
     */
    protected boolean onEvent() {
        if (callback != null) {
            return callback.onStep();
        }
        return true;
    }

    @Override
    protected boolean onStepHook() {
        return true;
    }

    @Override
    protected void updateChildLocals(Map<String, Object> locals) {
        if (callback != null) {
            callback.updateLocals(locals);
        }
    }
}
