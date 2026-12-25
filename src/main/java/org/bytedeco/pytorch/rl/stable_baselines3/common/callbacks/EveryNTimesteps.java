/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

/**
 * Trigger a callback every {@code n_steps} timesteps.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:573-592}
 * （{@code class EveryNTimesteps(EventCallback)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, n_steps: int, callback: BaseCallback):
 *     super().__init__(callback)
 *     self.n_steps = n_steps
 *     self.last_time_trigger = 0
 *
 * def _on_step(self) -> bool:
 *     if (self.num_timesteps - self.last_time_trigger) >= self.n_steps:
 *         self.last_time_trigger = self.num_timesteps
 *         return self._on_event()
 *     return True
 * }</pre>
 */
public class EveryNTimesteps extends EventCallback {

    /** Number of timesteps between two trigger。 */
    protected final int nSteps;

    /** 上一次触发时的 timesteps。 */
    protected long lastTimeTrigger = 0;

    /**
     * @param nSteps   Number of timesteps between two trigger
     * @param callback Callback that will be called when the event is triggered
     */
    public EveryNTimesteps(int nSteps, BaseCallback callback) {
        super(callback);
        this.nSteps = nSteps;
    }

    /** @return the trigger interval in timesteps */
    public int getNSteps() {
        return nSteps;
    }

    @Override
    protected boolean onStepHook() {
        if ((numTimesteps - lastTimeTrigger) >= nSteps) {
            lastTimeTrigger = numTimesteps;
            return onEvent();
        }
        return true;
    }
}
