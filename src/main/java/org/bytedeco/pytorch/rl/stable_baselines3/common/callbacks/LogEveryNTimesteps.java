/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.util.Map;

/**
 * Log data every {@code n_steps} timesteps.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:594-608}
 * （{@code class LogEveryNTimesteps(EveryNTimesteps)}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, n_steps: int):
 *     super().__init__(n_steps, callback=ConvertCallback(self._log_data))
 *
 * def _log_data(self, _locals, _globals) -> bool:
 *     self.model.dump_logs()
 *     return True
 * }</pre>
 *
 * <p><b>Java 侧实现说明</b>：Python 用 {@code ConvertCallback(self._log_data)} 包装
 * 一个绑定方法。Java 无法在 {@code super()} 参数中引用尚未构造的外层实例，
 * 因此这里直接重写 {@link #onEvent()} —— 行为与 Python 完全一致
 * （每 {@code n_steps} 触发一次 {@code model.dump_logs()}）。</p>
 */
public class LogEveryNTimesteps extends EveryNTimesteps {

    /**
     * @param nSteps Number of timesteps between two trigger
     */
    public LogEveryNTimesteps(int nSteps) {
        super(nSteps, null);
    }

    @Override
    protected boolean onEvent() {
        if (model != null) {
            model.dumpLogs(0);
        }
        return true;
    }

    /**
     * Log the training data.
     *
     * <p><b>对应 Python：{@code LogEveryNTimesteps._log_data}
     * （{@code common/callbacks.py:605-608}）。</b></p>
     *
     * <pre>{@code
     * def _log_data(self, _locals: dict[str, Any], _globals: dict[str, Any]) -> bool:
     *     self.model.dump_logs()
     *     return True
     * }</pre>
     *
     * @param locals  the local variables of the training loop
     * @param globals the global variables of the training loop
     * @return always {@code true} (the training must continue)
     */
    public boolean logData(Map<String, Object> locals, Map<String, Object> globals) {
        if (model != null) {
            model.dumpLogs(0);
        }
        return true;
    }
}
