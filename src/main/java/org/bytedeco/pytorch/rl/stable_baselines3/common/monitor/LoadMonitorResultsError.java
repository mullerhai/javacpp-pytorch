/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.monitor;

/**
 * Raised when loading the monitor log fails.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/monitor.py:156-161}
 * （{@code class LoadMonitorResultsError(Exception)}）。</b></p>
 */
public class LoadMonitorResultsError extends RuntimeException {

    private static final long serialVersionUID = 1L;

    public LoadMonitorResultsError(String message) {
        super(message);
    }

    public LoadMonitorResultsError(String message, Throwable cause) {
        super(message, cause);
    }
}
