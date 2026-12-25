/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

/**
 * Constant schedule that always returns the same value.
 * Useful for fixed learning rates or clip ranges.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/utils.py:135-151}
 * （{@code class ConstantSchedule}）。</b></p>
 *
 * <p>Python 语义：{@code def __call__(self, _: float) -> float: return self.val}
 * —— 忽略 {@code progress_remaining}，永远返回同一个值。</p>
 */
public class ConstantSchedule implements Schedule {

    /** constant value。 */
    public final float val;

    public ConstantSchedule(float val) {
        this.val = val;
    }

    @Override
    public float getValue(float progressRemaining) {
        return val;
    }

    @Override
    public String toString() {
        return "ConstantSchedule(val=" + val + ")";
    }
}
