/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

/**
 * Wrapper that ensures the output of a Schedule is cast to float.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/utils.py:80-105}
 * （{@code class FloatSchedule}）。</b></p>
 *
 * <p>Python 语义：</p>
 * <pre>{@code
 * def __init__(self, value_schedule: Schedule | float):
 *     if isinstance(value_schedule, FloatSchedule):
 *         self.value_schedule = value_schedule.value_schedule
 *     elif isinstance(value_schedule, (float, int)):
 *         self.value_schedule = ConstantSchedule(float(value_schedule))
 *     else:
 *         assert callable(value_schedule), ...
 *         self.value_schedule = value_schedule
 * }</pre>
 *
 * <p>即：包一层 {@link FloatSchedule} 会<b>解包</b>（不叠加），
 * 传数字则等价于 {@link ConstantSchedule}。</p>
 */
public class FloatSchedule implements Schedule {

    private final Schedule valueSchedule;

    public FloatSchedule(Schedule valueSchedule) {
        if (valueSchedule instanceof FloatSchedule) {
            // Unwrap — Python does not nest FloatSchedule inside FloatSchedule.
            this.valueSchedule = ((FloatSchedule) valueSchedule).valueSchedule;
        } else if (valueSchedule == null) {
            throw new IllegalArgumentException(
                    "The learning rate schedule must be a float or a callable, not null");
        } else {
            this.valueSchedule = valueSchedule;
        }
    }

    public FloatSchedule(float value) {
        this.valueSchedule = new ConstantSchedule(value);
    }

    /** @return 被包装的 schedule */
    public Schedule getValueSchedule() {
        return valueSchedule;
    }

    @Override
    public float getValue(float progressRemaining) {
        return valueSchedule.getValue(progressRemaining);
    }

    @Override
    public String toString() {
        return "FloatSchedule(" + valueSchedule + ")";
    }
}
