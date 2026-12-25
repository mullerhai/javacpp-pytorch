/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.utils;

/**
 * LinearSchedule interpolates linearly between start and end between
 * {@code progress_remaining} = 1 and {@code progress_remaining} = {@code end_fraction}.
 *
 * <p>This is used in DQN for linearly annealing the exploration fraction
 * (epsilon for the epsilon-greedy strategy).</p>
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/utils.py:107-133}
 * （{@code class LinearSchedule}）。</b></p>
 *
 * <p><b>Python 语义要点。</b>
 * 注意它和 {@link Schedule#linear(float, float)} <b>不是</b>同一个东西：</p>
 * <pre>{@code
 * def __call__(self, progress_remaining: float) -> float:
 *     if (1 - progress_remaining) > self.end_fraction:
 *         return self.end
 *     else:
 *         return self.start + (1 - progress_remaining) * (self.end - self.start) / self.end_fraction
 * }</pre>
 * <ul>
 *   <li>训练进度超过 {@code end_fraction} 之后<b>直接返回 end</b>（不再插值）；</li>
 *   <li>插值用的是 {@code 1 - progress_remaining}（已完成的进度）。</li>
 * </ul>
 *
 * <p>这个区别很关键：Python 的 {@code LinearSchedule} 是<b>分段</b>的，
 * 而旧的 Java {@code Schedule.linear()} 是全程线性 —— 用在 epsilon 退火上
 * 会得到<b>完全不同</b>的曲线。</p>
 */
public class LinearSchedule implements Schedule {

    /** value to start with if {@code progress_remaining} = 1。 */
    public final float start;

    /** value to end with if {@code progress_remaining} = 0。 */
    public final float end;

    /** fraction of {@code progress_remaining} where end is reached。 */
    public final float endFraction;

    public LinearSchedule(float start, float end, float endFraction) {
        this.start = start;
        this.end = end;
        this.endFraction = endFraction;
    }

    @Override
    public float getValue(float progressRemaining) {
        if ((1 - progressRemaining) > endFraction) {
            return end;
        }
        return start + (1 - progressRemaining) * (end - start) / endFraction;
    }

    @Override
    public String toString() {
        return "LinearSchedule(start=" + start + ", end=" + end
                + ", end_fraction=" + endFraction + ")";
    }
}
