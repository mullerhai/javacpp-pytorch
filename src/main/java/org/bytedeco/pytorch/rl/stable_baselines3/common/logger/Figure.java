/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.logger;

/**
 * Figure data class storing a matplotlib figure and whether to close the figure after logging it.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/logger.py:48-58}
 * （{@code class Figure}）。</b></p>
 *
 * <p>Java 侧没有 matplotlib，因此本类保留一个 <b>不透明载体</b>
 * （{@link #figure} 为 {@link Object}），用于承载由外部绘图后端（例如 JFreeChart
 * 或 Python 侧 matplotlib 序列化结果）产生的图形对象。写入到非 TensorBoard
 * 格式时同样会触发 {@link FormatUnsupportedError}。</p>
 */
public class Figure {

    /** figure to log —— 不透明载体。 */
    public final Object figure;

    /** if true, close the figure after logging it。 */
    public final boolean close;

    public Figure(Object figure, boolean close) {
        this.figure = figure;
        this.close = close;
    }

    @Override
    public String toString() {
        return "Figure(close=" + close + ")";
    }
}
