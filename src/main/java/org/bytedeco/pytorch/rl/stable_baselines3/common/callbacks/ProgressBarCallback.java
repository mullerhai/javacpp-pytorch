/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.util.Map;

/**
 * Display a progress bar when training an SB3 agent.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:694-730}
 * （{@code class ProgressBarCallback(BaseCallback)}）。</b></p>
 *
 * <p>Python 依赖 {@code tqdm} + {@code rich}；Java 侧没有等价的依赖，
 * 因此这里实现一个<b>纯 ASCII 进度条</b>（每 10% 打印一行），保持
 * "训练时能看到进度" 这一核心语义，同时不引入额外依赖。</p>
 */
public class ProgressBarCallback extends BaseCallback {

    /** 训练目标总步数。 */
    protected long totalTimesteps;

    /** 上次打印的百分比。 */
    protected int lastPrintPercent = -1;

    /** 进度条宽度（字符）。 */
    protected int barWidth = 30;

    @Override
    public void onTrainingStart(Map<String, Object> locals, Map<String, Object> globals) {
        super.onTrainingStart(locals, globals);
        if (model != null) {
            try {
                totalTimesteps = model.getTotalTimesteps();
            } catch (Throwable t) {
                totalTimesteps = 0;
            }
        }
    }

    @Override
    protected boolean onStepHook() {
        if (model == null || totalTimesteps <= 0) {
            return true;
        }

        int currentPercent = (int) (model.getNumTimesteps() * 100 / totalTimesteps);
        if (currentPercent > lastPrintPercent && currentPercent % 10 == 0) {
            int filled = Math.min(barWidth, currentPercent * barWidth / 100);
            StringBuilder sb = new StringBuilder();
            sb.append("Progress: [");
            for (int i = 0; i < barWidth; i++) {
                sb.append(i < filled ? '=' : ' ');
            }
            sb.append("] ").append(currentPercent).append("% (")
              .append(model.getNumTimesteps()).append("/").append(totalTimesteps).append(" steps)");
            System.out.println(sb);
            lastPrintPercent = currentPercent;
        }

        return continueTraining;
    }
}
