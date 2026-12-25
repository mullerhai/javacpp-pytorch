/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

/**
 * Stop the training once a threshold in episodic reward has been reached.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:544-571}
 * （{@code class StopTrainingOnRewardThreshold(BaseCallback)}）。</b></p>
 *
 * <p>必须与 {@code EvalCallback} 一起使用 —— Python 通过
 * {@code self.parent.best_mean_reward} 读取父回调的当前最佳平均奖励。</p>
 */
public class StopTrainingOnRewardThreshold extends BaseCallback {

    /** Minimum expected reward per episode to stop training。 */
    protected final float rewardThreshold;

    public StopTrainingOnRewardThreshold(float rewardThreshold) {
        this(rewardThreshold, 0);
    }

    /**
     * @param rewardThreshold Minimum expected reward per episode to stop training
     * @param verbose         Verbosity level: 0 for no output, 1 for indicating when training ended
     */
    public StopTrainingOnRewardThreshold(float rewardThreshold, int verbose) {
        super(verbose);
        this.rewardThreshold = rewardThreshold;
    }

    /** @return the reward threshold */
    public float getRewardThreshold() {
        return rewardThreshold;
    }

    @Override
    protected boolean onStepHook() {
        if (!(parent instanceof EvalCallback)) {
            throw new IllegalStateException(
                    "``StopTrainingOnMinimumReward`` callback must be used with an ``EvalCallback``");
        }
        EvalCallback eval = (EvalCallback) parent;
        float bestMeanReward = eval.getBestMeanReward();
        boolean continueTraining = bestMeanReward < rewardThreshold;
        if (verbose >= 1 && !continueTraining) {
            System.out.println("Stopping training because the mean reward " + bestMeanReward
                    + " is above the threshold " + rewardThreshold);
        }
        return continueTraining;
    }
}
