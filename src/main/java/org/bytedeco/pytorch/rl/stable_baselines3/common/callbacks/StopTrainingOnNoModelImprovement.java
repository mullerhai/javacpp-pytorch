/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

/**
 * Stop the training early if there is no new best model after more than N consecutive evaluations.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:653-692}
 * （{@code class StopTrainingOnNoModelImprovement(BaseCallback)}）。</b></p>
 *
 * <p>必须与 {@code EvalCallback} 一起使用。</p>
 */
public class StopTrainingOnNoModelImprovement extends BaseCallback {

    /** Maximum number of consecutive evaluations without a new best model。 */
    protected final int maxNoImprovementEvals;

    /** Number of evaluations before start to count evaluations without improvements。 */
    protected final int minEvals;

    /** 上一次评估时的 {@code best_mean_reward}。 */
    protected float lastBestMeanReward = Float.NEGATIVE_INFINITY;

    /** 连续没有提升的评估次数。 */
    protected int noImprovementEvals = 0;

    public StopTrainingOnNoModelImprovement(int maxNoImprovementEvals) {
        this(maxNoImprovementEvals, 0, 0);
    }

    /**
     * @param maxNoImprovementEvals Maximum number of consecutive evaluations without a new best model
     * @param minEvals               Number of evaluations before start to count evaluations without improvements
     * @param verbose                Verbosity level: 0 for no output, 1 for indicating when training ended
     */
    public StopTrainingOnNoModelImprovement(int maxNoImprovementEvals, int minEvals, int verbose) {
        super(verbose);
        this.maxNoImprovementEvals = maxNoImprovementEvals;
        this.minEvals = minEvals;
    }

    /** @return the number of consecutive no-improvement evaluations */
    public int getNoImprovementEvals() {
        return noImprovementEvals;
    }

    @Override
    protected boolean onStepHook() {
        if (!(parent instanceof EvalCallback)) {
            throw new IllegalStateException(
                    "``StopTrainingOnNoModelImprovement`` callback must be used with an ``EvalCallback``");
        }
        EvalCallback eval = (EvalCallback) parent;

        boolean continueTraining = true;

        if (nCalls > minEvals) {
            float bestMeanReward = eval.getBestMeanReward();
            if (bestMeanReward > lastBestMeanReward) {
                noImprovementEvals = 0;
            } else {
                noImprovementEvals++;
                if (noImprovementEvals > maxNoImprovementEvals) {
                    continueTraining = false;
                }
            }
        }

        lastBestMeanReward = eval.getBestMeanReward();

        if (verbose >= 1 && !continueTraining) {
            System.out.println("Stopping training because there was no new best model in the last "
                    + noImprovementEvals + " evaluations");
        }

        return continueTraining;
    }
}
