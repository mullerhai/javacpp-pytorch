/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

/**
 * Stop the training once a maximum number of episodes are played.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:610-651}
 * （{@code class StopTrainingOnMaxEpisodes(BaseCallback)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>{@code _total_max_episodes = max_episodes * num_envs}；</li>
 *   <li>每步累加 {@code locals["dones"]} 的和（并行环境同时结束多个 episode）；</li>
 *   <li>{@code n_episodes < _total_max_episodes} 时继续训练。</li>
 * </ul>
 */
public class StopTrainingOnMaxEpisodes extends BaseCallback {

    /** Maximum number of episodes to stop training。 */
    protected final int maxEpisodes;

    /** {@code max_episodes * num_envs} —— 在 {@code _init_callback} 时确定。 */
    protected int totalMaxEpisodes;

    /** 已完成的 episode 数。 */
    protected int nEpisodes = 0;

    public StopTrainingOnMaxEpisodes(int maxEpisodes) {
        this(maxEpisodes, 0);
    }

    /**
     * @param maxEpisodes Maximum number of episodes to stop training
     * @param verbose     Verbosity level: 0 for no output, 1 for indicating when training ended
     */
    public StopTrainingOnMaxEpisodes(int maxEpisodes, int verbose) {
        super(verbose);
        this.maxEpisodes = maxEpisodes;
        this.totalMaxEpisodes = maxEpisodes;
    }

    /** @return the configured episode cap */
    public int getMaxEpisodes() {
        return maxEpisodes;
    }

    /** @return the number of episodes completed so far */
    public int getNEpisodes() {
        return nEpisodes;
    }

    @Override
    protected void initCallback() {
        // At start set total max according to number of environments
        int numEnvs = getTrainingEnv().getNumEnvs();
        this.totalMaxEpisodes = maxEpisodes * numEnvs;
    }

    @Override
    protected boolean onStepHook() {
        // Check that the `dones` local variable is defined
        Object donesObj = locals.get("dones");
        if (donesObj == null) {
            throw new IllegalStateException(
                    "`dones` variable is not defined, please check your code next to `callback.on_step()`");
        }
        nEpisodes += countDones(donesObj);

        boolean continueTraining = nEpisodes < totalMaxEpisodes;

        if (verbose >= 1 && !continueTraining) {
            int numEnvs = getTrainingEnv().getNumEnvs();
            float meanEpisodesPerEnv = numEnvs > 0 ? (float) nEpisodes / numEnvs : 0f;
            String meanEpStr = numEnvs > 1
                    ? String.format("with an average of %.2f episodes per env", meanEpisodesPerEnv)
                    : "";

            System.out.println("Stopping training with a total of " + numTimesteps + " steps because the "
                    + locals.get("tb_log_name") + " model reached max_episodes=" + maxEpisodes + ", "
                    + "by playing for " + nEpisodes + " episodes " + meanEpStr);
        }
        return continueTraining;
    }

    /**
     * Count how many episodes finished in this step.
     * <p>Python: {@code np.sum(self.locals["dones"]).item()}。</p>
     *
     * @param dones the {@code dones} local variable
     * @return the number of finished episodes
     */
    private static int countDones(Object dones) {
        if (dones instanceof boolean[]) {
            int n = 0;
            for (boolean b : (boolean[]) dones) {
                if (b) {
                    n++;
                }
            }
            return n;
        }
        if (dones instanceof Boolean[]) {
            int n = 0;
            for (Boolean b : (Boolean[]) dones) {
                if (Boolean.TRUE.equals(b)) {
                    n++;
                }
            }
            return n;
        }
        if (dones instanceof int[]) {
            int n = 0;
            for (int b : (int[]) dones) {
                if (b != 0) {
                    n++;
                }
            }
            return n;
        }
        if (dones instanceof Number) {
            return ((Number) dones).intValue();
        }
        if (dones instanceof Iterable) {
            int n = 0;
            for (Object b : (Iterable<?>) dones) {
                if (b instanceof Boolean) {
                    if ((Boolean) b) {
                        n++;
                    }
                } else if (b instanceof Number) {
                    if (((Number) b).intValue() != 0) {
                        n++;
                    }
                }
            }
            return n;
        }
        throw new IllegalStateException("Unsupported `dones` type: " + dones.getClass().getName());
    }
}
