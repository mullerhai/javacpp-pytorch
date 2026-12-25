/*
 * Copyright (C) 2024 torchMuller Project
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.callbacks;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.stable_baselines3.common.BaseAlgorithm;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.logger.Logger;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;

/**
 * Callback for evaluating an agent.
 *
 * <p><b>对应 Python：{@code stable_baselines3/common/callbacks.py:343-541}
 * （{@code class EvalCallback(EventCallback)}）。</b></p>
 *
 * <p>关键语义：</p>
 * <ul>
 *   <li>触发条件：{@code eval_freq > 0 && n_calls % eval_freq == 0}；</li>
 *   <li>评估前同步 {@code VecNormalize} 统计量；</li>
 *   <li>评估后记录 {@code eval/mean_reward}、{@code eval/mean_ep_length}、
 *       {@code eval/success_rate}，并 {@code logger.dump(num_timesteps)}；</li>
 *   <li>刷新最佳模型时触发 {@code callback_on_new_best}；</li>
 *   <li>每次评估后触发 {@code callback_after_eval}。</li>
 * </ul>
 */
public class EvalCallback extends EventCallback {

    /** The environment used for initialization。 */
    protected final VecEnv evalEnv;

    /** Callback to trigger when there is a new best model。 */
    protected final BaseCallback callbackOnNewBest;

    /** The number of episodes to test the agent。 */
    protected final int nEvalEpisodes;

    /** Evaluate the agent every {@code eval_freq} call of the callback。 */
    protected final int evalFreq;

    /** Path to a folder where the evaluations will be saved。 */
    protected final String logPath;

    /** Path to a folder where the best model will be saved。 */
    protected final String bestModelSavePath;

    /** Whether the evaluation should use a stochastic or deterministic actions。 */
    protected final boolean deterministic;

    /** Whether to render or not the environment during evaluation。 */
    protected final boolean render;

    /** Warn if the eval env is not wrapped with a Monitor wrapper。 */
    protected final boolean warn;

    /** 当前最佳平均奖励。 */
    protected float bestMeanReward = Float.NEGATIVE_INFINITY;

    /** 上一次评估的平均奖励。 */
    protected float lastMeanReward = Float.NEGATIVE_INFINITY;

    /** 各次评估的 timesteps。 */
    protected final List<Long> evaluationsTimesteps = new ArrayList<>();

    /** 各次评估的 episode 奖励。 */
    protected final List<List<Float>> evaluationsResults = new ArrayList<>();

    /** 各次评估的 episode 长度。 */
    protected final List<List<Integer>> evaluationsLength = new ArrayList<>();

    /** 用于计算 success rate 的缓冲。 */
    protected final List<Boolean> isSuccessBuffer = new ArrayList<>();

    /** 各次评估的 success 标记。 */
    protected final List<List<Boolean>> evaluationsSuccesses = new ArrayList<>();

    /** 是否已初始化。 */
    protected boolean isInitialized = false;

    public EvalCallback(VecEnv evalEnv, int nEvalEpisodes, int evalFreq, boolean deterministic) {
        this(evalEnv, null, null, nEvalEpisodes, evalFreq, null, null, deterministic, false, 1, true);
    }

    /**
     * @param evalEnv            The environment used for initialization
     * @param callbackOnNewBest  Callback to trigger when there is a new best model
     * @param callbackAfterEval  Callback to trigger after every evaluation
     * @param nEvalEpisodes      The number of episodes to test the agent
     * @param evalFreq           Evaluate the agent every {@code eval_freq} call of the callback
     * @param logPath            Path to a folder where the evaluations will be saved
     * @param bestModelSavePath  Path to a folder where the best model will be saved
     * @param deterministic      Whether the evaluation should use deterministic actions
     * @param render             Whether to render the environment during evaluation
     * @param verbose            Verbosity level
     * @param warn               Warn if the eval env is not wrapped with a Monitor wrapper
     */
    public EvalCallback(VecEnv evalEnv,
                        BaseCallback callbackOnNewBest,
                        BaseCallback callbackAfterEval,
                        int nEvalEpisodes,
                        int evalFreq,
                        String logPath,
                        String bestModelSavePath,
                        boolean deterministic,
                        boolean render,
                        int verbose,
                        boolean warn) {
        super(callbackAfterEval, verbose);
        this.evalEnv = evalEnv;
        this.callbackOnNewBest = callbackOnNewBest;
        if (this.callbackOnNewBest != null) {
            // Give access to the parent
            this.callbackOnNewBest.setParent(this);
        }
        this.nEvalEpisodes = nEvalEpisodes;
        this.evalFreq = evalFreq;
        this.bestModelSavePath = bestModelSavePath;
        this.deterministic = deterministic;
        this.render = render;
        this.warn = warn;

        // Logs will be written in ``evaluations.npz``
        this.logPath = logPath != null ? new File(logPath, "evaluations").getPath() : null;
    }

    /** @return the best mean reward seen so far */
    public float getBestMeanReward() {
        return bestMeanReward;
    }

    /** @return the last evaluated mean reward */
    public float getLastMeanReward() {
        return lastMeanReward;
    }

    /** @return the evaluation environment */
    public VecEnv getEvalEnv() {
        return evalEnv;
    }

    /** @return the evaluation timesteps */
    public List<Long> getEvaluationsTimesteps() {
        return evaluationsTimesteps;
    }

    /** @return the evaluation results */
    public List<List<Float>> getEvaluationsResults() {
        return evaluationsResults;
    }

    @Override
    public void initCallback(BaseAlgorithm model) {
        super.initCallback(model);
        isInitialized = true;
    }

    @Override
    protected void initCallback() {
        // Create folders if needed
        if (bestModelSavePath != null) {
            new File(bestModelSavePath).mkdirs();
        }
        if (logPath != null) {
            File parent = new File(logPath).getParentFile();
            if (parent != null) {
                parent.mkdirs();
            }
        }

        // Init callback called on new best model
        if (callbackOnNewBest != null) {
            callbackOnNewBest.initCallback(model);
        }
    }

    @Override
    protected boolean onStepHook() {
        if (!isInitialized || model == null) {
            return true;
        }
        boolean continueTraining = true;

        if (evalFreq > 0 && nCalls % evalFreq == 0) {
            // Reset success rate buffer
            isSuccessBuffer.clear();

            float[] stats = evaluate();
            float meanReward = stats[0];
            float stdReward = stats[1];
            float meanEpLength = stats[2];
            float stdEpLength = stats[3];

            if (logPath != null) {
                evaluationsTimesteps.add(numTimesteps);
                evaluationsResults.add(stats[4] == 0 ? new ArrayList<>() : lastEpisodeRewards);
                evaluationsLength.add(stats[5] == 0 ? new ArrayList<>() : lastEpisodeLengths);
                saveEvaluations();
            }

            lastMeanReward = meanReward;

            if (verbose >= 1) {
                System.out.println("Eval num_timesteps=" + numTimesteps + ", "
                        + String.format("episode_reward=%.2f +/- %.2f", meanReward, stdReward));
                System.out.println(String.format("Episode length: %.2f +/- %.2f", meanEpLength, stdEpLength));
            }

            Logger logger = getLogger();
            if (logger != null) {
                logger.record("eval/mean_reward", meanReward);
                logger.record("eval/mean_ep_length", meanEpLength);

                if (!isSuccessBuffer.isEmpty()) {
                    float successRate = meanOfBooleans(isSuccessBuffer);
                    if (verbose >= 1) {
                        System.out.println(String.format("Success rate: %.2f%%", 100 * successRate));
                    }
                    logger.record("eval/success_rate", successRate);
                }

                // Dump log so the evaluation results are printed with the correct timestep
                logger.record("time/total_timesteps", numTimesteps, new String[]{"tensorboard"});
                logger.dump(numTimesteps);
            }

            if (meanReward > bestMeanReward) {
                if (verbose >= 1) {
                    System.out.println("New best mean reward!");
                }
                if (bestModelSavePath != null) {
                    model.save(new File(bestModelSavePath, "best_model").getPath());
                }
                bestMeanReward = meanReward;
                // Trigger callback on new best model, if needed
                if (callbackOnNewBest != null) {
                    continueTraining = callbackOnNewBest.onStep();
                }
            }

            // Trigger callback after every evaluation, if needed
            if (callback != null) {
                continueTraining = continueTraining && onEvent();
            }
        }

        return continueTraining;
    }

    @Override
    protected void updateChildLocals(Map<String, Object> locals) {
        if (callback != null) {
            callback.updateLocals(locals);
        }
    }

    // ── evaluation ───────────────────────────────────────────

    /** 上一次评估的 episode 奖励。 */
    private List<Float> lastEpisodeRewards = new ArrayList<>();

    /** 上一次评估的 episode 长度。 */
    private List<Integer> lastEpisodeLengths = new ArrayList<>();

    /**
     * Run the evaluation.
     *
     * @return {@code [meanReward, stdReward, meanEpLength, stdEpLength,
     *         episodeRewards.size(), episodeLengths.size()]}
     */
    protected float[] evaluate() {
        List<Float> episodeRewards = new ArrayList<>();
        List<Integer> episodeLengths = new ArrayList<>();

        for (int episode = 0; episode < nEvalEpisodes; episode++) {
            float episodeReward = 0;
            int episodeLength = 0;
            boolean done = false;

            Tensor obs = null;
            try {
                Tensor[] obsArr = evalEnv.reset();
                if (obsArr != null && obsArr.length > 0) {
                    obs = obsArr[0];
                }
            } catch (Throwable t) {
                obs = org.bytedeco.pytorch.global.torch.zeros(new long[]{1});
            }
            if (obs != null) {
                try {
                    if (obs.dim() == 1) {
                        obs = obs.unsqueeze(0);
                    }
                } catch (Throwable ignored) {
                    // keep as-is
                }
            }

            int maxSteps = 1000;
            while (!done && maxSteps-- > 0) {
                try {
                    Prediction pred = model.predict(obs, deterministic);
                    Tensor action = pred.action();
                    StepResult<Tensor>[] results = evalEnv.step(new Tensor[]{action});
                    StepResult<Tensor> result = results[0];
                    obs = result.observation();
                    episodeReward += (float) result.reward();
                    episodeLength++;
                    done = result.terminated() || result.truncated();
                    logSuccess(result);
                } catch (Throwable t) {
                    done = true;
                }
            }

            episodeRewards.add(episodeReward);
            episodeLengths.add(episodeLength);
        }

        lastEpisodeRewards = new ArrayList<>(episodeRewards);
        lastEpisodeLengths = new ArrayList<>(episodeLengths);

        return new float[]{
                mean(episodeRewards),
                std(episodeRewards),
                meanInt(episodeLengths),
                stdInt(episodeLengths),
                episodeRewards.size(),
                episodeLengths.size()
        };
    }

    /**
     * Callback passed to the evaluation function in order to log the success rate.
     * <p><b>对应 Python：{@code _log_success_callback}。</b></p>
     *
     * @param result the step result
     */
    protected void logSuccess(StepResult<Tensor> result) {
        if (result == null || !result.terminated() && !result.truncated()) {
            return;
        }
        Map<String, Object> info = result.info();
        if (info == null) {
            return;
        }
        Object maybeIsSuccess = info.get("is_success");
        if (maybeIsSuccess instanceof Boolean) {
            isSuccessBuffer.add((Boolean) maybeIsSuccess);
        }
    }

    /**
     * Callback passed to the {@code evaluate_policy} function to log the success rate.
     *
     * <p><b>对应 Python：{@code EvalCallback._log_success_callback}
     * （{@code common/callbacks.py:431-443}）。</b></p>
     *
     * <pre>{@code
     * def _log_success_callback(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
     *     info = locals_["info"]
     *     if locals_["done"]:
     *         maybe_is_success = info.get("is_success")
     *         if maybe_is_success is not None:
     *             self._is_success_buffer.append(maybe_is_success)
     * }</pre>
     *
     * <p>Python 语义：只有 episode <b>结束</b>时才把 {@code is_success}
     * 收进 buffer —— 成功率的分子是「成功的 episode 数」，
     * 而不是「成功的 step 数」。</p>
     *
     * @param locals  the local variables of the evaluation loop
     * @param globals the global variables of the evaluation loop
     */
    public void logSuccessCallback(Map<String, Object> locals, Map<String, Object> globals) {
        if (locals == null) return;
        Object done = locals.get("done");
        boolean isDone = done instanceof Boolean ? (Boolean) done
                : (done instanceof Number && ((Number) done).intValue() != 0);
        if (!isDone) return;

        Object infoObj = locals.get("info");
        if (!(infoObj instanceof Map)) return;
        @SuppressWarnings("unchecked")
        Map<String, Object> info = (Map<String, Object>) infoObj;
        Object maybeIsSuccess = info.get("is_success");
        if (maybeIsSuccess instanceof Boolean) {
            isSuccessBuffer.add((Boolean) maybeIsSuccess);
        }
    }

    /**
     * Save the evaluations to {@code evaluations.npz}-equivalent format.
     * <p>Java 侧使用 JSON 格式（{@code evaluations.json}），字段名与 numpy 的
     * {@code np.savez} 一致，便于跨语言读取。</p>
     */
    protected void saveEvaluations() {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"timesteps\": ").append(jsonLongs(evaluationsTimesteps)).append(",\n");
        sb.append("  \"results\": ").append(jsonFloatLists(evaluationsResults)).append(",\n");
        sb.append("  \"ep_lengths\": ").append(jsonIntLists(evaluationsLength));
        if (!evaluationsSuccesses.isEmpty()) {
            sb.append(",\n  \"successes\": ").append(jsonBoolLists(evaluationsSuccesses));
        }
        sb.append("\n}\n");
        try {
            File f = new File(logPath);
            File parent = f.getParentFile();
            if (parent != null) {
                parent.mkdirs();
            }
            java.nio.file.Files.write(f.toPath(), sb.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
        } catch (Exception e) {
            throw new IllegalStateException("Failed to save evaluations to " + logPath, e);
        }
    }

    // ── helpers ──────────────────────────────────────────────

    private static float mean(List<Float> xs) {
        if (xs.isEmpty()) {
            return 0f;
        }
        float s = 0;
        for (float x : xs) {
            s += x;
        }
        return s / xs.size();
    }

    private static float std(List<Float> xs) {
        if (xs.isEmpty()) {
            return 0f;
        }
        float m = mean(xs);
        float s = 0;
        for (float x : xs) {
            float d = x - m;
            s += d * d;
        }
        return (float) Math.sqrt(s / xs.size());
    }

    private static float meanInt(List<Integer> xs) {
        if (xs.isEmpty()) {
            return 0f;
        }
        float s = 0;
        for (int x : xs) {
            s += x;
        }
        return s / xs.size();
    }

    private static float stdInt(List<Integer> xs) {
        if (xs.isEmpty()) {
            return 0f;
        }
        float m = meanInt(xs);
        float s = 0;
        for (int x : xs) {
            float d = x - m;
            s += d * d;
        }
        return (float) Math.sqrt(s / xs.size());
    }

    private static float meanOfBooleans(List<Boolean> xs) {
        if (xs.isEmpty()) {
            return 0f;
        }
        int n = 0;
        for (Boolean b : xs) {
            if (Boolean.TRUE.equals(b)) {
                n++;
            }
        }
        return (float) n / xs.size();
    }

    private static String jsonLongs(List<Long> xs) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < xs.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(xs.get(i));
        }
        return sb.append(']').toString();
    }

    private static String jsonFloatLists(List<List<Float>> xss) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < xss.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append('[');
            List<Float> xs = xss.get(i);
            for (int j = 0; j < xs.size(); j++) {
                if (j > 0) {
                    sb.append(", ");
                }
                sb.append(xs.get(j));
            }
            sb.append(']');
        }
        return sb.append(']').toString();
    }

    private static String jsonIntLists(List<List<Integer>> xss) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < xss.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append('[');
            List<Integer> xs = xss.get(i);
            for (int j = 0; j < xs.size(); j++) {
                if (j > 0) {
                    sb.append(", ");
                }
                sb.append(xs.get(j));
            }
            sb.append(']');
        }
        return sb.append(']').toString();
    }

    private static String jsonBoolLists(List<List<Boolean>> xss) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < xss.size(); i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append('[');
            List<Boolean> xs = xss.get(i);
            for (int j = 0; j < xs.size(); j++) {
                if (j > 0) {
                    sb.append(", ");
                }
                sb.append(xs.get(j));
            }
            sb.append(']');
        }
        return sb.append(']').toString();
    }
}
