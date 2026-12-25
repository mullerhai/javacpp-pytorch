/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.evaluation;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.utils.Utils;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecMonitor;

/**
 * Utility for evaluating a trained policy over a fixed number of episodes.
 *
 * <p>
 * Mirrors sb3's {@code evaluate_policy}: rolls the policy out for {@code n_eval_episodes}
 * and reports the mean / std of the per-episode return. If the env isn't wrapped in
 * {@code Monitor}, the user gets a warning (it can affect the reported return/length).
 * </p>
 */
public final class Evaluation {

    private Evaluation() {}

    /**
     * Result of an evaluation run.
     */
    public static class Result {
        public final float meanReward;
        public final float stdReward;
        public final int episodes;
        public Result(float meanReward, float stdReward, int episodes) {
            this.meanReward = meanReward;
            this.stdReward = stdReward;
            this.episodes = episodes;
        }
        @Override
        public String toString() {
            return String.format("EvaluationResult(mean=%.4f, std=%.4f, episodes=%d)", meanReward, stdReward, episodes);
        }
    }

    /**
     * Run the policy for {@code nEvalEpisodes} and return mean / std of returns.
     *
     * @param model          Anything with a {@code predict(Tensor, boolean) -> Prediction} method.
     *                       Typically a {@code BaseAlgorithm} or {@code BasePolicy}.
     * @param env            Vectorized or single environment.
     * @param nEvalEpisodes  Total number of episodes to evaluate.
     * @param deterministic  Whether to use deterministic action selection.
     * @return Mean ± std of per-episode returns.
     */
    public static Result evaluatePolicy(Object model, Env<?, ?> env, int nEvalEpisodes, boolean deterministic) {
        // Wrap single env in DummyVecEnv if needed
        VecEnv vecEnv;
        if (env instanceof VecEnv) {
            vecEnv = (VecEnv) env;
        } else {
            try {
                Class<?> dummyCls = Class.forName("org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.DummyVecEnv");
                vecEnv = (VecEnv) dummyCls.getConstructor(java.util.List.class)
                    .newInstance(Arrays.asList(new java.util.function.Supplier() {
                        @Override
                        public Object get() { return env; }
                    }));
            } catch (Throwable t) {
                throw new IllegalArgumentException("Cannot wrap env: " + t.getMessage());
            }
        }

        // Wrap with VecMonitor if missing
        if (!(vecEnv instanceof VecMonitor)) {
            System.out.println("[evaluate_policy] Warning: evaluation env is not wrapped in a Monitor wrapper");
            vecEnv = new VecMonitor(vecEnv);
        }

        int nEnvs = vecEnv.getNumEnvs();
        int[] episodeCounts = new int[nEnvs];
        int[] targets = new int[nEnvs];
        for (int i = 0; i < nEnvs; i++) targets[i] = (nEvalEpisodes + i) / nEnvs;

        float[] currR = new float[nEnvs];
        int[] currL = new int[nEnvs];

        List<Float> episodeRewards = new ArrayList<>();
        List<Integer> episodeLengths = new ArrayList<>();

        Tensor[] obs = vecEnv.reset();
        Tensor[] state = null;
        boolean[] epStart = new boolean[nEnvs];
        Arrays.fill(epStart, true);

        while (anyLessThan(episodeCounts, targets)) {
            // Predict
            Prediction pred = invokePredict(model, obs[0], deterministic);
            Tensor action = pred.action();

            StepResult<Tensor>[] res = vecEnv.step(new Tensor[]{action});
            Tensor[] newObs = new Tensor[res.length];
            float[] rewards = new float[res.length];
            boolean[] dones = new boolean[res.length];
            boolean[] infos = new boolean[res.length];
            for (int i = 0; i < res.length; i++) {
                newObs[i] = res[i].observation();
                rewards[i] = (float) res[i].reward();
                dones[i] = res[i].terminated() || res[i].truncated();
                infos[i] = dones[i];
            }
            for (int i = 0; i < nEnvs; i++) {
                currR[i] += rewards[i];
                currL[i] += 1;
                epStart[i] = dones[i];
                if (dones[i]) {
                    episodeRewards.add(currR[i]);
                    episodeLengths.add(currL[i]);
                    episodeCounts[i] += 1;
                    currR[i] = 0f;
                    currL[i] = 0;
                }
            }
            obs = newObs;
        }

        float mean = (float) Utils.safeMean(toFloatArray(episodeRewards));
        float std = stdDev(episodeRewards);
        return new Result(mean, std, episodeRewards.size());
    }

    private static float[] toFloatArray(List<Float> list) {
        float[] arr = new float[list.size()];
        for (int i = 0; i < list.size(); i++) arr[i] = list.get(i);
        return arr;
    }

    private static float stdDev(List<Float> values) {
        if (values.size() < 2) return 0f;
        float mean = (float) Utils.safeMean(toFloatArray(values));
        double s = 0;
        for (float v : values) s += (v - mean) * (v - mean);
        return (float) Math.sqrt(s / values.size());
    }

    private static boolean anyLessThan(int[] a, int[] b) {
        for (int i = 0; i < a.length; i++) {
            if (a[i] < b[i]) return true;
        }
        return false;
    }

    private static Prediction invokePredict(Object model, Tensor obs, boolean deterministic) {
        try {
            return (Prediction) model.getClass().getMethod("predict", Tensor.class, boolean.class)
                .invoke(model, obs, deterministic);
        } catch (Throwable t) {
            try {
                return (Prediction) model.getClass().getMethod("predict", float[].class, boolean.class)
                    .invoke(model, Utils.tensorToFloatArray(obs), deterministic);
            } catch (Throwable t2) {
                return new Prediction(org.bytedeco.pytorch.global.torch.zeros(new long[]{1}));
            }
        }
    }
}
