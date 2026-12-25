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
package org.bytedeco.pytorch.rl.gymnasium.examples;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

/**
 * Example 8: Multi-Episode Evaluation with Random Policy
 *
 * Run multiple episodes with random policy and compute average reward.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * import numpy as np
 * env = gym.make("CartPole-v1")
 * episodes = 100
 * reward_list = []
 * for ep in range(episodes):
 *     obs, info = env.reset()
 *     total_r = 0
 *     while True:
 *         a = env.action_space.sample()
 *         obs, r, done, trunc, info = env.step(a)
 *         total_r += r
 *         if done or trunc:
 *             break
 *     reward_list.append(total_r)
 * env.close()
 * print(f"Average reward: {np.mean(reward_list):.2f}")
 * ```
 */
public class Example08MultiEpisodeEvaluation {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 8: Multi-Episode Evaluation");
        System.out.println("=".repeat(60));
        System.out.println();

        int numEpisodes = 100;
        System.out.println("Running " + numEpisodes + " episodes with random policy...");
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("CartPole-v1")) {
            double[] rewards = new double[numEpisodes];
            int[] lengths = new int[numEpisodes];

            long startTime = System.currentTimeMillis();

            for (int ep = 0; ep < numEpisodes; ep++) {
                ObsResult<float[]> result = env.reset(-1, null);
                float[] observation = result.observation();

                double totalReward = 0;
                int step = 0;
                boolean done = false;

                while (!done) {
                    int action = env.getActionSpace().sample();
                    StepResult<float[]> stepResult = env.step(action);

                    observation = stepResult.observation();
                    double reward = stepResult.reward();
                    boolean terminated = stepResult.terminated();
                    boolean truncated = stepResult.truncated();
                    done = terminated || truncated;

                    totalReward += reward;
                    step++;

                    if (step > 10000) {
                        System.err.println("Warning: Episode exceeded 10000 steps, forcing stop");
                        break;
                    }
                }

                rewards[ep] = totalReward;
                lengths[ep] = step;
            }

            long endTime = System.currentTimeMillis();
            double elapsedSeconds = (endTime - startTime) / 1000.0;

            double meanReward = 0;
            double meanLength = 0;
            double maxReward = rewards[0];
            double minReward = rewards[0];
            double sumReward = 0;
            double sumLength = 0;

            for (int i = 0; i < numEpisodes; i++) {
                sumReward += rewards[i];
                sumLength += lengths[i];
                maxReward = Math.max(maxReward, rewards[i]);
                minReward = Math.min(minReward, rewards[i]);
            }
            meanReward = sumReward / numEpisodes;
            meanLength = sumLength / numEpisodes;

            double varianceReward = 0;
            for (int i = 0; i < numEpisodes; i++) {
                double diff = rewards[i] - meanReward;
                varianceReward += diff * diff;
            }
            varianceReward /= numEpisodes;
            double stdReward = Math.sqrt(varianceReward);

            System.out.println("-".repeat(60));
            System.out.println("Statistics over " + numEpisodes + " episodes:");
            System.out.println("-".repeat(60));
            System.out.printf("  Mean reward:   %.2f%n", meanReward);
            System.out.printf("  Std reward:   %.2f%n", stdReward);
            System.out.printf("  Min reward:   %.2f%n", minReward);
            System.out.printf("  Max reward:   %.2f%n", maxReward);
            System.out.printf("  Mean length:  %.2f steps%n", meanLength);
            System.out.println();
            System.out.printf("  Total time:   %.2f seconds%n", elapsedSeconds);
            System.out.printf("  Episodes/sec:  %.2f%n", numEpisodes / elapsedSeconds);
            System.out.println("-".repeat(60));

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 8 Complete!");
    }
}
