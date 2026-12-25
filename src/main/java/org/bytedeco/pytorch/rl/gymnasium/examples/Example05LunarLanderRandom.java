/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this this file except in compliance with the License.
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
 * Example 5: LunarLander-v2 Random Agent (Classic Discrete Landing Environment)
 *
 * The goal is to land a lunar module safely on the landing pad.
 * This is a more complex environment with discrete actions.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("LunarLander-v2", render_mode="human")
 * obs, info = env.reset(seed=42)
 * while True:
 *     action = env.action_space.sample()
 *     obs, reward, terminated, truncated, info = env.step(action)
 *     if terminated or truncated:
 *         break
 * env.close()
 * ```
 */
public class Example05LunarLanderRandom {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 5: LunarLander-v2 - Random Agent");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("LunarLander Challenge:");
        System.out.println("  - Goal: Land the module safely on the pad");
        System.out.println("  - Actions: 0=nothing, 1=left, 2=main, 3=right");
        System.out.println("  - Reward: Based on position, velocity, and fuel");
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("LunarLander-v2")) {
            System.out.println("Observation space: " + env.getObservationSpace());
            System.out.println("Action space: " + env.getActionSpace());
            System.out.println();

            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial observation (normalized):");
            System.out.printf("  pos=(%.3f, %.3f), vel=(%.3f, %.3f)%n",
                observation[0], observation[1], observation[2], observation[3]);
            System.out.printf("  angle=(%.3f, %.3f), contacts=%d,%d%n",
                observation[4], observation[5],
                (int) observation[6], (int) observation[7]);
            System.out.println();

            int episodeCount = 0;
            int maxStepsPerEpisode = 1000;

            while (episodeCount < 3) {
                boolean done = false;
                int step = 0;
                double totalReward = 0;

                while (!done && step < maxStepsPerEpisode) {
                    int action = env.getActionSpace().sample();
                    StepResult<float[]> stepResult = env.step(action);

                    observation = stepResult.observation();
                    double reward = stepResult.reward();
                    boolean terminated = stepResult.terminated();
                    boolean truncated = stepResult.truncated();

                    totalReward += reward;
                    step++;
                    done = terminated || truncated;

                    if (step <= 10 || done) {
                        System.out.printf("Episode %d, Step %4d: action=%d, reward=%8.3f%n",
                            episodeCount + 1, step, action, reward);
                    }
                }

                System.out.println();
                System.out.println("-".repeat(60));
                System.out.println("Episode " + (episodeCount + 1) + " Summary:");
                System.out.println("  Steps: " + step);
                System.out.println("  Total reward: " + String.format("%.2f", totalReward));
                System.out.println("-".repeat(60));
                System.out.println();

                episodeCount++;

                if (episodeCount < 3) {
                    result = env.reset(-1, null);
                    observation = result.observation();
                }
            }

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 5 Complete!");
    }
}
