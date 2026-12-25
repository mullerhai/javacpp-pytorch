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
 * Example 7: MountainCar Hand-Crafted Heuristic Policy (Accelerate to overcome slope)
 *
 * Rule: If velocity is positive (going right), continue pushing right.
 *       If velocity is negative (going left), push right to build momentum.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("MountainCar-v0", render_mode="human")
 * obs, info = env.reset(seed=42)
 * while True:
 *     pos, vel = obs
 *     action = 2 if vel > 0 else 0  # Go right if moving right, else accelerate left
 *     obs, reward, terminated, truncated, info = env.step(action)
 *     if terminated:
 *         break
 * env.close()
 * ```
 */
public class Example07MountainCarHeuristic {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 7: MountainCar - Heuristic Policy");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Heuristic Strategy:");
        System.out.println("  - Mountain car is underpowered, needs momentum");
        System.out.println("  - Action 2 = push right (accelerate)");
        System.out.println("  - Action 0 = push left (decelerate/accelerate left)");
        System.out.println("  - Strategy: Push right to build momentum and reach the flag");
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("MountainCar-v0")) {
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial state:");
            System.out.printf("  Position: %.4f (goal: 0.5)%n", observation[0]);
            System.out.printf("  Velocity: %.4f%n", observation[1]);
            System.out.println();

            int episodeCount = 0;
            int maxEpisodes = 5;

            while (episodeCount < maxEpisodes) {
                int step = 0;
                boolean done = false;
                boolean reachedGoal = false;

                while (!done) {
                    float pos = observation[0];
                    float vel = observation[1];

                    int action = (vel > 0) ? 2 : 0;

                    StepResult<float[]> stepResult = env.step(action);
                    observation = stepResult.observation();
                    boolean terminated = stepResult.terminated();
                    boolean truncated = stepResult.truncated();
                    done = terminated || truncated;
                    reachedGoal = terminated;

                    step++;

                    if (step <= 20 || done) {
                        System.out.printf("Step %3d: pos=%.4f, vel=%.4f, action=%d%n",
                            step, pos, vel, action);
                    }
                }

                System.out.println();
                System.out.println("-".repeat(60));
                System.out.println("Episode " + (episodeCount + 1) + ":");
                System.out.println("  Steps: " + step);
                System.out.println("  Reached goal: " + (reachedGoal ? "YES!" : "NO"));
                System.out.println("-".repeat(60));
                System.out.println();

                episodeCount++;

                if (episodeCount < maxEpisodes) {
                    result = env.reset(-1, null);
                    observation = result.observation();
                }
            }

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 7 Complete!");
    }
}
