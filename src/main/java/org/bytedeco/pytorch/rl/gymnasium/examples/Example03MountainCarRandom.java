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
 * Example 3: MountainCar-v0 Random Agent (Discrete Actions, Sparse Reward)
 *
 * MountainCar is a challenging environment with sparse rewards.
 * The goal is to drive a car up a hill, but the car is underpowered.
 * This requires building momentum by going back and forth.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("MountainCar-v0", render_mode="human")
 * obs, info = env.reset(seed=42)
 * for _ in range(200):
 *     action = env.action_space.sample()
 *     obs, reward, terminated, truncated, info = env.step(action)
 *     if terminated:
 *         break
 * env.close()
 * ```
 */
public class Example03MountainCarRandom {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 3: MountainCar - Random Agent (Sparse Reward)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("MountainCar Challenge:");
        System.out.println("  - Goal: Drive the car to reach the flag on the hill");
        System.out.println("  - Difficulty: Car is underpowered, needs momentum");
        System.out.println("  - Reward: Sparse (only +1 at goal)");
        System.out.println("  - Actions: 0=push left, 1=no push, 2=push right");
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.make("MountainCar-v0")) {
            // Reset environment
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial state:");
            System.out.println("  Position: " + observation[0]);
            System.out.println("  Velocity: " + observation[1]);
            System.out.println();

            int maxSteps = 200;
            boolean reachedGoal = false;

            for (int step = 0; step < maxSteps; step++) {
                // Sample random action (0=left, 1=nothing, 2=right)
                int action = env.getActionSpace().sample();

                // Take step
                StepResult<float[]> stepResult = env.step(action);

                // Get results
                observation = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();

                // Print state every 50 steps
                if (step % 50 == 0 || terminated) {
                    System.out.printf("Step %3d: pos=%.3f, vel=%.3f, action=%d, reward=%.1f%n",
                        step, observation[0], observation[1], action, reward);
                }

                if (terminated) {
                    reachedGoal = true;
                    System.out.println();
                    System.out.println(">>> SUCCESS! Goal reached at step " + step + "!");
                    break;
                }
            }

            if (!reachedGoal) {
                System.out.println();
                System.out.println(">>> FAILED to reach goal in " + maxSteps + " steps");
                System.out.println("  Final position: " + observation[0] + " (goal: 0.5)");
            }

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 3 Complete!");
    }
}
