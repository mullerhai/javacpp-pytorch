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
 * Example 1: CartPole Environment Initialization and Random Interaction (Beginner)
 *
 * This is the simplest example demonstrating basic Gymnasium environment interaction.
 * Creates a CartPole environment, resets it with a seed, and performs random actions.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("CartPole-v1")
 * obs, info = env.reset(seed=42)
 * total_reward = 0
 * for _ in range(200):
 *     action = env.action_space.sample()
 *     obs, reward, terminated, truncated, info = env.step(action)
 *     total_reward += reward
 *     if terminated or truncated:
 *         break
 * env.close()
 * print(f"Total reward: {total_reward}")
 * ```
 */
public class Example01CartPoleBasic {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 1: CartPole - Basic Random Interaction");
        System.out.println("=".repeat(60));
        System.out.println();

        // Create environment using Gymnasium factory
        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            // Reset environment with seed (equivalent to Python: env.reset(seed=42))
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial observation: ["
                + observation[0] + ", "
                + observation[1] + ", "
                + observation[2] + ", "
                + observation[3] + "]");
            System.out.println();

            double totalReward = 0;
            int maxSteps = 200;

            // Main interaction loop (equivalent to Python: for _ in range(200))
            for (int step = 0; step < maxSteps; step++) {
                // Sample random action (equivalent to Python: action = env.action_space.sample())
                int action = env.getActionSpace().sample();

                // Take step (equivalent to Python: env.step(action))
                StepResult<float[]> stepResult = env.step(action);

                // Get results
                observation = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();

                totalReward += reward;

                if (terminated || truncated) {
                    System.out.println("Episode ended at step " + (step + 1)
                        + " (terminated=" + terminated + ", truncated=" + truncated + ")");
                    break;
                }
            }

            System.out.println();
            System.out.println("-".repeat(60));
            System.out.println("Summary:");
            System.out.println("  Total reward: " + totalReward);
            System.out.println("-".repeat(60));

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 1 Complete!");
    }
}
