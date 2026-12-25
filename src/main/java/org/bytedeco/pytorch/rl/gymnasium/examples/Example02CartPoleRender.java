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
 * Example 2: CartPole with Human-Render Mode (Random Agent)
 *
 * Demonstrates creating an environment with human render mode for visualization.
 * Note: In Java, rendering is console-based (ANSI) since we don't have a graphics display.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("CartPole-v1", render_mode="human")
 * obs, info = env.reset(seed=42)
 * while True:
 *     action = env.action_space.sample()
 *     obs, reward, terminated, truncated, info = env.step(action)
 *     if terminated or truncated:
 *         break
 * env.close()
 * ```
 */
public class Example02CartPoleRender {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 2: CartPole - Render Mode (Console)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Note: In Java, we use console rendering (ANSI) since");
        System.out.println("there's no graphics display available.");
        System.out.println();

        // Create environment - note: Java version uses render_mode parameter differently
        // For now, we run without visual rendering
        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            // Reset environment with seed
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Render mode: " + env.getRenderMode());
            System.out.println();

            int episodeSteps = 0;
            int totalEpisodes = 0;

            // Run episode with console visualization
            while (true) {
                episodeSteps++;

                // Sample random action
                int action = env.getActionSpace().sample();

                // Take step
                StepResult<float[]> stepResult = env.step(action);

                // Get results
                observation = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();

                // Console render (ASCII visualization)
                renderCartPole(observation, episodeSteps);

                if (terminated || truncated) {
                    totalEpisodes++;
                    System.out.println("\n>>> Episode " + totalEpisodes + " finished!");
                    System.out.println("    Steps: " + episodeSteps);
                    System.out.println("    Final reward: " + reward);
                    System.out.println();

                    // For demo, only run 1 episode
                    break;
                }

                // Small delay for readability
                if (episodeSteps % 20 == 0) {
                    try {
                        Thread.sleep(50);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }
            }

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 2 Complete!");
    }

    /**
     * Simple ASCII visualization of CartPole state
     */
    private static void renderCartPole(float[] obs, int step) {
        float cartX = obs[0];
        float poleAngle = obs[2];

        // Clamp values for display
        cartX = Math.max(-2.4f, Math.min(2.4f, cartX));
        poleAngle = Math.max(-0.21f, Math.min(0.21f, poleAngle));

        int cartPos = (int) ((cartX + 2.4) / 4.8 * 40) + 40;

        StringBuilder sb = new StringBuilder();
        sb.append(String.format("Step %3d: ", step));

        // Track
        for (int i = 0; i < 80; i++) {
            if (i == 40) sb.append("|");
            else if (i == cartPos) sb.append("█");
            else if (i == 40 + (int)(poleAngle * 20)) sb.append("|");
            else sb.append("-");
        }

        System.out.println(sb.toString());
    }
}
