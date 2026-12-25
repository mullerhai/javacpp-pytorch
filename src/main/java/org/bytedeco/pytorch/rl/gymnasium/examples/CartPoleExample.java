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

import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;

/**
 * Example: Basic CartPole Usage.
 *
 * <p>
 * Demonstrates the fundamental usage of the Gymnasium Java environment:
 * <ul>
 *   <li>Creating an environment</li>
 *   <li>Resetting the environment</li>
 *   <li>Taking steps</li>
 *   <li>Handling episode termination</li>
 * </ul>
 *
 * @see CartPoleEnv
 */
public class CartPoleExample {

    /**
     * Run a random agent on CartPole.
     *
     * @param args Command line arguments (unused)
     */
    public static void main(String[] args) {
        System.out.println("=== CartPole Basic Example ===\n");

        // Create the CartPole environment
        try (CartPoleEnv env = new CartPoleEnv(null)) {
            System.out.println("Observation space: " + env.getObservationSpace());
            System.out.println("Action space: " + env.getActionSpace());
            System.out.println("Render mode: " + env.getRenderMode());
            System.out.println();

            // Run a few episodes
            int numEpisodes = 5;
            int maxSteps = 500;

            for (int episode = 0; episode < numEpisodes; episode++) {
                System.out.println("--- Episode " + (episode + 1) + " ---");

                // Reset the environment
                ObsResult<float[]> result = env.reset(episode, null);
                float[] obs = result.observation();

                System.out.printf("Initial observation: [%.4f, %.4f, %.4f, %.4f]%n",
                    obs[0], obs[1], obs[2], obs[3]);

                // Run the episode
                double totalReward = 0;
                for (int step = 0; step < maxSteps; step++) {
                    // Random action (0 or 1)
                    int action = (int) (Math.random() * 2);

                    // Take a step
                    StepResult<float[]> stepResult = env.step(action);
                    totalReward += stepResult.reward();

                    // Check if episode ended
                    if (stepResult.terminated()) {
                        System.out.printf("Episode ended at step %d (terminated). Total reward: %.0f%n",
                            step + 1, totalReward);
                        break;
                    } else if (stepResult.truncated()) {
                        System.out.printf("Episode ended at step %d (truncated). Total reward: %.0f%n",
                            step + 1, totalReward);
                        break;
                    }

                    // Print every 100 steps
                    if ((step + 1) % 100 == 0) {
                        float[] currentObs = stepResult.observation();
                        System.out.printf("  Step %d: obs=[%.3f, %.3f, %.3f, %.3f], reward=%.1f, cum=%.1f%n",
                            step + 1, currentObs[0], currentObs[1], currentObs[2], currentObs[3],
                            stepResult.reward(), totalReward);
                    }
                }

                System.out.println();
            }
        }

        System.out.println("=== Example Complete ===");
    }
}
