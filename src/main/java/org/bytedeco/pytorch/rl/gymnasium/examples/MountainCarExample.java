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
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.MountainCarEnv;

/**
 * Example: MountainCar Environment.
 *
 * <p>
 * Demonstrates the MountainCar environment which requires learning
 * to build momentum to reach the goal.
 *
 * @see MountainCarEnv
 */
public class MountainCarExample {

    /**
     * Run a random agent on MountainCar.
     *
     * @param args Command line arguments (unused)
     */
    public static void main(String[] args) {
        System.out.println("=== MountainCar Basic Example ===\n");

        // Create the MountainCar environment
        try (MountainCarEnv env = new MountainCarEnv(null)) {
            System.out.println("Observation space: " + env.getObservationSpace());
            System.out.println("Action space: " + env.getActionSpace());
            System.out.println("Action meanings: 0=left, 1=noop, 2=right");
            System.out.println();

            // Run a few episodes
            int numEpisodes = 3;
            int maxSteps = 200;

            for (int episode = 0; episode < numEpisodes; episode++) {
                System.out.println("--- Episode " + (episode + 1) + " ---");

                // Reset the environment
                ObsResult<float[]> result = env.reset(episode, null);
                float[] obs = result.observation();

                System.out.printf("Initial position: %.4f, velocity: %.4f%n",
                    obs[0], obs[1]);

                // Run the episode
                double totalReward = 0;
                int goalReached = 0;

                for (int step = 0; step < maxSteps; step++) {
                    // Random action (0, 1, or 2)
                    int action = (int) (Math.random() * 3);

                    // Take a step
                    StepResult<float[]> stepResult = env.step(action);
                    totalReward += stepResult.reward();

                    float[] currentObs = stepResult.observation();

                    // Check if episode ended
                    if (stepResult.terminated()) {
                        goalReached = 1;
                        System.out.printf("GOAL REACHED! Steps: %d, Total reward: %.0f%n",
                            step + 1, totalReward);
                        break;
                    } else if (stepResult.truncated()) {
                        System.out.printf("Episode ended at step %d (max steps). Total reward: %.0f%n",
                            step + 1, totalReward);
                        System.out.printf("Final position: %.4f (goal at 0.5)%n", currentObs[0]);
                        break;
                    }

                    // Print every 50 steps
                    if ((step + 1) % 50 == 0) {
                        System.out.printf("  Step %d: pos=%.3f, vel=%.3f, reward=%.0f, cum=%.0f%n",
                            step + 1, currentObs[0], currentObs[1],
                            stepResult.reward(), totalReward);
                    }
                }

                System.out.println();
            }
        }

        System.out.println("=== Example Complete ===");
    }
}
