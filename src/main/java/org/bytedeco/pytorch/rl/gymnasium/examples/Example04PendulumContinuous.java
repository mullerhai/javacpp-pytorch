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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

/**
 * Example 4: Pendulum-v1 Continuous Action Space (Continuous Control Introduction)
 *
 * Pendulum-v1 is a classic continuous control problem where the agent must
 * apply torque to swing a pendulum upright and balance it.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * import numpy as np
 * env = gym.make("Pendulum-v1", render_mode="human")
 * obs, info = env.reset(seed=42)
 * for _ in range(200):
 *     action = env.action_space.sample()  # Continuous value [-2, 2]
 *     obs, reward, terminated, truncated, info = env.step(action)
 * env.close()
 * ```
 */
public class Example04PendulumContinuous {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 4: Pendulum-v1 - Continuous Action Space");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Continuous Action Space Concept:");
        System.out.println("  - Discrete: Select from finite set {0, 1, 2, ...}");
        System.out.println("  - Continuous: Select real-valued vector in range [-2, 2]");
        System.out.println();

        try (Env<float[], float[]> env = Gymnasium.<float[], float[]>make("Pendulum-v1")) {
            System.out.println("Observation space: " + env.getObservationSpace());
            System.out.println("Action space: " + env.getActionSpace());
            System.out.println();

            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial observation:");
            System.out.println("  cos(theta)=" + observation[0]);
            System.out.println("  sin(theta)=" + observation[1]);
            System.out.println("  theta_dot=" + observation[2]);
            System.out.println();

            int maxSteps = 200;
            double totalReward = 0;

            System.out.println("Running episode with random actions:");
            for (int step = 0; step < maxSteps; step++) {
                Space<float[]> actionSpace = env.getActionSpace();
                float[] action = ((Box) actionSpace).sample();

                StepResult<float[]> stepResult = env.step(action);
                observation = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();

                totalReward += reward;

                if (step < 10 || terminated || truncated) {
                    System.out.printf("Step %3d: action=%.3f, reward=%.3f%n",
                        step, action[0], reward);
                }

                if (terminated || truncated) {
                    System.out.println("Episode ended.");
                    break;
                }
            }

            System.out.println();
            System.out.println("-".repeat(60));
            System.out.println("Summary:");
            System.out.println("  Total reward: " + String.format("%.2f", totalReward));
            System.out.println("-".repeat(60));

        } catch (Exception e) {
            System.err.println("Error running example: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 4 Complete!");
    }
}
