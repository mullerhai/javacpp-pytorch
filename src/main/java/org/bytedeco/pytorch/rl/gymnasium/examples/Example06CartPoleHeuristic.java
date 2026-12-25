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
 * Example 6: CartPole Simple Rule Agent (Heuristic Policy)
 *
 * Rule: If pole is leaning left, move left; if leaning right, move right.
 * This is a simple non-learning heuristic policy.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("CartPole-v1", render_mode="human")
 * obs, info = env.reset(seed=42)
 * while True:
 *     cart_pos, cart_v, pole_angle, pole_v = obs
 *     action = 0 if pole_angle < 0 else 1
 *     obs, reward, terminated, truncated, info = env.step(action)
 *     if terminated or truncated:
 *         break
 * env.close()
 * ```
 */
public class Example06CartPoleHeuristic {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 6: CartPole - Simple Rule Agent");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Heuristic Strategy:");
        System.out.println("  - If pole_angle < 0 (leaning left), action = 0 (push left)");
        System.out.println("  - If pole_angle >= 0 (leaning right), action = 1 (push right)");
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("CartPole-v1")) {
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial observation: [x, x_dot, theta, theta_dot]");
            System.out.printf("  [%.4f, %.4f, %.4f, %.4f]%n",
                observation[0], observation[1], observation[2], observation[3]);
            System.out.println();

            int episodeCount = 0;
            int maxEpisodes = 5;

            while (episodeCount < maxEpisodes) {
                int step = 0;
                boolean done = false;

                while (!done) {
                    float cartPos = observation[0];
                    float cartVel = observation[1];
                    float poleAngle = observation[2];
                    float poleVel = observation[3];

                    int action = (poleAngle < 0) ? 0 : 1;

                    StepResult<float[]> stepResult = env.step(action);
                    observation = stepResult.observation();
                    boolean terminated = stepResult.terminated();
                    boolean truncated = stepResult.truncated();
                    done = terminated || truncated;

                    step++;

                    if (step <= 5 || done) {
                        System.out.printf("Step %3d: angle=%.4f, action=%d%n",
                            step, poleAngle, action);
                    }
                }

                System.out.println();
                System.out.println("-".repeat(60));
                System.out.println("Episode " + (episodeCount + 1) + " ended after " + step + " steps");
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
        System.out.println("Example 6 Complete!");
    }
}
