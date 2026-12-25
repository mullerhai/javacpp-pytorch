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
 * CartPole Example - Python Gymnasium Style.
 *
 * <p>
 * This example mirrors the Python Gymnasium API exactly:
 * <pre>{@code
 * import gymnasium as gym
 * env = gym.make("CartPole-v1")
 *
 * observation, info = env.reset(seed=42)
 * for _ in range(1000):
 *     action = env.action_space.sample()
 *     observation, reward, terminated, truncated, info = env.step(action)
 *
 *     if terminated or truncated:
 *         observation, info = env.reset()
 * env.close()
 * }</pre>
 */
public class CartPolePythonStyleExample {

    public static void main(String[] args) {
        System.out.println("=== CartPole - Python Gymnasium Style ===\n");
        System.out.println("This code mirrors the Python API exactly:\n");
        System.out.println("```python");
        System.out.println("import gymnasium as gym");
        System.out.println("env = gym.make('CartPole-v1')");
        System.out.println("observation, info = env.reset(seed=42)");
        System.out.println("for _ in range(1000):");
        System.out.println("    action = env.action_space.sample()");
        System.out.println("    observation, reward, terminated, truncated, info = env.step(action)");
        System.out.println("    if terminated or truncated:");
        System.out.println("        observation, info = env.reset()");
        System.out.println("env.close()");
        System.out.println("```\n");

        // Create environment
        CartPoleEnv env = new CartPoleEnv(null);

        try {
            // Reset environment with seed (like Python: env.reset(seed=42))
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Initial observation: [" + 
                observation[0] + ", " + observation[1] + ", " + 
                observation[2] + ", " + observation[3] + "]");
            System.out.println();

            int totalSteps = 0;
            int episodes = 0;

            // Main loop (like Python: for _ in range(1000))
            for (int i = 0; i < 1000; i++) {
                // Sample random action (like Python: action = env.action_space.sample())
                int action = env.getActionSpace().sample();

                // Take step (like Python: observation, reward, terminated, truncated, info = env.step(action))
                StepResult<float[]> stepResult = env.step(action);
                
                // Get results
                observation = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();

                totalSteps++;

                // Print every 100 steps
                if ((i + 1) % 100 == 0) {
                    System.out.printf("Step %d: obs=[%.3f, %.3f, %.3f, %.3f], reward=%.0f, terminated=%b, truncated=%b%n",
                        i + 1, observation[0], observation[1], observation[2], observation[3],
                        reward, terminated, truncated);
                }

                // Check termination (like Python: if terminated or truncated: observation, info = env.reset())
                if (terminated || truncated) {
                    episodes++;
                    System.out.printf("Episode %d ended at step %d (terminated=%b, truncated=%b)%n",
                        episodes, i + 1, terminated, truncated);

                    // Reset environment (like Python: observation, info = env.reset())
                    result = env.reset(-1, null);
                    observation = result.observation();
                }
            }

            System.out.println();
            System.out.println("=== Summary ===");
            System.out.println("Total steps: " + totalSteps);
            System.out.println("Episodes completed: " + episodes);
            System.out.println("Average steps per episode: " + (totalSteps / (double) episodes));

        } finally {
            // Close environment (like Python: env.close())
            env.close();
        }

        System.out.println("\n=== Example Complete ===");
    }
}
