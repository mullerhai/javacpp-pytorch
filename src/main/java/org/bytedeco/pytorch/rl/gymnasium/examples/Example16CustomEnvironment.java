/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file or compliance with the License.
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

import org.bytedeco.pytorch.rl.gymnasium.core.*;
import org.bytedeco.pytorch.rl.gymnasium.spaces.*;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.Options;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Space;

import java.util.Map;
import java.util.Random;

/**
 * Example 16: Custom Gymnasium Environment (1D Moving Agent)
 *
 * Demonstrates creating a custom Gymnasium environment by implementing
 * the Env interface. The agent moves left/right on a line.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * from gymnasium import spaces
 * import numpy as np
 *
 * class OneDimEnv(gym.Env):
 *     metadata = {"render_modes": ["human", "rgb_array"]}
 *     def __init__(self, render_mode=None):
 *         super().__init__()
 *         self.action_space = spaces.Discrete(2)  # 0=left, 1=right
 *         self.observation_space = spaces.Box(low=0, high=10, shape=(1,), dtype=np.float32)
 *         self.render_mode = render_mode
 *         self.pos = 0.0
 *     def reset(self, seed=None, options=None):
 *         super().reset(seed=seed)
 *         self.pos = 0.0
 *         return np.array([self.pos], dtype=np.float32), {}
 *     def step(self, action):
 *         if action == 1:
 *             self.pos += 1
 *         else:
 *             self.pos -= 1
 *         self.pos = np.clip(self.pos, 0, 10)
 *         reward = 1.0 if self.pos >= 10 else -0.01
 *         terminated = self.pos >= 10
 *         truncated = False
 *         return np.array([self.pos], dtype=np.float32), reward, terminated, truncated, {}
 *     def render(self): pass
 *     def close(self): pass
 * ```
 */
public class Example16CustomEnvironment {

    /**
     * Custom 1D Environment: Agent moves on a line [0, 10]
     * Goal: Reach position 10
     */
    public static class OneDimEnv implements Env<float[], Integer> {

        private final String renderMode;
        private final Discrete actionSpace;
        private final Box observationSpace;
        private final Random random;
        private float pos;
        private int maxSteps;
        private int currentStep;

        public OneDimEnv(String renderMode) {
            this.renderMode = renderMode;
            this.actionSpace = new Discrete(2); // 0=left, 1=right
            this.observationSpace = new Box(0.0f, 10.0f, new long[]{1});
            this.random = new Random();
            this.pos = 0.0f;
            this.maxSteps = 1000;
            this.currentStep = 0;
        }

        @Override
        public StepResult<float[]> step(Integer action) {
            currentStep++;

            // Update position based on action
            if (action == 1) {
                pos += 1; // Move right
            } else {
                pos -= 1; // Move left
            }

            // Clip position to valid range
            pos = Math.max(0, Math.min(10, pos));

            // Calculate reward
            double reward = pos >= 10 ? 1.0 : -0.01;

            // Check termination
            boolean terminated = pos >= 10;
            boolean truncated = currentStep >= maxSteps;

            // Observation
            float[] obs = new float[]{pos};

            return new StepResult<>(obs, reward, terminated, truncated, Map.of());
        }

        @Override
        public ObsResult<float[]> reset(int seed, Options options) {
            if (seed >= 0) {
                random.setSeed(seed);
            }
            pos = 0.0f;
            currentStep = 0;
            return new ObsResult<>(new float[]{pos}, Map.of());
        }

        @Override
        public Object render() {
            if (renderMode == null) {
                return null;
            }
            // Simple console visualization
            StringBuilder sb = new StringBuilder();
            int barPos = (int) (pos / 10.0 * 40);
            for (int i = 0; i < 42; i++) {
                if (i == 0) sb.append("|");
                else if (i == barPos) sb.append("A");
                else if (i == 40) sb.append("|");
                else if (i == 39) sb.append("G"); // Goal
                else sb.append("-");
            }
            sb.append(String.format(" Pos: %.1f", pos));
            System.out.println(sb.toString());
            return null;
        }

        @Override
        public void close() {
            // Clean up resources if needed
        }

        @Override
        public Space<float[]> getObservationSpace() {
            return observationSpace;
        }

        @Override
        public Space<Integer> getActionSpace() {
            return actionSpace;
        }

        @Override
        public String getRenderMode() {
            return renderMode;
        }
    }

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 16: Custom Gymnasium Environment");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Custom 1D Environment:");
        System.out.println("  - Agent moves on a 1D line [0, 10]");
        System.out.println("  - Actions: 0=left, 1=right");
        System.out.println("  - Goal: Reach position 10");
        System.out.println("  - Reward: +1 at goal, -0.01 otherwise");
        System.out.println();

        try (OneDimEnv env = new OneDimEnv("human")) {
            // Reset environment
            ObsResult<float[]> result = env.reset(42, null);
            float[] observation = result.observation();

            System.out.println("Running episode with random policy...");
            System.out.println("Legend: A=Agent, G=Goal, -=Track");
            System.out.println("-".repeat(50));

            int steps = 0;
            double totalReward = 0;

            while (steps < 100) {
                steps++;

                // Random action
                int action = env.getActionSpace().sample();

                // Take step
                StepResult<float[]> stepResult = env.step(action);
                observation = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();

                totalReward += reward;

                // Render
                env.render();

                if (terminated || truncated) {
                    System.out.println("-".repeat(50));
                    System.out.printf("Episode ended: steps=%d, reward=%.2f%n", steps, totalReward);
                    System.out.printf("Final position: %.1f%n", observation[0]);
                    break;
                }
            }

            System.out.println();
            System.out.println("Custom Environment Benefits:");
            System.out.println("  - Full control over dynamics");
            System.out.println("  - Can model any problem domain");
            System.out.println("  - Easy to debug and test");
            System.out.println("  - Integrates with all Gymnasium tools");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 16 Complete!");
    }
}
