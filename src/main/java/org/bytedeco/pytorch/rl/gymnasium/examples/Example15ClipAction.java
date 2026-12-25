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

/**
 * Example 15: ClipAction Wrapper for Continuous Environments
 *
 * Demonstrates using the ClipAction wrapper to ensure actions
 * stay within the valid action space bounds.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * from gymnasium.wrappers import ClipAction
 * import numpy as np
 *
 * env = gym.make("Pendulum-v1", render_mode="human")
 * env = ClipAction(env)
 * obs, info = env.reset()
 * for _ in range(200):
 *     raw_action = np.array([10.0])  # Exceeds valid range [-2, 2]
 *     obs, r, term, trunc, _ = env.step(raw_action)
 * env.close()
 * ```
 */
public class Example15ClipAction {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 15: ClipAction Wrapper");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("ClipAction Wrapper:");
        System.out.println("  - Clips actions to action space bounds");
        System.out.println("  - For continuous envs: ensures |action| <= max");
        System.out.println("  - Prevents invalid actions from causing errors");
        System.out.println();

        // Simulate continuous action clipping
        System.out.println("Simulating ClipAction behavior:");
        System.out.println("-".repeat(50));

        // Simulated action space bounds (e.g., Pendulum: [-2, 2])
        float actionLow = -2.0f;
        float actionHigh = 2.0f;

        // Raw actions (some outside valid range)
        float[] rawActions = {0.5f, -1.2f, 10.0f, -5.0f, 2.5f, 1.0f};

        System.out.printf("Action space: [%.1f, %.1f]%n", actionLow, actionHigh);
        System.out.println();
        System.out.printf("%12s | %12s | %12s%n", "Raw Action", "Clipped", "Clipped To");
        System.out.println("-".repeat(40));

        for (float rawAction : rawActions) {
            float clipped = Math.max(actionLow, Math.min(actionHigh, rawAction));
            String clippedTo = "";
            if (rawAction < actionLow) {
                clippedTo = String.format("%.1f (low bound)", actionLow);
            } else if (rawAction > actionHigh) {
                clippedTo = String.format("%.1f (high bound)", actionHigh);
            } else {
                clippedTo = "unchanged";
            }
            System.out.printf("%12.2f | %12.2f | %s%n", rawAction, clipped, clippedTo);
        }

        System.out.println();
        System.out.println("Usage with actual environment:");
        System.out.println("  1. Create base environment");
        System.out.println("  2. Wrap with ClipActionWrapper");
        System.out.println("  3. Pass any action (even out-of-bounds)");
        System.out.println("  4. Wrapper clips automatically");

        System.out.println();
        System.out.println("Example 15 Complete!");
    }
}
