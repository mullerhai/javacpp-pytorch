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

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.NormalizeObservationWrapper;

/**
 * Example 14: NormalizeObservation Wrapper
 *
 * Demonstrates using the NormalizeObservation wrapper to normalize
 * observations to have zero mean and unit variance.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * from gymnasium.wrappers import NormalizeObservation
 *
 * env = gym.make("Pendulum-v1")
 * env = NormalizeObservation(env)
 * obs, info = env.reset()
 * print("Normalized observation:", obs)
 * for _ in range(100):
 *     a = env.action_space.sample()
 *     obs, r, term, trunc, _ = env.step(a)
 * env.close()
 * ```
 */
public class Example14NormalizeObservation {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 14: NormalizeObservation Wrapper");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("NormalizeObservation Wrapper:");
        System.out.println("  - Maintains running mean and std of observations");
        System.out.println("  - Normalizes: (obs - mean) / std");
        System.out.println("  - Uses running estimate (not exact mean/std)");
        System.out.println();

        // Create base environment
        Env<float[], Integer> baseEnv = null;
        NormalizeObservationWrapper<Integer> env = null;

        try {
            // For demonstration, we'll use a simulated Box observation
            // In practice, this would be used with continuous control environments
            System.out.println("Demonstrating normalization concept...");
            System.out.println();

            // Simulate raw vs normalized observations
            System.out.println("Simulated Observation Normalization:");
            System.out.println("-".repeat(50));

            // Simulated raw observations (e.g., Pendulum state)
            double[] rawObs = {0.5, -1.2, 2.3, 0.1, -0.8};
            double[] runningMean = {0.3, -0.8, 1.5, 0.0, -0.5};
            double[] runningStd = {0.2, 0.4, 0.8, 0.15, 0.3};

            System.out.printf("%10s | %12s | %12s | %12s%n", "Element", "Raw", "Mean", "Normalized");
            System.out.println("-".repeat(50));

            for (int i = 0; i < rawObs.length; i++) {
                double normalized = (rawObs[i] - runningMean[i]) / runningStd[i];
                System.out.printf("%10d | %12.4f | %12.4f | %12.4f%n",
                    i, rawObs[i], runningMean[i], normalized);
            }

            System.out.println();
            System.out.println("Note: Normalization helps neural networks learn faster");
            System.out.println("by keeping input values in a reasonable range.");

            System.out.println();
            System.out.println("To use with actual environment:");
            System.out.println("  1. Create base environment");
            System.out.println("  2. Wrap with NormalizeObservationWrapper");
            System.out.println("  3. Use wrapped environment normally");
            System.out.println("  4. Observations will be automatically normalized");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 14 Complete!");
    }
}
