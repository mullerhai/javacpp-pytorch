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

import java.util.Map;

import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.RecordEpisodeStatisticsWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.TimeLimitWrapper;
import org.bytedeco.pytorch.rl.gymnasium.wrappers.Wrappers;

/**
 * Example: Using Wrappers.
 *
 * <p>
 * Demonstrates how to use various wrappers to modify environment behavior:
 * <ul>
 *   <li>TimeLimitWrapper - Limit episode length</li>
 *   <li>RecordEpisodeStatisticsWrapper - Track episode rewards</li>
 *   <li>Wrappers utility class - Compose multiple wrappers</li>
 * </ul>
 *
 * @see Wrappers
 */
public class WrapperExample {

    /**
     * Demonstrate wrapper usage.
     *
     * @param args Command line arguments (unused)
     */
    public static void main(String[] args) {
        System.out.println("=== Wrapper Example ===\n");

        // Test TimeLimitWrapper
        System.out.println("--- Testing TimeLimitWrapper ---");
        testTimeLimitWrapper();

        // Test RecordEpisodeStatisticsWrapper
        System.out.println("\n--- Testing RecordEpisodeStatisticsWrapper ---");
        testRecordEpisodeStatisticsWrapper();

        // Test Wrappers utility class
        System.out.println("\n--- Testing Wrappers utility ---");
        testWrappersUtility();

        System.out.println("\n=== Example Complete ===");
    }

    /**
     * Test TimeLimitWrapper.
     */
    private static void testTimeLimitWrapper() {
        try (CartPoleEnv env = new CartPoleEnv(null)) {
            // Wrap with time limit of 50 steps
            TimeLimitWrapper<float[], Integer> wrapped = new TimeLimitWrapper<>(env, 50);

            ObsResult<float[]> result = wrapped.reset(0, null);
            System.out.println("Time limit: 50 steps");

            int steps = 0;
            boolean truncated = false;
            while (!truncated) {
                int action = (int) (Math.random() * 2);
                StepResult<float[]> sr = wrapped.step(action);
                steps++;
                truncated = sr.truncated();
            }

            System.out.println("Episode ended after " + steps + " steps (truncated)");
        }
    }

    /**
     * Test RecordEpisodeStatisticsWrapper.
     */
    private static void testRecordEpisodeStatisticsWrapper() {
        try (CartPoleEnv env = new CartPoleEnv(null)) {
            RecordEpisodeStatisticsWrapper<float[], Integer> wrapped = 
                new RecordEpisodeStatisticsWrapper<>(env);

            System.out.println("Running 10 episodes...");

            for (int episodeNum = 0; episodeNum < 10; episodeNum++) {
                ObsResult<float[]> result = wrapped.reset(episodeNum, null);

                while (true) {
                    int action = (int) (Math.random() * 2);
                    StepResult<float[]> sr = wrapped.step(action);

                    if (sr.done()) {
                        // Access episode stats from info
                        Map<String, Object> info = sr.info();

                        if (info.containsKey("episode")) {
                            @SuppressWarnings("unchecked")
                            Map<String, Object> episodeInfo = (Map<String, Object>) info.get("episode");
                            double reward = (double) episodeInfo.get("r");
                            int length = ((Number) episodeInfo.get("l")).intValue();
                            System.out.printf("Episode %d: reward=%.0f, length=%d%n",
                                episodeNum + 1, reward, length);
                        }
                        break;
                    }
                }
            }

            System.out.printf("Total episodes completed: %d%n", wrapped.getEpisodesCompleted());
            System.out.printf("Average reward: %.2f%n", wrapped.getAverageReward());
        }
    }

    /**
     * Test Wrappers utility class.
     */
    private static void testWrappersUtility() {
        try (CartPoleEnv env = new CartPoleEnv(null)) {
            // Compose multiple wrappers using the utility class
            var wrapped = Wrappers.timeLimit(
                Wrappers.recordEpisodeStatistics(env),
                100
            );

            ObsResult<float[]> result = wrapped.reset(0, null);
            System.out.println("Created composed wrapper: TimeLimit + RecordEpisodeStatistics");
            System.out.println("Time limit: 100 steps");

            int steps = 0;
            while (steps < 100) {
                int action = (int) (Math.random() * 2);
                StepResult<float[]> sr = wrapped.step(action);
                steps++;

                if (sr.done()) {
                    System.out.println("Episode ended at step " + steps);
                    break;
                }
            }
        }
    }
}
