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
import java.util.function.Supplier;

import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.AsyncVectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.AutoresetMode;
import org.bytedeco.pytorch.rl.gymnasium.vector.SyncVectorEnv;
import org.bytedeco.pytorch.rl.gymnasium.vector.VectorStepResult;

/**
 * Example: Vectorized Environments.
 *
 * <p>
 * Demonstrates running multiple environments in parallel for
 * efficient experience collection.
 *
 * @see SyncVectorEnv
 * @see AsyncVectorEnv
 */
public class VectorEnvExample {

    /**
     * Run vectorized CartPole environments.
     *
     * @param args Command line arguments
     */
    @SuppressWarnings("rawtypes")
    public static void main(String[] args) {
        System.out.println("=== Vectorized Environments Example ===\n");

        int numEnvs = 4;
        int numEpisodes = 3;
        int maxSteps = 200;

        // Test SyncVectorEnv
        System.out.println("--- Testing SyncVectorEnv ---");
        testSyncVectorEnv(numEnvs, numEpisodes, maxSteps);

        // Test AsyncVectorEnv
        System.out.println("\n--- Testing AsyncVectorEnv ---");
        testAsyncVectorEnv(numEnvs, numEpisodes, maxSteps);

        System.out.println("\n=== Example Complete ===");
    }

    /**
     * Test synchronous vectorized environments.
     */
    @SuppressWarnings("unchecked")
    private static void testSyncVectorEnv(int numEnvs, int numEpisodes, int maxSteps) {
        // Create environment factories
        Supplier<Env<float[], Integer>>[] factories = new Supplier[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            factories[i] = () -> new CartPoleEnv(null);
        }

        // Create vectorized environment
        try (SyncVectorEnv<float[], Integer> vecEnv =
             new SyncVectorEnv<>(factories, AutoresetMode.DISABLED)) {

            System.out.println("Number of parallel environments: " + vecEnv.getNumEnvs());
            System.out.println("Single action space: " + vecEnv.getSingleActionSpace());

            // Run episodes
            for (int episode = 0; episode < numEpisodes; episode++) {
                System.out.println("\n--- Episode " + (episode + 1) + " ---");

                // Reset all environments
                Object[] observations = vecEnv.reset(episode, null);
                System.out.printf("Initial observations: %d environments%n", observations.length);

                // Run steps
                for (int step = 0; step < maxSteps; step++) {
                    // Generate random actions for each environment
                    Integer[] actions = new Integer[numEnvs];
                    for (int i = 0; i < numEnvs; i++) {
                        actions[i] = (int) (Math.random() * 2);
                    }

                    // Step all environments
                    VectorStepResult<float[]> result = vecEnv.step(actions);

                    // Check if any environment is done
                    if (result.anyTerminated() || result.anyTruncated()) {
                        int doneCount = 0;
                        for (int i = 0; i < numEnvs; i++) {
                            if (result.terminations()[i] || result.truncations()[i]) {
                                doneCount++;
                            }
                        }
                        if (doneCount == numEnvs) {
                            System.out.printf("All environments terminated at step %d%n", step + 1);
                            break;
                        }
                    }
                }
            }
        } catch (Exception e) {
            System.err.println("Error in SyncVectorEnv: " + e.getMessage());
            e.printStackTrace();
        }
    }

    /**
     * Test asynchronous vectorized environments.
     */
    @SuppressWarnings("unchecked")
    private static void testAsyncVectorEnv(int numEnvs, int numEpisodes, int maxSteps) {
        // Create environment factories
        Supplier<Env<float[], Integer>>[] factories = new Supplier[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            factories[i] = () -> new CartPoleEnv(null);
        }

        // Create vectorized environment
        try (AsyncVectorEnv<float[], Integer> vecEnv =
             new AsyncVectorEnv<>(factories, 2, AutoresetMode.NEXT_STEP)) {

            System.out.println("Number of parallel environments: " + vecEnv.getNumEnvs());
            System.out.println("Autoreset enabled");

            // Run a few steps to test parallel execution
            for (int episode = 0; episode < numEpisodes; episode++) {
                System.out.println("\n--- Episode " + (episode + 1) + " ---");

                // Reset all environments
                Object[] obs = vecEnv.reset(episode, null);

                // Run steps
                for (int step = 0; step < maxSteps; step++) {
                    // Generate random actions
                    Integer[] actions = new Integer[numEnvs];
                    for (int i = 0; i < numEnvs; i++) {
                        actions[i] = (int) (Math.random() * 2);
                    }

                    // Step all environments
                    VectorStepResult<float[]> result = vecEnv.step(actions);

                    // Check termination
                    if (result.anyTerminated() || result.anyTruncated()) {
                        int doneCount = 0;
                        for (int i = 0; i < numEnvs; i++) {
                            if (result.terminations()[i] || result.truncations()[i]) {
                                doneCount++;
                            }
                        }
                        if (doneCount == numEnvs) {
                            System.out.printf("All environments terminated at step %d%n", step + 1);
                            break;
                        }
                    }
                }
            }
        } catch (Exception e) {
            System.err.println("Error in AsyncVectorEnv: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
