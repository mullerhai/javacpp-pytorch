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
import org.bytedeco.pytorch.rl.gymnasium.spaces.Box;
import org.bytedeco.pytorch.rl.gymnasium.spaces.Discrete;

/**
 * Example 9: Environment Space Inspection
 *
 * Explore the observation and action spaces of different environments.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * env = gym.make("LunarLander-v2")
 * print("Action space:", env.action_space)
 * print("Action count:", env.action_space.n)
 * print("Observation space:", env.observation_space)
 * print("Observation shape:", env.observation_space.shape)
 * obs, info = env.reset()
 * print("Initial observation:", obs)
 * env.close()
 * ```
 */
public class Example09SpaceInspection {

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 9: Environment Space Inspection");
        System.out.println("=".repeat(60));
        System.out.println();

        String[] envIds = {"CartPole-v1", "MountainCar-v0", "Pendulum-v1", "LunarLander-v2"};

        for (String envId : envIds) {
            System.out.println("-".repeat(60));
            System.out.println("Environment: " + envId);
            System.out.println("-".repeat(60));

            try (Env<?, ?> env = Gymnasium.make(envId)) {
                var obsSpace = env.getObservationSpace();
                var actSpace = env.getActionSpace();

                System.out.println("Observation Space: " + obsSpace.getClass().getSimpleName());
                System.out.println("  " + obsSpace);

                System.out.println("Action Space: " + actSpace.getClass().getSimpleName());
                System.out.println("  " + actSpace);

                if (actSpace instanceof Discrete discrete) {
                    System.out.println("  Number of actions: " + discrete.getN());
                }

                if (obsSpace instanceof Box obsBox) {
                    long[] shape = obsBox.getShape();
                    StringBuilder shapeStr = new StringBuilder("[");
                    for (int i = 0; i < shape.length; i++) {
                        if (i > 0) shapeStr.append(", ");
                        shapeStr.append(shape[i]);
                    }
                    shapeStr.append("]");
                    System.out.println("  Shape: " + shapeStr);
                    float[] low = obsBox.getLow();
                    float[] high = obsBox.getHigh();
                    if (low != null && high != null && low.length > 0) {
                        StringBuilder lowStr = new StringBuilder("[");
                        for (int i = 0; i < low.length; i++) {
                            if (i > 0) lowStr.append(", ");
                            lowStr.append(String.format("%.2f", low[i]));
                        }
                        lowStr.append("]");
                        System.out.println("  Low: " + lowStr);

                        StringBuilder highStr = new StringBuilder("[");
                        for (int i = 0; i < high.length; i++) {
                            if (i > 0) highStr.append(", ");
                            highStr.append(String.format("%.2f", high[i]));
                        }
                        highStr.append("]");
                        System.out.println("  High: " + highStr);
                    }
                }

                ObsResult<?> result = env.reset(42, null);
                Object obs = result.observation();
                System.out.println("Sample observation: " + obs);

                if (obs instanceof float[] arr) {
                    System.out.print("  Values: [");
                    for (int i = 0; i < Math.min(arr.length, 8); i++) {
                        System.out.printf("%.4f%s", arr[i], i < arr.length - 1 ? ", " : "");
                    }
                    if (arr.length > 8) System.out.print(", ...");
                    System.out.println("]");
                }

            } catch (Exception e) {
                System.err.println("Error with " + envId + ": " + e.getMessage());
            }

            System.out.println();
        }

        System.out.println("=".repeat(60));
        System.out.println("Example 9 Complete!");
        System.out.println("=".repeat(60));
    }
}
