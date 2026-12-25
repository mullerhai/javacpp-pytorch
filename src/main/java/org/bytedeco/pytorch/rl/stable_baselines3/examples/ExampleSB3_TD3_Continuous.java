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
package org.bytedeco.pytorch.rl.stable_baselines3.examples;

import java.util.*;

import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.PendulumEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.td3.TD3;
import org.bytedeco.pytorch.rl.stable_baselines3.utils.VecEnvFactory;

/**
 * Example: TD3 on Pendulum (Continuous Control).
 */
public class ExampleSB3_TD3_Continuous {

    public static void main(String[] args) {
        System.out.println("=== Stable-Baselines3 Java - Pendulum with TD3 ===");

        try (VecEnv env = VecEnvFactory.fromContinuousEnv(new PendulumEnv(null))) {
            System.out.println("Creating TD3 model...");
            TD3 model = TD3.create("MlpPolicy", env);

            System.out.println("Training for 100,000 timesteps...");
            long startTime = System.currentTimeMillis();

            model.learn(100_000, null, 1, true);

            long trainTime = System.currentTimeMillis() - startTime;
            System.out.println("Training completed in " + (trainTime / 1000) + " seconds");

            // Evaluate
            System.out.println("Evaluating...");
            float meanReward = evaluate(model, env, 10);
            System.out.println("Mean reward: " + meanReward);

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }

    public static float evaluate(TD3 model, VecEnv env, int nEpisodes) {
        List<Float> rewards = new ArrayList<>();

        for (int episode = 0; episode < nEpisodes; episode++) {
            float totalReward = 0;
            boolean done = false;

            Tensor[] obsArr = env.reset();
            Tensor obs = obsArr[0];

            int step = 0;
            while (!done && step < 200) {
                Prediction pred = model.predict(obs, true);
                Tensor action = pred.action();

                StepResult<Tensor>[] stepResults = env.step(new Tensor[]{action});
                StepResult<Tensor> stepResult = stepResults[0];
                obs = stepResult.observation();
                totalReward += stepResult.reward();
                done = stepResult.terminated() || stepResult.truncated();
                step++;
            }

            rewards.add(totalReward);
        }

        float total = 0;
        for (float r : rewards) total += r;
        return rewards.isEmpty() ? 0 : total / rewards.size();
    }
}
