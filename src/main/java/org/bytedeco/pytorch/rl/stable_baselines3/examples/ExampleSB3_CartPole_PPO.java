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
import org.bytedeco.pytorch.rl.gymnasium.envs.classic_control.CartPoleEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.common.Prediction;
import org.bytedeco.pytorch.rl.stable_baselines3.common.*;
import org.bytedeco.pytorch.rl.stable_baselines3.ppo.PPO;
import org.bytedeco.pytorch.rl.stable_baselines3.common.vec_env.VecEnv;
import org.bytedeco.pytorch.rl.stable_baselines3.utils.VecEnvFactory;

/**
 * Example: PPO on CartPole.
 *
 * <p>
 * This example demonstrates how to train a PPO agent on the CartPole environment.
 */
public class ExampleSB3_CartPole_PPO {

    public static void main(String[] args) {
        System.out.println("=== Stable-Baselines3 Java - CartPole with PPO ===");
        System.out.println();

        // Create environment
        try (VecEnv env = VecEnvFactory.fromDiscreteEnv(new CartPoleEnv(null))) {
            System.out.println("Environment: CartPole-v1");
            System.out.println("Observation space: " + env.getObservationSpace());
            System.out.println("Action space: " + env.getActionSpace());
            System.out.println();

            // Create PPO model
            System.out.println("Creating PPO model...");
            PPO model = PPO.create("MlpPolicy", env);

            // Train
            System.out.println("Training for 50,000 timesteps...");
            long startTime = System.currentTimeMillis();

            model.learn(50_000, null, 10, true);

            long trainTime = System.currentTimeMillis() - startTime;
            System.out.println("Training completed in " + (trainTime / 1000) + " seconds");
            System.out.println();

            // Evaluate
            System.out.println("Evaluating...");
            float meanReward = evaluate(model, env, 10);
            System.out.println("Mean reward over 10 episodes: " + meanReward);

            // Save model
            String savePath = "/tmp/ppo_cartpole.zip";
            model.save(savePath);
            System.out.println("Model saved to " + savePath);

            // Test prediction
            System.out.println();
            System.out.println("Testing prediction...");
            testPrediction(model, env);

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }

    /**
     * Evaluate the model.
     */
    public static float evaluate(PPO model, VecEnv env, int nEpisodes) {
        List<Float> rewards = new ArrayList<>();

        for (int episode = 0; episode < nEpisodes; episode++) {
            float totalReward = 0;
            boolean done = false;

            // Reset environment
            Tensor[] obsArr = env.reset();
            Tensor obs = obsArr[0];

            int step = 0;
            while (!done && step < 500) {
                // Predict action
                Prediction pred = model.predict(obs, true);
                Tensor action = pred.action();

                // Step
                StepResult<Tensor>[] stepResults = env.step(new Tensor[]{action});
                StepResult<Tensor> stepResult = stepResults[0];
                obs = stepResult.observation();
                totalReward += stepResult.reward();
                done = stepResult.terminated() || stepResult.truncated();
                step++;
            }

            rewards.add(totalReward);
            System.out.println("Episode " + (episode + 1) + ": " + totalReward + " reward, " + step + " steps");
        }

        float total = 0;
        for (float r : rewards) total += r;
        return rewards.isEmpty() ? 0 : total / rewards.size();
    }

    /**
     * Test single prediction.
     */
    public static void testPrediction(PPO model, VecEnv env) {
        Tensor[] obsArr = env.reset();
        Tensor obs = obsArr[0];

        for (int step = 0; step < 5; step++) {
            Prediction pred = model.predict(obs, true);
            Tensor action = pred.action();

            System.out.println("Step " + step + ": obs shape=" + Arrays.toString(obs.sizes().vec().get()) +
                ", action=" + action.item().toInt());

            StepResult<Tensor>[] results = env.step(new Tensor[]{action});
            obs = results[0].observation();
        }
    }
}
