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

import java.util.Random;

/**
 * Example 12: SARSA Algorithm for MountainCar-v0 (On-Policy Temporal Difference)
 *
 * SARSA is an on-policy algorithm that updates Q-values using the action
 * that will actually be taken in the next state.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * import numpy as np
 *
 * env = gym.make("MountainCar-v0")
 * bins = [20, 20]
 * q = np.zeros(bins + [3])
 * lr, gamma, eps = 0.1, 0.99, 0.3
 *
 * def discretize(s):
 *     pos, vel = s
 *     pos_bin = int(np.clip((pos+1.2)/1.7 * 19, 0, 19))
 *     vel_bin = int(np.clip((vel+0.07)/0.14 * 19, 0, 19))
 *     return (pos_bin, vel_bin)
 *
 * for ep in range(15000):
 *     obs, _ = env.reset()
 *     s = discretize(obs)
 *     a = env.action_space.sample() if np.random.rand() < eps else np.argmax(q[s])
 *     done = False
 *     while not done:
 *         n_obs, r, terminated, truncated, _ = env.step(a)
 *         ns = discretize(n_obs)
 *         if np.random.rand() < eps:
 *             na = env.action_space.sample()
 *         else:
 *             na = np.argmax(q[ns])
 *         done = terminated or truncated
 *         q[s][a] += lr * (r + gamma * q[ns][na] - q[s][a])
 *         s, a = ns, na
 * env.close()
 * ```
 */
public class Example12SARSAMountainCar {

    private static final int NUM_POS_BINS = 20;
    private static final int NUM_VEL_BINS = 20;
    private static final int NUM_ACTIONS = 3;

    private static final double LEARNING_RATE = 0.1;
    private static final double GAMMA = 0.99;
    private static final double EPSILON = 0.3;
    private static final double MIN_EPSILON = 0.05;
    private static final double EPSILON_DECAY = 0.9995;

    private final double[][][] qTable;
    private double currentEpsilon;

    public Example12SARSAMountainCar() {
        this.qTable = new double[NUM_POS_BINS][NUM_VEL_BINS][NUM_ACTIONS];
        this.currentEpsilon = EPSILON;
    }

    private int[] discretize(float[] state) {
        float pos = state[0];
        float vel = state[1];

        int posBin = (int) ((pos + 1.2) / 1.7 * (NUM_POS_BINS - 1));
        int velBin = (int) ((vel + 0.07) / 0.14 * (NUM_VEL_BINS - 1));

        posBin = Math.max(0, Math.min(NUM_POS_BINS - 1, posBin));
        velBin = Math.max(0, Math.min(NUM_VEL_BINS - 1, velBin));

        return new int[]{posBin, velBin};
    }

    private int selectAction(int[] state, Random rng) {
        if (rng.nextDouble() < currentEpsilon) {
            return rng.nextInt(NUM_ACTIONS);
        }
        int a0 = (int) qTable[state[0]][state[1]][0];
        int a1 = (int) qTable[state[0]][state[1]][1];
        int a2 = (int) qTable[state[0]][state[1]][2];
        if (a0 >= a1 && a0 >= a2) return 0;
        if (a1 >= a0 && a1 >= a2) return 1;
        return 2;
    }

    private int greedyAction(int[] state) {
        int a0 = (int) qTable[state[0]][state[1]][0];
        int a1 = (int) qTable[state[0]][state[1]][1];
        int a2 = (int) qTable[state[0]][state[1]][2];
        if (a0 >= a1 && a0 >= a2) return 0;
        if (a1 >= a0 && a1 >= a2) return 1;
        return 2;
    }

    public void train(Env<float[], Integer> env, int numEpisodes) {
        Random rng = new Random(42);
        System.out.println("Training SARSA agent for " + numEpisodes + " episodes...");
        System.out.println("Initial epsilon: " + String.format("%.3f", currentEpsilon));
        System.out.println();

        int successCount = 0;
        double[] recentRewards = new double[100];
        int recentIdx = 0;

        for (int episode = 0; episode < numEpisodes; episode++) {
            ObsResult<float[]> result = env.reset(episode, null);
            float[] obs = result.observation();
            int[] state = discretize(obs);

            int action = selectAction(state, rng);

            double totalReward = 0;
            boolean done = false;

            while (!done) {
                StepResult<float[]> stepResult = env.step(action);
                float[] nextObs = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();
                done = terminated || truncated;

                int[] nextState = discretize(nextObs);
                int nextAction = selectAction(nextState, rng);

                double currentQ = qTable[state[0]][state[1]][action];
                double nextQ = qTable[nextState[0]][nextState[1]][nextAction];

                double target = reward + GAMMA * nextQ;
                qTable[state[0]][state[1]][action] =
                    currentQ + LEARNING_RATE * (target - currentQ);

                state = nextState;
                action = nextAction;
                totalReward += reward;
            }

            if (done) successCount++;
            recentRewards[recentIdx % 100] = totalReward;
            recentIdx++;

            currentEpsilon = Math.max(MIN_EPSILON, currentEpsilon * EPSILON_DECAY);

            if ((episode + 1) % 500 == 0) {
                double avgReward = 0;
                for (int i = 0; i < 100; i++) avgReward += recentRewards[i];
                avgReward /= 100;
                System.out.printf("Episode %5d | Avg Reward: %8.2f | Epsilon: %.3f | Success Rate: %.1f%%%n",
                    episode + 1, avgReward, currentEpsilon, (successCount * 100.0 / 100));
                successCount = 0;
            }
        }

        System.out.println();
        System.out.println("Training complete!");
        System.out.println("Final epsilon: " + String.format("%.3f", currentEpsilon));
    }

    public double evaluate(Env<float[], Integer> env, int numEpisodes) {
        Random rng = new Random(999);
        double totalReward = 0;
        int successes = 0;

        for (int ep = 0; ep < numEpisodes; ep++) {
            ObsResult<float[]> result = env.reset(-1, null);
            float[] obs = result.observation();
            int[] state = discretize(obs);
            int action = greedyAction(state);
            boolean done = false;
            double epReward = 0;

            while (!done) {
                StepResult<float[]> stepResult = env.step(action);
                float[] nextObs = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();
                done = terminated || truncated;

                state = discretize(nextObs);
                action = greedyAction(state);
                epReward += reward;
            }

            if (done) successes++;
            totalReward += epReward;
        }

        System.out.printf("  Evaluation: avg reward=%.2f, success rate=%.1f%%%n",
            totalReward / numEpisodes, successes * 100.0 / numEpisodes);
        return totalReward / numEpisodes;
    }

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 12: SARSA for MountainCar-v0");
        System.out.println("=".repeat(60));
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("MountainCar-v0")) {
            Example12SARSAMountainCar agent = new Example12SARSAMountainCar();

            agent.train(env, 15000);

            System.out.println();
            System.out.println("-".repeat(60));
            System.out.println("Final Evaluation (100 episodes):");
            agent.evaluate(env, 100);
            System.out.println("-".repeat(60));

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 12 Complete!");
    }
}
