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
 * Example 11: Q-Learning for CartPole (Tabular Q with Discretized States)
 *
 * This implements a simple Q-learning algorithm with state discretization.
 *
 * Python equivalent:
 * ```python
 * import gymnasium as gym
 * import numpy as np
 *
 * env = gym.make("CartPole-v1")
 * bins = [12, 12, 12, 12]
 * q_table = np.zeros(bins + [env.action_space.n])
 * lr, gamma, eps = 0.1, 0.95, 0.2
 *
 * def discretize(state):
 *     bounds = list(zip(env.observation_space.low, env.observation_space.high))
 *     bounds[1] = [-2.5, 2.5]
 *     bounds[3] = [-2.5, 2.5]
 *     ratios = [(state[i] - bounds[i][0])/(bounds[i][1]-bounds[i][0]) for i in range(4)]
 *     new_state = [int(np.clip(r*(bins[i]-1),0,bins[i]-1)) for i,r in enumerate(ratios)]
 *     return tuple(new_state)
 *
 * for ep in range(10000):
 *     obs, _ = env.reset()
 *     s = discretize(obs)
 *     done = False
 *     while not done:
 *         if np.random.uniform(0,1) < eps:
 *             a = env.action_space.sample()
 *         else:
 *             a = np.argmax(q_table[s])
 *         n_obs, r, terminated, truncated, _ = env.step(a)
 *         ns = discretize(n_obs)
 *         done = terminated or truncated
 *         q_table[s][a] = q_table[s][a] + lr*(r + gamma*np.max(q_table[ns]) - q_table[s][a])
 *         s = ns
 * env.close()
 * print("Q-table training complete")
 * ```
 */
public class Example11QLearningCartPole {

    private static final int[] BINS = {12, 12, 12, 12};
    private static final float[][] BOUNDS = {
        {-4.8f, 4.8f},
        {-2.5f, 2.5f},
        {-0.418f, 0.418f},
        {-2.5f, 2.5f}
    };

    private static final double LEARNING_RATE = 0.1;
    private static final double GAMMA = 0.95;
    private static final double EPSILON = 0.2;

    private final double[][][][][] qTable;

    public Example11QLearningCartPole() {
        int numActions = 2;
        this.qTable = new double[BINS[0]][BINS[1]][BINS[2]][BINS[3]][numActions];
    }

    private int[] discretize(float[] state) {
        int[] indices = new int[4];
        for (int i = 0; i < 4; i++) {
            float value = state[i];
            float min = BOUNDS[i][0];
            float max = BOUNDS[i][1];
            float ratio = (value - min) / (max - min);
            ratio = Math.max(0, Math.min(1, ratio));
            indices[i] = (int) Math.round(ratio * (BINS[i] - 1));
            indices[i] = Math.max(0, Math.min(BINS[i] - 1, indices[i]));
        }
        return indices;
    }

    private double getQ(int[] stateIndices, int action) {
        return qTable[stateIndices[0]][stateIndices[1]][stateIndices[2]][stateIndices[3]][action];
    }

    private void setQ(int[] stateIndices, int action, double value) {
        qTable[stateIndices[0]][stateIndices[1]][stateIndices[2]][stateIndices[3]][action] = value;
    }

    private double maxQ(int[] stateIndices) {
        return Math.max(getQ(stateIndices, 0), getQ(stateIndices, 1));
    }

    private int selectAction(int[] stateIndices, Random rng) {
        if (rng.nextDouble() < EPSILON) {
            return rng.nextInt(2);
        }
        double a0 = getQ(stateIndices, 0);
        double a1 = getQ(stateIndices, 1);
        return (a0 >= a1) ? 0 : 1;
    }

    public void train(Env<float[], Integer> env, int numEpisodes) {
        Random rng = new Random(42);
        System.out.println("Training Q-Learning agent for " + numEpisodes + " episodes...");
        System.out.println();

        double[] recentRewards = new double[100];
        int recentIdx = 0;

        for (int episode = 0; episode < numEpisodes; episode++) {
            ObsResult<float[]> result = env.reset(episode, null);
            float[] obs = result.observation();
            int[] state = discretize(obs);

            double totalReward = 0;
            boolean done = false;

            while (!done) {
                int action = selectAction(state, rng);

                StepResult<float[]> stepResult = env.step(action);
                float[] nextObs = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();
                done = terminated || truncated;

                int[] nextState = discretize(nextObs);

                double currentQ = qTable[state[0]][state[1]][state[2]][state[3]][action];
                double maxNextQ = Math.max(
                    qTable[nextState[0]][nextState[1]][nextState[2]][nextState[3]][0],
                    qTable[nextState[0]][nextState[1]][nextState[2]][nextState[3]][1]
                );

                double target = reward + GAMMA * maxNextQ;
                qTable[state[0]][state[1]][state[2]][state[3]][action] =
                    currentQ + LEARNING_RATE * (target - currentQ);

                state = nextState;
                totalReward += reward;
            }

            recentRewards[recentIdx % 100] = totalReward;
            recentIdx++;

            if ((episode + 1) % 100 == 0) {
                double avgReward = 0;
                for (int i = 0; i < 100; i++) avgReward += recentRewards[i];
                avgReward /= 100;
                System.out.printf("Episode %5d | Avg Reward (last 100): %.2f%n",
                    episode + 1, avgReward);
            }

            if ((episode + 1) % 1000 == 0) {
                System.out.println("  [Checkpoint] Running evaluation...");
                evaluate(env, 10);
            }
        }

        System.out.println();
        System.out.println("Training complete!");
    }

    public double evaluate(Env<float[], Integer> env, int numEpisodes) {
        Random rng = new Random(123);
        double totalReward = 0;

        for (int ep = 0; ep < numEpisodes; ep++) {
            ObsResult<float[]> result = env.reset(-1, null);
            float[] obs = result.observation();
            int[] state = discretize(obs);
            boolean done = false;

            while (!done) {
                int a0 = (int) qTable[state[0]][state[1]][state[2]][state[3]][0];
                int a1 = (int) qTable[state[0]][state[1]][state[2]][state[3]][1];
                int action = (a0 >= a1) ? 0 : 1;

                StepResult<float[]> stepResult = env.step(action);
                float[] nextObs = stepResult.observation();
                double reward = stepResult.reward();
                boolean terminated = stepResult.terminated();
                boolean truncated = stepResult.truncated();
                done = terminated || truncated;

                state = discretize(nextObs);
                totalReward += reward;
            }
        }

        double avgReward = totalReward / numEpisodes;
        System.out.printf("  Evaluation avg reward: %.2f%n", avgReward);
        return avgReward;
    }

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 11: Q-Learning for CartPole");
        System.out.println("=".repeat(60));
        System.out.println();

        try (Env<float[], Integer> env = Gymnasium.<float[], Integer>make("CartPole-v1")) {
            Example11QLearningCartPole agent = new Example11QLearningCartPole();

            agent.train(env, 10000);

            System.out.println();
            System.out.println("-".repeat(60));
            System.out.println("Final Evaluation (50 episodes):");
            double finalReward = agent.evaluate(env, 50);
            System.out.println("-".repeat(60));

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }

        System.out.println();
        System.out.println("Example 11 Complete!");
    }
}
