/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file or compliance with the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.examples;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

import java.util.*;

/**
 * Example 23: Dueling DQN (Advantage + Value Decomposition)
 *
 * Dueling DQN decomposes Q(s,a) into V(s) + A(a) - baseline
 * This allows better estimation of state values, especially for
 * states where actions don't matter much.
 *
 * Python equivalent (from example.md):
 * ```python
 * class DuelingQNet(nn.Module):
 *     def __init__(self):
 *         super().__init__()
 *         self.feature = nn.Sequential(nn.Linear(state_dim,128), nn.ReLU())
 *         self.adv_head = nn.Linear(128, act_dim)
 *         self.val_head = nn.Linear(128, 1)
 *     def forward(self, x):
 *         feat = self.feature(x)
 *         val = self.val_head(feat)
 *         adv = self.adv_head(feat)
 *         return val + adv - adv.mean(dim=-1, keepdim=True)
 * ```
 */
public class Example23DuelingDQN {

    // Simplified Dueling DQN
    private static class DuelingDQN {
        double[][] vTable;      // Value: V(s)
        double[][][] aTable;    // Advantage: A(s, a)
        int[] bins;
        int numActions;

        public DuelingDQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;

            int size = 1;
            for (int b : bins) size *= b;

            vTable = new double[size][1];
            aTable = new double[size][numActions][1];
        }

        // Q(s,a) = V(s) + A(s,a) - mean(A(s,:))
        public double qValue(int stateIdx, int action) {
            double v = vTable[stateIdx][0];
            double a = aTable[stateIdx][action][0];
            double meanA = 0;
            for (int a2 = 0; a2 < numActions; a2++) {
                meanA += aTable[stateIdx][a2][0];
            }
            meanA /= numActions;
            return v + a - meanA;
        }

        public int argmaxQ(int stateIdx) {
            int best = 0;
            double bestQ = qValue(stateIdx, 0);
            for (int a = 1; a < numActions; a++) {
                double q = qValue(stateIdx, a);
                if (q > bestQ) {
                    bestQ = q;
                    best = a;
                }
            }
            return best;
        }

        public void updateTarget() {
            // In practice, would copy to separate target network
        }
    }

    private static class ReplayBuffer {
        private static class Experience {
            int[] state;
            int action;
            float reward;
            int[] nextState;
            boolean done;
        }

        private final List<Experience> buffer = new ArrayList<>();
        private final Random random = new Random();
        private final int capacity;

        public ReplayBuffer(int cap) {
            this.capacity = cap;
        }

        public void add(int[] state, int action, float reward, int[] nextState, boolean done) {
            Experience exp = new Experience();
            exp.state = state;
            exp.action = action;
            exp.reward = reward;
            exp.nextState = nextState;
            exp.done = done;
            buffer.add(exp);
            if (buffer.size() > capacity) buffer.remove(0);
        }

        public ReplayBuffer.Experience[] sample(int batchSize) {
            ReplayBuffer.Experience[] batch = new ReplayBuffer.Experience[batchSize];
            for (int i = 0; i < batchSize; i++) {
                batch[i] = buffer.get(random.nextInt(buffer.size()));
            }
            return batch;
        }

        public int size() { return buffer.size(); }
    }

    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    private static int[] discretize(float[] obs) {
        int[] discrete = new int[4];
        for (int i = 0; i < 4; i++) {
            double normalized = (obs[i] - LOW[i]) / (HIGH[i] - LOW[i]);
            normalized = Math.max(0, Math.min(1, normalized));
            discrete[i] = (int) (normalized * (BINS[i] - 1));
            discrete[i] = Math.max(0, Math.min(BINS[i] - 1, discrete[i]));
        }
        return discrete;
    }

    private static int stateToIndex(int[] state) {
        return ((state[0] * BINS[1] + state[1]) * BINS[2] + state[2]) * BINS[3] + state[3];
    }

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 23: Dueling DQN (Value + Advantage)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Dueling DQN Architecture:");
        System.out.println("  Q(s,a) = V(s) + A(s,a) - mean(A(s,:))");
        System.out.println();
        System.out.println("Benefits:");
        System.out.println("  - Separate learning for state value V(s)");
        System.out.println("  - More accurate Q-value estimates");
        System.out.println("  - Better for states where actions don't matter");
        System.out.println();

        DuelingDQN dqn = new DuelingDQN(BINS, NUM_ACTIONS);
        ReplayBuffer buffer = new ReplayBuffer(10000);

        double learningRate = 0.05;
        double gamma = 0.99;
        double epsilon = 0.2;
        int batchSize = 64;

        int numEpisodes = 300;

        System.out.println("Training Dueling DQN...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                double totalReward = 0;

                for (int step = 0; step < 500; step++) {
                    int action;
                    int stateIdx = stateToIndex(state);

                    if (Math.random() < epsilon) {
                        action = env.getActionSpace().sample();
                    } else {
                        action = dqn.argmaxQ(stateIdx);
                    }

                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    buffer.add(state, action, (float) reward, nextState, done);
                    totalReward += reward;

                    if (buffer.size() >= 500) {
                        ReplayBuffer.Experience[] batch = buffer.sample(batchSize);
                        for (ReplayBuffer.Experience exp : batch) {
                            int sIdx = stateToIndex(exp.state);
                            int nsIdx = stateToIndex(exp.nextState);

                            // Dueling DQN update
                            double currentQ = dqn.qValue(sIdx, exp.action);

                            // Find max action in next state using online network
                            int bestAction = dqn.argmaxQ(nsIdx);
                            double nextQ = dqn.qValue(nsIdx, bestAction);

                            if (exp.done) nextQ = 0;

                            double target = exp.reward + gamma * nextQ;
                            double delta = target - currentQ;

                            // Update V(s) and A(s,a)
                            double v = dqn.vTable[sIdx][0];
                            double a = dqn.aTable[sIdx][exp.action][0];

                            // Simplified update: split delta between V and A
                            dqn.vTable[sIdx][0] += learningRate * delta * 0.5;
                            dqn.aTable[sIdx][exp.action][0] += learningRate * delta * 0.5;
                        }
                    }

                    if (done) break;
                    state = nextState;
                }

                epsilon = Math.max(0.01, epsilon * 0.995);

                recentRewards[recentIdx % 100] = totalReward;
                recentIdx++;

                if ((episode + 1) % 50 == 0) {
                    double avgReward = 0;
                    for (double r : recentRewards) avgReward += r;
                    avgReward /= 100;
                    System.out.printf("Episode %4d | Reward: %6.1f | Avg: %6.1f%n",
                        episode + 1, totalReward, avgReward);
                }
            }

            System.out.println("-".repeat(50));
            System.out.println();
            System.out.println("Dueling DQN provides better value estimates");
            System.out.println("by decoupling state values from action advantages");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 23 Complete!");
    }
}
