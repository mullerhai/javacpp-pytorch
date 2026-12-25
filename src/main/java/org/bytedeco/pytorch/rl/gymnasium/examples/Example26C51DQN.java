/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
package org.bytedeco.pytorch.rl.gymnasium.examples;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

import java.util.*;

/**
 * Example 26: C51 Distributional DQN (Value Distribution Learning)
 *
 * C51 learns a distribution of returns instead of a single value.
 * This provides richer information and more stable learning.
 *
 * Python equivalent (from example.md):
 * ```python
 * Vmin, Vmax, atoms = -10, 10, 51
 * z = torch.linspace(Vmin, Vmax, atoms)
 * class C51Net(nn.Module):
 *     def forward(self, x):
 *         logits = self.out(self.net(x))
 *         prob = nn.functional.softmax(logits.view(-1, act_dim, atoms), dim=-1)
 *         return prob
 * ```
 */
public class Example26C51DQN {

    // Simplified C51 implementation
    private static class C51DQN {
        int numAtoms = 51;
        double vMin = -10;
        double vMax = 10;
        double deltaZ;

        double[][][][] distribution; // [state][action][atom][0]
        double[][][][] targetDistribution;
        int[] bins;
        int numActions;
        double[] atoms;

        public C51DQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;
            this.deltaZ = (vMax - vMin) / (numAtoms - 1);
            this.atoms = new double[numAtoms];
            for (int i = 0; i < numAtoms; i++) {
                atoms[i] = vMin + i * deltaZ;
            }

            int size = 1;
            for (int b : bins) size *= b;

            distribution = new double[size][numActions][numAtoms][1];
            targetDistribution = new double[size][numActions][numAtoms][1];

            // Initialize to uniform distribution
            for (int i = 0; i < size; i++) {
                for (int a = 0; a < numActions; a++) {
                    for (int z = 0; z < numAtoms; z++) {
                        distribution[i][a][z][0] = 1.0 / numAtoms;
                        targetDistribution[i][a][z][0] = 1.0 / numAtoms;
                    }
                }
            }
        }

        // Compute Q-value as expectation over distribution
        public double qValue(int stateIdx, int action) {
            double q = 0;
            for (int z = 0; z < numAtoms; z++) {
                q += atoms[z] * distribution[stateIdx][action][z][0];
            }
            return q;
        }

        public int argmax(int stateIdx) {
            double bestQ = qValue(stateIdx, 0);
            int bestAction = 0;
            for (int a = 1; a < numActions; a++) {
                double q = qValue(stateIdx, a);
                if (q > bestQ) {
                    bestQ = q;
                    bestAction = a;
                }
            }
            return bestAction;
        }

        // Project distribution to target atoms
        public void project(int stateIdx, int action, double reward, int nextStateIdx, int bestNextAction, boolean done) {
            if (done) {
                // At terminal state, project to reward at vMin
                for (int z = 0; z < numAtoms; z++) {
                    distribution[stateIdx][action][z][0] = 0;
                    if (Math.abs(atoms[z] - reward) < deltaZ / 2) {
                        distribution[stateIdx][action][z][0] = 1.0;
                    }
                }
            } else {
                // Project Tz to atoms
                double tz = reward + gamma * atoms[bestNextAction];
                tz = Math.max(vMin, Math.min(vMax, tz));

                // Distribute probability
                for (int z = 0; z < numAtoms; z++) {
                    distribution[stateIdx][action][z][0] = 0;
                }

                double b = (tz - vMin) / deltaZ;
                int l = (int) Math.floor(b);
                int u = (int) Math.ceil(b);
                l = Math.max(0, Math.min(numAtoms - 1, l));
                u = Math.max(0, Math.min(numAtoms - 1, u));

                double p = targetDistribution[nextStateIdx][bestNextAction][bestNextAction][0]; // Simplified
                if (l == u) {
                    distribution[stateIdx][action][l][0] = 1.0;
                } else {
                    distribution[stateIdx][action][l][0] = (u - b) * p;
                    distribution[stateIdx][action][u][0] = (b - l) * p;
                }
            }
        }

        public void updateTarget() {
            for (int i = 0; i < distribution.length; i++) {
                for (int a = 0; a < numActions; a++) {
                    for (int z = 0; z < numAtoms; z++) {
                        targetDistribution[i][a][z][0] = distribution[i][a][z][0];
                    }
                }
            }
        }
    }

    private static double gamma = 0.99;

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

        public ReplayBuffer(int capacity) {
            this.capacity = capacity;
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
        System.out.println("Example 26: C51 Distributional DQN");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("C51 Algorithm:");
        System.out.println("  - Learns distribution of returns, not just expected value");
        System.out.println("  - Uses 51 atoms (support points) to represent distribution");
        System.out.println("  - More robust to value estimation errors");
        System.out.println();

        C51DQN dqn = new C51DQN(BINS, NUM_ACTIONS);
        ReplayBuffer buffer = new ReplayBuffer(10000);

        double learningRate = 0.1;
        int batchSize = 64;
        int numEpisodes = 300;

        System.out.println("Training C51 DQN...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                double totalReward = 0;

                for (int step = 0; step < 500; step++) {
                    int stateIdx = stateToIndex(state);
                    int action = dqn.argmax(stateIdx);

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

                            int bestNextAction = dqn.argmax(nsIdx);
                            dqn.project(sIdx, exp.action, exp.reward, nsIdx, bestNextAction, exp.done);
                        }
                    }

                    if (done) break;
                    state = nextState;
                }

                if (episode % 10 == 0) {
                    dqn.updateTarget();
                }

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
            System.out.println("C51 learns the full distribution of returns");
            System.out.println("providing richer information for decision making");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 26 Complete!");
    }
}
