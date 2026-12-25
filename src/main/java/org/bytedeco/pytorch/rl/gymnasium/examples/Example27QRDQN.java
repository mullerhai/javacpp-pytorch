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
 * Example 27: QR-DQN (Quantile Regression DQN)
 *
 * QR-DQN is another distributional RL algorithm that learns the quantile
 * values of the return distribution using quantile regression.
 */
public class Example27QRDQN {

    private static class QRDQN {
        int numQuantiles = 51;
        double[][][][] qNetwork;  // [state][action][quantile]
        double[][][][] targetNetwork;
        int[] bins;
        int numActions;
        double[] tau;  // Quantile fractions

        public QRDQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;
            this.tau = new double[numQuantiles];
            for (int i = 0; i < numQuantiles; i++) {
                tau[i] = (2.0 * i + 1) / (2.0 * numQuantiles);
            }

            int size = 1;
            for (int b : bins) size *= b;

            qNetwork = new double[size][numActions][numQuantiles][1];
            targetNetwork = new double[size][numActions][numQuantiles][1];

            // Initialize
            for (int i = 0; i < size; i++) {
                for (int a = 0; a < numActions; a++) {
                    for (int q = 0; q < numQuantiles; q++) {
                        qNetwork[i][a][q][0] = 0.0;
                        targetNetwork[i][a][q][0] = 0.0;
                    }
                }
            }
        }

        // Q-value is mean of quantile values
        public double qValue(int stateIdx, int action) {
            double sum = 0;
            for (int q = 0; q < numQuantiles; q++) {
                sum += qNetwork[stateIdx][action][q][0];
            }
            return sum / numQuantiles;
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

        public void updateTarget() {
            for (int i = 0; i < qNetwork.length; i++) {
                for (int a = 0; a < numActions; a++) {
                    for (int q = 0; q < numQuantiles; q++) {
                        targetNetwork[i][a][q][0] = qNetwork[i][a][q][0];
                    }
                }
            }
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

        public ReplayBuffer(int capacity) { this.capacity = capacity; }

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
        System.out.println("Example 27: QR-DQN (Quantile Regression DQN)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("QR-DQN Algorithm:");
        System.out.println("  - Learns quantile values of return distribution");
        System.out.println("  - Uses quantile regression loss");
        System.out.println("  - More flexible than C51 for distribution shapes");
        System.out.println();

        QRDQN dqn = new QRDQN(BINS, NUM_ACTIONS);
        ReplayBuffer buffer = new ReplayBuffer(10000);
        double gamma = 0.99;
        int batchSize = 64;

        int numEpisodes = 300;

        System.out.println("Training QR-DQN...");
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
                        // Simplified QR-DQN update
                        for (ReplayBuffer.Experience exp : batch) {
                            int sIdx = stateToIndex(exp.state);
                            int nsIdx = stateToIndex(exp.nextState);
                            int bestNextAction = dqn.argmax(nsIdx);

                            // Update with mean target
                            double targetMean = 0;
                            for (int q = 0; q < dqn.numQuantiles; q++) {
                                targetMean += dqn.targetNetwork[nsIdx][bestNextAction][q][0];
                            }
                            targetMean /= dqn.numQuantiles;

                            double target = exp.reward;
                            if (!exp.done) {
                                target += gamma * targetMean;
                            }

                            // Update all quantile heads toward target
                            double lr = 0.1;
                            for (int q = 0; q < dqn.numQuantiles; q++) {
                                double current = dqn.qNetwork[sIdx][exp.action][q][0];
                                dqn.qNetwork[sIdx][exp.action][q][0] += lr * (target - current);
                            }
                        }
                    }

                    if (done) break;
                    state = nextState;
                }

                if (episode % 10 == 0) dqn.updateTarget();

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

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 27 Complete!");
    }
}
