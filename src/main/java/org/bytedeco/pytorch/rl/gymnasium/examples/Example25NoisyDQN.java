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
 * Example 25: Noisy DQN (Parameter Noise Exploration)
 *
 * Noisy DQN replaces epsilon-greedy exploration with learned noise parameters.
 * This provides more sophisticated exploration than random noise.
 *
 * Python equivalent (from example.md):
 * ```python
 * class NoisyLinear(nn.Module):
 *     def __init__(self, in_dim, out_dim, std_init=0.5):
 *         super().__init__()
 *         self.w_mu = nn.Parameter(torch.empty(out_dim, in_dim))
 *         self.w_sigma = nn.Parameter(torch.empty(out_dim, in_dim))
 *         self.b_mu = nn.Parameter(torch.empty(out_dim))
 *         self.b_sigma = nn.Parameter(torch.empty(out_dim))
 *         self.register_buffer('w_epsilon', torch.empty(out_dim, in_dim))
 *         self.register_buffer('b_epsilon', torch.empty(out_dim))
 * ```
 */
public class Example25NoisyDQN {

    // Simplified Noisy DQN with stochastic noise
    private static class NoisyDQN {
        double[][][] qOnline;
        double[][][] qTarget;
        double[][] noiseScales;
        int[] bins;
        int numActions;
        Random random;

        public NoisyDQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;
            this.random = new Random(42);

            int size = 1;
            for (int b : bins) size *= b;

            qOnline = new double[size][numActions][1];
            qTarget = new double[size][numActions][1];
            noiseScales = new double[size][numActions];

            // Initialize noise scales
            for (int i = 0; i < size; i++) {
                for (int a = 0; a < numActions; a++) {
                    noiseScales[i][a] = 0.1; // Initial noise scale
                }
            }
        }

        // Add noise to Q-values
        public double[] noisyQValues(int stateIdx) {
            double[] noisyQ = new double[numActions];
            for (int a = 0; a < numActions; a++) {
                double noise = (random.nextGaussian() * noiseScales[stateIdx][a]);
                noisyQ[a] = qOnline[stateIdx][a][0] + noise;
            }
            return noisyQ;
        }

        public int argmax(double[] q) {
            int best = 0;
            for (int a = 1; a < q.length; a++) {
                if (q[a] > q[best]) best = a;
            }
            return best;
        }

        public double maxQ(int stateIdx) {
            return Math.max(qOnline[stateIdx][0][0], qOnline[stateIdx][1][0]);
        }

        public void updateTarget() {
            for (int i = 0; i < qOnline.length; i++) {
                for (int a = 0; a < numActions; a++) {
                    qTarget[i][a][0] = qOnline[i][a][0];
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
        System.out.println("Example 25: Noisy DQN (Parameter Noise Exploration)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Noisy DQN vs Epsilon-Greedy:");
        System.out.println("  Epsilon-greedy: random exploration, decays over time");
        System.out.println("  Noisy DQN: learned exploration, adapts to state");
        System.out.println("  - Adds noise to network parameters");
        System.out.println("  - More sophisticated exploration");
        System.out.println();

        NoisyDQN dqn = new NoisyDQN(BINS, NUM_ACTIONS);
        ReplayBuffer buffer = new ReplayBuffer(10000);

        double learningRate = 0.1;
        double gamma = 0.99;
        int batchSize = 64;
        boolean useNoise = true;

        int numEpisodes = 300;

        System.out.println("Training Noisy DQN...");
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

                    // Noisy exploration
                    int action;
                    if (useNoise) {
                        double[] noisyQ = dqn.noisyQValues(stateIdx);
                        action = dqn.argmax(noisyQ);
                    } else {
                        double[] qVals = new double[]{dqn.qOnline[stateIdx][0][0], dqn.qOnline[stateIdx][1][0]};
                        action = dqn.argmax(qVals);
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

                            double currentQ = dqn.qOnline[sIdx][exp.action][0];
                            double maxNextQ = dqn.maxQ(nsIdx);

                            if (exp.done) maxNextQ = 0;

                            double target = exp.reward + gamma * maxNextQ;
                            dqn.qOnline[sIdx][exp.action][0] += learningRate * (target - currentQ);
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
            System.out.println("Noisy DQN provides consistent exploration");
            System.out.println("without needing epsilon decay schedules");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 25 Complete!");
    }
}
