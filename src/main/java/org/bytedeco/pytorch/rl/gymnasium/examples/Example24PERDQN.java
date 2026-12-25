/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */
package org.bytedeco.pytorch.rl.gymnasium.examples;

import org.bytedeco.pytorch.rl.gymnasium.Gymnasium;
import org.bytedeco.pytorch.rl.gymnasium.core.Env;
import org.bytedeco.pytorch.rl.gymnasium.core.ObsResult;
import org.bytedeco.pytorch.rl.gymnasium.core.StepResult;

import java.util.*;

/**
 * Example 24: PER - Prioritized Experience Replay DQN
 *
 * Prioritized Experience Replay samples important transitions more frequently
 * based on their TD error magnitude. Transitions with larger TD errors are
 * replayed more often.
 *
 * Python equivalent concepts:
 * - Uses segment tree / sum tree for efficient priority sampling
 * - Updates priorities based on TD error: priority = |TD_error|^alpha
 */
public class Example24PERDQN {

    // Sum tree for prioritized sampling
    private static class SumTree {
        private final double[] tree;
        private final int size;
        private final int capacity;
        private int nextIndex;

        public SumTree(int capacity) {
            this.capacity = capacity;
            this.size = 2 * capacity;
            this.tree = new double[size];
            this.nextIndex = 0;
        }

        public void add(double priority) {
            int idx = capacity + nextIndex;
            tree[idx] = priority;
            update(idx);
            nextIndex = (nextIndex + 1) % capacity;
        }

        private void update(int idx) {
            while (idx > 1) {
                idx /= 2;
                tree[idx] = tree[2 * idx] + tree[2 * idx + 1];
            }
        }

        public int sample(double value) {
            int idx = 1;
            while (idx < capacity) {
                if (tree[2 * idx] >= value) {
                    idx = 2 * idx;
                } else {
                    value -= tree[2 * idx];
                    idx = 2 * idx + 1;
                }
            }
            return idx - capacity;
        }

        public void updatePriority(int idx, double priority) {
            int treeIdx = capacity + idx;
            tree[treeIdx] = priority;
            update(treeIdx);
        }

        public double totalPriority() {
            return tree[1];
        }
    }

    private static class PERBuffer {
        private static class Experience {
            int[] state;
            int action;
            float reward;
            int[] nextState;
            boolean done;
            double priority;
        }

        private final List<Experience> experiences;
        private final SumTree sumTree;
        private final int capacity;
        private final double alpha;
        private final double beta;
        private final Random random;

        public PERBuffer(int capacity, double alpha, double beta) {
            this.capacity = capacity;
            this.alpha = alpha;
            this.beta = beta;
            this.experiences = new ArrayList<>();
            this.sumTree = new SumTree(capacity);
            this.random = new Random();
        }

        public void add(int[] state, int action, float reward, int[] nextState, boolean done, double tdError) {
            Experience exp = new Experience();
            exp.state = state;
            exp.action = action;
            exp.reward = reward;
            exp.nextState = nextState;
            exp.done = done;
            exp.priority = Math.pow(Math.abs(tdError) + 1e-6, alpha);

            if (experiences.size() < capacity) {
                experiences.add(exp);
            } else {
                experiences.set(sumTree.sample(random.nextDouble() * sumTree.totalPriority()) % capacity, exp);
            }
            sumTree.add(exp.priority);
        }

        public Experience[] sample(int batchSize) {
            Experience[] batch = new Experience[batchSize];
            double totalP = sumTree.totalPriority();
            double segment = totalP / batchSize;

            for (int i = 0; i < batchSize; i++) {
                double start = segment * i;
                double end = segment * (i + 1);
                double value = start + random.nextDouble() * (end - start);
                int idx = sumTree.sample(value) % experiences.size();
                batch[i] = experiences.get(idx);
            }
            return batch;
        }

        public void updatePriorities(int[] indices, double[] tdErrors) {
            for (int i = 0; i < indices.length; i++) {
                double priority = Math.pow(Math.abs(tdErrors[i]) + 1e-6, alpha);
                experiences.get(indices[i]).priority = priority;
                sumTree.updatePriority(indices[i], priority);
            }
        }

        public int size() {
            return experiences.size();
        }
    }

    private static class PERDQN {
        double[][][] qOnline;
        double[][][] qTarget;
        int[] bins;
        int numActions;

        public PERDQN(int[] bins, int numActions) {
            this.bins = bins;
            this.numActions = numActions;
            int size = 1;
            for (int b : bins) size *= b;
            qOnline = new double[size][numActions][1];
            qTarget = new double[size][numActions][1];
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

    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    private static class Experience {
        int[] state;
        int action;
        float reward;
        int[] nextState;
        boolean done;
    }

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
        System.out.println("Example 24: PER DQN (Prioritized Experience Replay)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("PER Benefits:");
        System.out.println("  - Samples important transitions more frequently");
        System.out.println("  - Uses TD error magnitude as priority");
        System.out.println("  - Faster learning, better sample efficiency");
        System.out.println();

        PERDQN dqn = new PERDQN(BINS, NUM_ACTIONS);
        PERBuffer buffer = new PERBuffer(10000, 0.6, 0.4);

        double learningRate = 0.1;
        double gamma = 0.99;
        double epsilon = 0.2;
        int batchSize = 64;

        int numEpisodes = 300;

        System.out.println("Training PER DQN...");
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
                    double[] qVals = new double[]{dqn.qOnline[stateIdx][0][0], dqn.qOnline[stateIdx][1][0]};

                    if (Math.random() < epsilon) {
                        action = env.getActionSpace().sample();
                    } else {
                        action = dqn.argmax(qVals);
                    }

                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    int nextStateIdx = stateToIndex(nextState);
                    double tdError = reward + gamma * dqn.maxQ(nextStateIdx) - qVals[action];
                    if (done) tdError = reward - qVals[action];

                    buffer.add(state, action, (float) reward, nextState, done, tdError);
                    totalReward += reward;

                    if (buffer.size() >= 500) {
                        PERBuffer.Experience[] batch = buffer.sample(batchSize);
                        for (PERBuffer.Experience exp : batch) {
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
            System.out.println("PER makes learning more efficient by focusing");
            System.out.println("on transitions that teach the most");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 24 Complete!");
    }
}
