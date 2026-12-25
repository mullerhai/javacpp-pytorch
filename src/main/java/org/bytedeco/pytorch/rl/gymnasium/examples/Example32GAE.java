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
 * Example 32: GAE (Generalized Advantage Estimation) with A2C
 *
 * GAE provides a biased but low-variance estimate of the advantage function.
 * It balances between Monte Carlo and TD learning.
 */
public class Example32GAE {

    private static class GAEAgent {
        double[][] policyTable;
        double[][] valueTable;

        public GAEAgent(int stateSize, int numActions) {
            policyTable = new double[stateSize][numActions];
            valueTable = new double[stateSize][1];
        }

        public int sampleAction(int stateIdx) {
            double[] probs = softmax(policyTable[stateIdx]);
            double r = new Random().nextDouble();
            double cumsum = 0;
            for (int a = 0; a < probs.length; a++) {
                cumsum += probs[a];
                if (r <= cumsum) return a;
            }
            return probs.length - 1;
        }

        public double[] softmax(double[] logits) {
            double[] exp = new double[logits.length];
            double maxLogit = Double.NEGATIVE_INFINITY;
            for (double l : logits) {
                if (l > maxLogit) maxLogit = l;
            }
            double sum = 0;
            for (int i = 0; i < logits.length; i++) {
                exp[i] = Math.exp(logits[i] - maxLogit);
                sum += exp[i];
            }
            for (int i = 0; i < exp.length; i++) {
                exp[i] /= sum;
            }
            return exp;
        }
    }

    private static class Trajectory {
        int[] states;
        int[] actions;
        double[] rewards;
        double[] values;
        double[] dones;

        public Trajectory(int capacity) {
            states = new int[capacity];
            actions = new int[capacity];
            rewards = new double[capacity];
            values = new double[capacity];
            dones = new double[capacity];
        }
    }

    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 32: GAE (Generalized Advantage Estimation)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("GAE Algorithm:");
        System.out.println("  - GAE(lambda): balances bias and variance");
        System.out.println("  - lambda=0: TD(0), high bias, low variance");
        System.out.println("  - lambda=1: MC, low bias, high variance");
        System.out.println("  - Formula: A_t = sum_{k=0}^{n-1} (gamma*lambda)^k * delta_{t+k}");
        System.out.println();

        int stateSize = 1;
        for (int b : BINS) stateSize *= b;

        GAEAgent agent = new GAEAgent(stateSize, NUM_ACTIONS);

        double policy_lr = 0.01;
        double value_lr = 0.1;
        double gamma = 0.99;
        double lambda = 0.95;  // GAE lambda parameter

        int numEpisodes = 500;

        System.out.println("Training with GAE...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                Trajectory traj = new Trajectory(500);
                int trajLen = 0;

                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                int stateIdx = stateToIndex(state);

                double episodeReward = 0;

                // Collect trajectory
                while (trajLen < 500) {
                    int action = agent.sampleAction(stateIdx);
                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    int nextStateIdx = stateToIndex(nextState);
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    traj.states[trajLen] = stateIdx;
                    traj.actions[trajLen] = action;
                    traj.rewards[trajLen] = reward;
                    traj.values[trajLen] = agent.valueTable[stateIdx][0];
                    traj.dones[trajLen] = done ? 1.0 : 0.0;
                    trajLen++;

                    episodeReward += reward;

                    if (done) break;
                    state = nextState;
                    stateIdx = nextStateIdx;
                }

                // Compute GAE advantages
                double[] advantages = new double[trajLen];
                double lastValue = 0;  // V(s_T)
                double gae = 0;

                for (int t = trajLen - 1; t >= 0; t--) {
                    double delta;
                    if (t == trajLen - 1) {
                        delta = traj.rewards[t] - traj.values[t];
                    } else {
                        delta = traj.rewards[t] + gamma * traj.values[t + 1] - traj.values[t];
                    }

                    gae = delta + gamma * lambda * gae * (1.0 - traj.dones[t]);
                    advantages[t] = gae;
                }

                // Update policy and value
                for (int t = 0; t < trajLen; t++) {
                    int sIdx = traj.states[t];
                    int a = traj.actions[t];
                    double advantage = advantages[t];

                    // Update value function
                    double targetV = traj.values[t] + value_lr * advantage;
                    agent.valueTable[sIdx][0] = targetV;

                    // Update policy
                    for (int aa = 0; aa < NUM_ACTIONS; aa++) {
                        double grad = aa == a ? advantage : 0;
                        agent.policyTable[sIdx][aa] += policy_lr * grad;
                    }
                }

                recentRewards[recentIdx % 100] = episodeReward;
                recentIdx++;

                if ((episode + 1) % 50 == 0) {
                    double avgReward = 0;
                    for (double r : recentRewards) avgReward += r;
                    avgReward /= 100;
                    System.out.printf("Episode %4d | Reward: %6.1f | Avg: %6.1f%n",
                        episode + 1, episodeReward, avgReward);
                }
            }

            System.out.println("-".repeat(50));
            System.out.println();
            System.out.println("GAE provides a principled way to balance bias and variance");
            System.out.println("lambda=0.95 is a common default for most tasks");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 32 Complete!");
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
        return (((state[0] * BINS[1] + state[1]) * BINS[2] + state[2]) * BINS[3] + state[3]);
    }
}
