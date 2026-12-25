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
 * Example 30: REINFORCE with Baseline (Monte Carlo Policy Gradient)
 *
 * REINFORCE is a Monte Carlo policy gradient algorithm that updates policy
 * parameters using sampled returns. Adding a baseline reduces variance.
 */
public class Example30REINFORCE {

    // Simplified policy: state -> action probabilities
    private static class Policy {
        double[][] policyTable;  // [state][action] -> log probability
        double[][] valueTable;   // [state] -> state value (baseline)

        public Policy(int stateSize, int numActions) {
            policyTable = new double[stateSize][numActions];
            valueTable = new double[stateSize][1];

            // Initialize uniformly
            for (int s = 0; s < stateSize; s++) {
                for (int a = 0; a < numActions; a++) {
                    policyTable[s][a] = 0.0;  // Will be softmax'd
                }
            }
        }

        public int sampleAction(int stateIdx) {
            // Softmax policy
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
            double sum = 0;
            for (int i = 0; i < logits.length; i++) {
                exp[i] = Math.exp(logits[i]);
                sum += exp[i];
            }
            for (int i = 0; i < exp.length; i++) {
                exp[i] /= sum;
            }
            return exp;
        }

        public double entropy(int stateIdx) {
            double[] probs = softmax(policyTable[stateIdx]);
            double h = 0;
            for (double p : probs) {
                if (p > 0) h -= p * Math.log(p);
            }
            return h;
        }
    }

    // Trajectory storage
    private static class Trajectory {
        int[] states;
        int[] actions;
        double[] rewards;

        public Trajectory(int capacity) {
            states = new int[capacity];
            actions = new int[capacity];
            rewards = new double[capacity];
        }
    }

    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 30: REINFORCE with Baseline");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("REINFORCE Algorithm:");
        System.out.println("  - Policy gradient: gradient = log_prob(action) * return");
        System.out.println("  - Baseline: subtract state value to reduce variance");
        System.out.println("  - Monte Carlo: uses full episode return");
        System.out.println();

        int stateSize = 1;
        for (int b : BINS) stateSize *= b;

        Policy policy = new Policy(stateSize, NUM_ACTIONS);

        double policy_lr = 0.01;
        double value_lr = 0.1;
        double gamma = 0.99;

        int numEpisodes = 500;
        int maxSteps = 500;

        System.out.println("Training REINFORCE with Baseline...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                // Collect trajectory
                Trajectory traj = new Trajectory(maxSteps);
                int trajLen = 0;

                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());

                double episodeReward = 0;
                for (int step = 0; step < maxSteps; step++) {
                    int stateIdx = stateToIndex(state);

                    // Sample action from policy
                    int action = policy.sampleAction(stateIdx);

                    // Take step
                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    // Store
                    traj.states[trajLen] = stateIdx;
                    traj.actions[trajLen] = action;
                    traj.rewards[trajLen] = reward;
                    trajLen++;

                    episodeReward += reward;

                    if (done) break;
                    state = nextState;
                }

                // Compute returns and update policy
                double[] returns = new double[trajLen];
                double G = 0;
                for (int t = trajLen - 1; t >= 0; t--) {
                    G = traj.rewards[t] + gamma * G;
                    returns[t] = G;
                }

                // Update policy and value function
                for (int t = 0; t < trajLen; t++) {
                    int sIdx = traj.states[t];
                    int a = traj.actions[t];
                    double Gt = returns[t];

                    // Advantage = return - baseline
                    double advantage = Gt - policy.valueTable[sIdx][0];

                    // Update baseline (value function)
                    policy.valueTable[sIdx][0] += value_lr * advantage;

                    // Update policy (policy gradient)
                    // Simplified: increase log_prob of selected action proportional to advantage
                    for (int aa = 0; aa < NUM_ACTIONS; aa++) {
                        double target = aa == a ? advantage : -0.01 * policy.entropy(sIdx);
                        policy.policyTable[sIdx][aa] += policy_lr * target;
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
            System.out.println("REINFORCE is a foundational policy gradient algorithm");
            System.out.println("Baseline subtraction greatly reduces variance");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 30 Complete!");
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
