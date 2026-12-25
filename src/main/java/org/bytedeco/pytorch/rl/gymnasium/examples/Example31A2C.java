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
 * Example 31: A2C (Synchronous Advantage Actor-Critic)
 *
 * A2C combines policy gradient (actor) with value function (critic).
 * Uses TD error for more efficient learning than Monte Carlo.
 */
public class Example31A2C {

    private static class ActorCritic {
        double[][] policyTable;  // Actor
        double[][] valueTable;    // Critic

        public ActorCritic(int stateSize, int numActions) {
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

    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 31: A2C (Advantage Actor-Critic)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("A2C Algorithm:");
        System.out.println("  - Actor: policy network, selects actions");
        System.out.println("  - Critic: value network, estimates state value");
        System.out.println("  - TD error: reward + gamma * V(s') - V(s)");
        System.out.println("  - More efficient than REINFORCE (TD vs MC)");
        System.out.println();

        int stateSize = 1;
        for (int b : BINS) stateSize *= b;

        ActorCritic ac = new ActorCritic(stateSize, NUM_ACTIONS);

        double policy_lr = 0.01;
        double value_lr = 0.1;
        double gamma = 0.99;

        int numEpisodes = 500;

        System.out.println("Training A2C...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("CartPole-v1")) {
            double[] recentRewards = new double[100];
            int recentIdx = 0;

            for (int episode = 0; episode < numEpisodes; episode++) {
                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                int stateIdx = stateToIndex(state);

                double episodeReward = 0;
                int steps = 0;

                while (steps < 500) {
                    steps++;

                    // Actor: sample action
                    int action = ac.sampleAction(stateIdx);

                    // Environment step
                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    int nextStateIdx = stateToIndex(nextState);
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    episodeReward += reward;

                    // TD error: advantage = r + gamma * V(s') - V(s)
                    double currentV = ac.valueTable[stateIdx][0];
                    double targetV;
                    if (done) {
                        targetV = reward;  // Terminal
                    } else {
                        targetV = reward + gamma * ac.valueTable[nextStateIdx][0];
                    }
                    double tdError = targetV - currentV;

                    // Update Critic (value function)
                    ac.valueTable[stateIdx][0] += value_lr * tdError;

                    // Update Actor (policy)
                    for (int a = 0; a < NUM_ACTIONS; a++) {
                        double grad = a == action ? tdError : 0;
                        ac.policyTable[stateIdx][a] += policy_lr * grad;
                    }

                    if (done) break;
                    state = nextState;
                    stateIdx = nextStateIdx;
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
            System.out.println("A2C combines benefits of both policy and value methods");
            System.out.println("TD learning is more sample-efficient than MC");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 31 Complete!");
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
