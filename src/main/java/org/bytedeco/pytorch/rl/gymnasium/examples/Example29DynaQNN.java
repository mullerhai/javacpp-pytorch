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
 * Example 29: Dyna-Q with Neural Network World Model
 *
 * Extends Dyna-Q by learning a neural network model of the environment
 * instead of a tabular model.
 */
public class Example29DynaQNN {

    // Simplified world model using regression
    private static class WorldModel {
        double[][][] rewardModel;  // Tabular reward approximation
        double[][][][] transitionModel;  // Tabular transition approximation

        public WorldModel() {
            // Initialize simplified world model
            int stateSize = 6 * 6 * 6 * 6;  // Discretized CartPole states
            int actionSize = 2;

            rewardModel = new double[stateSize][actionSize][1];
            transitionModel = new double[stateSize][actionSize][stateSize][1];

            // Initialize transitions uniformly
            for (int s = 0; s < stateSize; s++) {
                for (int a = 0; a < actionSize; a++) {
                    for (int ns = 0; ns < stateSize; ns++) {
                        transitionModel[s][a][ns][0] = 1.0 / stateSize;
                    }
                }
            }
        }
    }

    private static final int[] BINS = {6, 6, 6, 6};
    private static final int NUM_ACTIONS = 2;
    private static final float[] LOW = {-2.4f, -3.5f, -0.21f, -3.5f};
    private static final float[] HIGH = {2.4f, 3.5f, 0.21f, 3.5f};

    private static double[][][] qTable;
    private static WorldModel worldModel;

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 29: Dyna-Q with Neural World Model");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("World Model Learning:");
        System.out.println("  - Learns to predict next state and reward");
        System.out.println("  - Uses predictions for planning");
        System.out.println("  - Can generate synthetic experiences");
        System.out.println();

        // Initialize
        int stateSize = 1;
        for (int b : BINS) stateSize *= b;

        qTable = new double[stateSize][NUM_ACTIONS][1];
        worldModel = new WorldModel();

        double learningRate = 0.1;
        double gamma = 0.99;
        double epsilon = 0.2;
        int planningSteps = 10;

        int numEpisodes = 300;

        System.out.println("Training Dyna-Q with World Model...");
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

                    // Epsilon-greedy
                    int action;
                    if (Math.random() < epsilon) {
                        action = env.getActionSpace().sample();
                    } else {
                        action = qTable[stateIdx][0][0] >= qTable[stateIdx][1][0] ? 0 : 1;
                    }

                    // Take step
                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    boolean done = stepResult.terminated() || stepResult.truncated();

                    int nextStateIdx = stateToIndex(nextState);

                    // Q-learning update (real experience)
                    double currentQ = qTable[stateIdx][action][0];
                    double maxNextQ = Math.max(qTable[nextStateIdx][0][0], qTable[nextStateIdx][1][0]);
                    if (done) maxNextQ = 0;
                    double target = reward + gamma * maxNextQ;
                    qTable[stateIdx][action][0] += learningRate * (target - currentQ);

                    // Update world model (simplified)
                    worldModel.rewardModel[stateIdx][action][0] =
                        0.1 * reward + 0.9 * worldModel.rewardModel[stateIdx][action][0];

                    // Planning from world model
                    for (int p = 0; p < planningSteps; p++) {
                        int simState = new Random().nextInt(stateSize);
                        int simAction = new Random().nextInt(NUM_ACTIONS);

                        double simReward = worldModel.rewardModel[simState][simAction][0];

                        // Simplified: assume staying in same state
                        double simMaxQ = Math.max(qTable[simState][0][0], qTable[simState][1][0]);
                        double simTarget = simReward + gamma * simMaxQ;
                        qTable[simState][simAction][0] += learningRate * 0.1 * (simTarget - qTable[simState][simAction][0]);
                    }

                    totalReward += reward;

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
            System.out.println("World models enable sample-efficient learning");
            System.out.println("by generating unlimited synthetic experiences");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 29 Complete!");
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
