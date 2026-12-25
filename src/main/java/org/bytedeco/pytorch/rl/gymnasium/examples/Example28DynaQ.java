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
 * Example 28: Dyna-Q (Model-Based RL with Planning)
 *
 * Dyna-Q combines Q-learning with learning a model of the environment.
 * It uses the model to simulate additional experiences for planning.
 */
public class Example28DynaQ {

    private static final int POS_BINS = 20;
    private static final int VEL_BINS = 20;
    private static final int NUM_ACTIONS = 3;

    // Q-table
    private static double[][][] qTable;

    // Model: state, action -> (reward, next_state)
    private static class ModelEntry {
        float reward;
        int[] nextState;
    }
    private static ModelEntry[][][] model;

    private static final double LEARNING_RATE = 0.1;
    private static final double GAMMA = 0.99;
    private static double EPSILON = 0.3;
    private static final int PLANNING_STEPS = 10;

    private static final float POS_MIN = -1.2f;
    private static final float POS_MAX = 0.6f;
    private static final float VEL_MIN = -0.07f;
    private static final float VEL_MAX = 0.07f;

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("Example 28: Dyna-Q (Model-Based RL with Planning)");
        System.out.println("=".repeat(60));
        System.out.println();

        System.out.println("Dyna-Q Algorithm:");
        System.out.println("  1. Real interaction: Q-learning from actual experience");
        System.out.println("  2. Model learning: learn environment dynamics");
        System.out.println("  3. Planning: simulate experiences from model");
        System.out.println("  4. Q-learning from simulated experiences");
        System.out.println();

        // Initialize
        qTable = new double[POS_BINS][VEL_BINS][NUM_ACTIONS];
        model = new ModelEntry[POS_BINS][VEL_BINS][NUM_ACTIONS];
        for (int p = 0; p < POS_BINS; p++) {
            for (int v = 0; v < VEL_BINS; v++) {
                for (int a = 0; a < NUM_ACTIONS; a++) {
                    model[p][v][a] = new ModelEntry();
                }
            }
        }

        int numEpisodes = 5000;
        int maxSteps = 500;
        int goalsReached = 0;

        System.out.println("Training Dyna-Q...");
        System.out.println("-".repeat(50));

        try (Env<float[], Integer> env = Gymnasium.make("MountainCar-v0")) {
            for (int episode = 0; episode < numEpisodes; episode++) {
                ObsResult<float[]> result = env.reset(episode, null);
                int[] state = discretize(result.observation());
                boolean done = false;
                int steps = 0;

                while (!done && steps < maxSteps) {
                    steps++;

                    // Epsilon-greedy action
                    int action;
                    if (Math.random() < EPSILON) {
                        action = (int) (Math.random() * NUM_ACTIONS);
                    } else {
                        action = argmaxQ(state);
                    }

                    // Take step
                    StepResult<float[]> stepResult = env.step(action);
                    int[] nextState = discretize(stepResult.observation());
                    double reward = stepResult.reward();
                    done = stepResult.terminated();

                    // Q-learning update (real experience)
                    int sIdx = stateIndex(state);
                    int nsIdx = stateIndex(nextState);
                    qTable[state[0]][state[1]][action] += LEARNING_RATE *
                        (reward + GAMMA * maxQ(nextState) - qTable[state[0]][state[1]][action]);

                    // Learn model
                    model[state[0]][state[1]][action].reward = (float) reward;
                    model[state[0]][state[1]][action].nextState = nextState;

                    // Planning: simulate from model
                    for (int p = 0; p < PLANNING_STEPS; p++) {
                        // Random state-action pair from model
                        int rp = new Random().nextInt(POS_BINS);
                        int rv = new Random().nextInt(VEL_BINS);
                        int ra = new Random().nextInt(NUM_ACTIONS);

                        ModelEntry m = model[rp][rv][ra];
                        if (m.nextState != null) {
                            double simulatedReward = m.reward;
                            int[] simulatedNext = m.nextState;

                            qTable[rp][rv][ra] += LEARNING_RATE *
                                (simulatedReward + GAMMA * maxQ(simulatedNext) - qTable[rp][rv][ra]);
                        }
                    }

                    state = nextState;
                }

                if (done) goalsReached++;

                EPSILON = Math.max(0.01, EPSILON * 0.999);

                if ((episode + 1) % 1000 == 0) {
                    System.out.printf("Episode %5d | Steps: %3d | Goals: %d | Epsilon: %.3f%n",
                        episode + 1, steps, goalsReached, EPSILON);
                }
            }

            System.out.println("-".repeat(50));
            System.out.println();
            System.out.println("Dyna-Q uses model-based planning to accelerate learning");
            System.out.println("By simulating experiences, it learns more from each interaction");

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
        }

        System.out.println();
        System.out.println("Example 28 Complete!");
    }

    private static int[] discretize(float[] obs) {
        float pos = obs[0];
        float vel = obs[1];

        int posBin = (int) Math.round((pos - POS_MIN) / (POS_MAX - POS_MIN) * (POS_BINS - 1));
        posBin = Math.max(0, Math.min(POS_BINS - 1, posBin));

        int velBin = (int) Math.round((vel - VEL_MIN) / (VEL_MAX - VEL_MIN) * (VEL_BINS - 1));
        velBin = Math.max(0, Math.min(VEL_BINS - 1, velBin));

        return new int[]{posBin, velBin};
    }

    private static int stateIndex(int[] state) {
        return state[0] * VEL_BINS + state[1];
    }

    private static int argmaxQ(int[] state) {
        int best = 0;
        double bestQ = qTable[state[0]][state[1]][0];
        for (int a = 1; a < NUM_ACTIONS; a++) {
            if (qTable[state[0]][state[1]][a] > bestQ) {
                bestQ = qTable[state[0]][state[1]][a];
                best = a;
            }
        }
        return best;
    }

    private static double maxQ(int[] state) {
        double maxQ = qTable[state[0]][state[1]][0];
        for (int a = 1; a < NUM_ACTIONS; a++) {
            maxQ = Math.max(maxQ, qTable[state[0]][state[1]][a]);
        }
        return maxQ;
    }
}
