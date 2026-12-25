/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's Distributional Q-network (C51).
 *
 * Outputs a distribution over Q-values using categorical distribution.
 */
package org.bytedeco.pytorch.rl.robomimic.models.value_nets;

import java.util.*;

import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;
import org.bytedeco.pytorch.rl.robomimic.utils.ObsUtils;

/**
 * Distributional Q-network (C51).
 *
 * <p>
 * Outputs a distribution over Q-values using categorical distribution
 * (Bellemare et al., 2017).
 */
public class DistributionalActionValueNetwork {

    /** Number of atoms */
    public final int numAtoms;

    /** Value support range */
    public final double vMin;
    public final double vMax;

    /** Support spacing */
    public final double supportStep;

    /** Value support */
    public final double[] support;

    /** Q-network */
    private final SimpleMlp mlp;

    /** Observation shapes */
    private final Map<String, int[]> obsShapes;

    /** Action dimension */
    private final int actionDim;

    /**
     * Create a distributional action-value network.
     *
     * @param obsShapes Observation shapes
     * @param actionDim Action dimension
     * @param layerDims Hidden layer dimensions
     * @param numAtoms Number of atoms in distribution
     * @param vMin Minimum value
     * @param vMax Maximum value
     * @param seed Random seed
     */
    public DistributionalActionValueNetwork(Map<String, int[]> obsShapes, int actionDim,
                                            int[] layerDims, int numAtoms,
                                            double vMin, double vMax, long seed) {
        this.obsShapes = obsShapes;
        this.actionDim = actionDim;
        this.numAtoms = numAtoms;
        this.vMin = vMin;
        this.vMax = vMax;
        this.supportStep = (vMax - vMin) / (numAtoms - 1);

        // Create support
        this.support = new double[numAtoms];
        for (int i = 0; i < numAtoms; i++) {
            support[i] = vMin + i * supportStep;
        }

        // Calculate input dimension
        int inputDim = ObsUtils.computeObsDim(obsShapes) + actionDim;

        // Create MLP with output dimension: actionDim * numAtoms
        this.mlp = new SimpleMlp(inputDim, layerDims, actionDim * numAtoms, seed);
    }

    /**
     * Get distribution over Q-values for each action.
     *
     * @param obs Observation
     * @param action Action
     * @return Distribution probabilities [action][atom]
     */
    public double[][] getDistribution(double[] obs, double[] action) {
        double[] input = new double[obs.length + action.length];
        System.arraycopy(obs, 0, input, 0, obs.length);
        System.arraycopy(action, 0, input, obs.length, action.length);

        double[] logits = mlp.forward(input);

        // Apply softmax to get probabilities
        double[][] probs = new double[actionDim][numAtoms];
        for (int a = 0; a < actionDim; a++) {
            // Compute softmax for this action
            double maxLogit = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < numAtoms; i++) {
                maxLogit = Math.max(maxLogit, logits[a * numAtoms + i]);
            }

            double sum = 0;
            for (int i = 0; i < numAtoms; i++) {
                probs[a][i] = Math.exp(logits[a * numAtoms + i] - maxLogit);
                sum += probs[a][i];
            }

            // Normalize
            for (int i = 0; i < numAtoms; i++) {
                probs[a][i] /= sum;
            }
        }

        return probs;
    }

    /**
     * Get expected Q-value for each action.
     *
     * @param obs Observation
     * @param action Action
     * @return Expected Q-values
     */
    public double[] getExpectedValue(double[] obs, double[] action) {
        double[][] probs = getDistribution(obs, action);
        double[] expected = new double[actionDim];

        for (int a = 0; a < actionDim; a++) {
            double sum = 0;
            for (int i = 0; i < numAtoms; i++) {
                sum += probs[a][i] * support[i];
            }
            expected[a] = sum;
        }

        return expected;
    }

    /**
     * Get weights.
     */
    public double[] getWeights() {
        return mlp.getWeights();
    }

    /**
     * Set weights.
     */
    public void setWeights(double[] weights) {
        mlp.setWeights(weights);
    }
}
