/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's Value Networks.
 *
 * Base class for value networks.
 */
package org.bytedeco.pytorch.rl.robomimic.models.value_nets;

import java.util.*;

import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;

/**
 * Base class for value networks.
 */
public abstract class ValueNetwork {

    /** Network layers */
    protected final int[] layerDims;

    /** Network seed */
    protected final long seed;

    /** MLP network */
    protected final SimpleMlp mlp;

    /** Observation shapes */
    protected final Map<String, int[]> obsShapes;

    /** Action dimension */
    protected final int actionDim;

    /**
     * Create a value network.
     *
     * @param obsShapes Observation shapes (name -> dimensions)
     * @param actionDim Action dimension
     * @param layerDims Hidden layer dimensions
     * @param seed Random seed
     */
    protected ValueNetwork(Map<String, int[]> obsShapes, int actionDim,
                          int[] layerDims, long seed) {
        this.obsShapes = obsShapes;
        this.actionDim = actionDim;
        this.layerDims = layerDims.clone();
        this.seed = seed;

        // Calculate input dimension
        int inputDim = calculateInputDim(obsShapes, actionDim);

        // Create MLP
        this.mlp = new SimpleMlp(inputDim, layerDims, 1, seed);
    }

    /**
     * Calculate input dimension from observation shapes.
     */
    protected int calculateInputDim(Map<String, int[]> obsShapes, int actionDim) {
        int dim = 0;
        for (Map.Entry<String, int[]> entry : obsShapes.entrySet()) {
            int[] shape = entry.getValue();
            if (shape != null) {
                int prod = 1;
                for (int d : shape) {
                    prod *= d;
                }
                dim += prod;
            }
        }
        return dim + actionDim;
    }

    /**
     * Forward pass.
     *
     * @param obs Observation
     * @param action Action
     * @return Value estimate
     */
    public abstract double[] forward(double[] obs, double[] action);

    /**
     * Get network weights.
     */
    public double[] getWeights() {
        return mlp.getWeights();
    }

    /**
     * Set network weights.
     */
    public void setWeights(double[] weights) {
        mlp.setWeights(weights);
    }

    /**
     * Get the underlying MLP.
     */
    public SimpleMlp getMlp() {
        return mlp;
    }
}
