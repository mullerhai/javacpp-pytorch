/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's State Value Network (V-network).
 */
package org.bytedeco.pytorch.rl.robomimic.models.value_nets;

import java.util.*;

import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;
import org.bytedeco.pytorch.rl.robomimic.utils.ObsUtils;

/**
 * State-Value Network (V-network).
 *
 * <p>
 * Takes only observation as input, outputs state value estimate.
 */
public class StateValueNetwork {

    /** MLP network */
    private final SimpleMlp mlp;

    /** Observation shapes */
    private final Map<String, int[]> obsShapes;

    /** Input dimension */
    private final int inputDim;

    /**
     * Create a state-value network.
     *
     * @param obsShapes Observation shapes
     * @param layerDims Hidden layer dimensions
     * @param seed Random seed
     */
    public StateValueNetwork(Map<String, int[]> obsShapes, int[] layerDims, long seed) {
        this.obsShapes = obsShapes;

        // Calculate input dimension
        this.inputDim = ObsUtils.computeObsDim(obsShapes);

        // Create MLP
        this.mlp = new SimpleMlp(inputDim, layerDims, 1, seed);
    }

    /**
     * Forward pass.
     *
     * @param obs Observation
     * @return State value estimate
     */
    public double[] forward(double[] obs) {
        return mlp.forward(obs);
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

    /**
     * Get input dimension.
     */
    public int getInputDim() {
        return inputDim;
    }
}
