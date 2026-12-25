/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's Double Action Value Network.
 *
 * Contains two Q-networks for addressing overestimation bias.
 */
package org.bytedeco.pytorch.rl.robomimic.models.value_nets;

import java.util.*;

/**
 * Double Action-Value Network (Twin Q-networks).
 *
 * <p>
 * Contains two Q-networks for addressing overestimation bias
 * (TD3 technique). Uses the minimum Q-value for target computation.
 */
public class DoubleActionValueNetwork {

    /** First Q-network */
    private final ActionValueNetwork q1;

    /** Second Q-network */
    private final ActionValueNetwork q2;

    /** Observation shapes */
    private final Map<String, int[]> obsShapes;

    /** Action dimension */
    private final int actionDim;

    /**
     * Create a double action-value network.
     *
     * @param obsShapes Observation shapes
     * @param actionDim Action dimension
     * @param layerDims Hidden layer dimensions
     * @param valueBounds Value bounds
     * @param seed Random seed
     */
    public DoubleActionValueNetwork(Map<String, int[]> obsShapes, int actionDim,
                                   int[] layerDims, double[] valueBounds, long seed) {
        this.obsShapes = obsShapes;
        this.actionDim = actionDim;

        this.q1 = new ActionValueNetwork(obsShapes, actionDim, layerDims, valueBounds, seed);
        this.q2 = new ActionValueNetwork(obsShapes, actionDim, layerDims, valueBounds, seed + 1);
    }

    /**
     * Forward pass through both networks.
     *
     * @param obs Observation
     * @param action Action
     * @return Array [Q1, Q2]
     */
    public double[] forwardBoth(double[] obs, double[] action) {
        double[] q1Value = q1.forward(obs, action);
        double[] q2Value = q2.forward(obs, action);
        return new double[]{q1Value[0], q2Value[0]};
    }

    /**
     * Forward pass returning minimum Q-value.
     *
     * @param obs Observation
     * @param action Action
     * @return Minimum Q-value
     */
    public double forwardMin(double[] obs, double[] action) {
        double[] q1Value = q1.forward(obs, action);
        double[] q2Value = q2.forward(obs, action);
        return Math.min(q1Value[0], q2Value[0]);
    }

    /**
     * Forward pass returning first Q-value.
     */
    public double forwardQ1(double[] obs, double[] action) {
        return q1.forward(obs, action)[0];
    }

    /**
     * Get Q1 network.
     */
    public ActionValueNetwork getQ1() {
        return q1;
    }

    /**
     * Get Q2 network.
     */
    public ActionValueNetwork getQ2() {
        return q2;
    }

    /**
     * Get weights from both networks.
     */
    public double[][] getAllWeights() {
        return new double[][]{q1.getWeights(), q2.getWeights()};
    }

    /**
     * Set weights for both networks.
     */
    public void setAllWeights(double[][] weights) {
        if (weights.length >= 1) {
            q1.setWeights(weights[0]);
        }
        if (weights.length >= 2) {
            q2.setWeights(weights[1]);
        }
    }
}
