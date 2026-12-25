/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's Action Value Network (Q-network).
 *
 * Takes observation and action as input, outputs Q-value.
 */
package org.bytedeco.pytorch.rl.robomimic.models.value_nets;

import java.util.*;

/**
 * Action-Value Network (Q-network).
 *
 * <p>
 * Takes observation and action as input, outputs Q-value.
 */
public class ActionValueNetwork extends ValueNetwork {

    /** Value bounds (for clipping) */
    private final double[] valueBounds;

    /**
     * Create an action-value network.
     *
     * @param obsShapes Observation shapes
     * @param actionDim Action dimension
     * @param layerDims Hidden layer dimensions
     * @param valueBounds Value bounds [min, max]
     * @param seed Random seed
     */
    public ActionValueNetwork(Map<String, int[]> obsShapes, int actionDim,
                             int[] layerDims, double[] valueBounds, long seed) {
        super(obsShapes, actionDim, layerDims, seed);
        this.valueBounds = valueBounds;
    }

    /**
     * Create an action-value network without bounds.
     */
    public ActionValueNetwork(Map<String, int[]> obsShapes, int actionDim,
                             int[] layerDims, long seed) {
        this(obsShapes, actionDim, layerDims, null, seed);
    }

    @Override
    public double[] forward(double[] obs, double[] action) {
        // Concatenate observation and action
        double[] input = new double[obs.length + action.length];
        System.arraycopy(obs, 0, input, 0, obs.length);
        System.arraycopy(action, 0, input, obs.length, action.length);

        double[] output = mlp.forward(input);

        // Clip to bounds if specified
        if (valueBounds != null && valueBounds.length >= 2) {
            output[0] = Math.max(valueBounds[0], Math.min(valueBounds[1], output[0]));
        }

        return output;
    }

    /**
     * Get value bounds.
     */
    public double[] getValueBounds() {
        return valueBounds;
    }
}
