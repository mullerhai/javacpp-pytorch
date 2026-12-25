/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.utils.action_utils.
 */
package org.bytedeco.pytorch.rl.robomimic.utils;

/** Pure-Java port of robomimic.utils.action_utils. */
public final class ActionUtils {

    private ActionUtils() {}

    /** Return the dimensionality of a (B, ..., action_dim) action array. */
    public static int actionDim(double[] action) {
        return action.length;
    }

    /** Return the dimensionality of a 2-D (T, action_dim) action array. */
    public static int actionDim(double[][] actions) {
        return actions.length == 0 ? 0 : actions[0].length;
    }

    /** Clamp each action component to [-maxAbs, +maxAbs]. */
    public static double[] clip(double[] action, double maxAbs) {
        double[] out = new double[action.length];
        for (int i = 0; i < action.length; i++) {
            double v = action[i];
            if (v >  maxAbs) v =  maxAbs;
            if (v < -maxAbs) v = -maxAbs;
            out[i] = v;
        }
        return out;
    }

    /** Linear scale: action in [low, high] -> [-1, 1]. */
    public static double[] toTanh(double[] action, double[] low, double[] high) {
        double[] out = new double[action.length];
        for (int i = 0; i < action.length; i++) {
            double center = 0.5 * (low[i] + high[i]);
            double half   = 0.5 * (high[i] - low[i]);
            out[i] = (action[i] - center) / half;
        }
        return out;
    }

    public static double[] fromTanh(double[] action, double[] low, double[] high) {
        double[] out = new double[action.length];
        for (int i = 0; i < action.length; i++) {
            double center = 0.5 * (low[i] + high[i]);
            double half   = 0.5 * (high[i] - low[i]);
            out[i] = action[i] * half + center;
        }
        return out;
    }
}