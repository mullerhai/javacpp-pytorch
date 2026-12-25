/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic's observation utilities.
 */
package org.bytedeco.pytorch.rl.robomimic.utils;

import java.util.*;

/**
 * Utility functions for handling observations.
 */
public final class ObsUtils {

    private ObsUtils() {}  // Utility class

    /**
     * Convert observation dict to flat array.
     * Stub implementation.
     *
     * @param obsDict Observation dictionary
     * @param obsKeys Keys to include
     * @return Flattened array
     */
    public static double[] dictToFlat(Map<String, Object> obsDict, List<String> obsKeys) {
        if (obsDict == null) {
            return new double[0];
        }
        List<String> keys = (obsKeys != null) ? obsKeys : new ArrayList<>(obsDict.keySet());
        int totalSize = 0;
        for (String key : keys) {
            Object val = obsDict.get(key);
            if (val instanceof double[]) {
                totalSize += ((double[]) val).length;
            } else if (val instanceof float[]) {
                totalSize += ((float[]) val).length;
            } else if (val instanceof int[]) {
                totalSize += ((int[]) val).length;
            }
        }
        double[] flat = new double[totalSize];
        int offset = 0;
        for (String key : keys) {
            Object val = obsDict.get(key);
            if (val instanceof double[]) {
                double[] arr = (double[]) val;
                System.arraycopy(arr, 0, flat, offset, arr.length);
                offset += arr.length;
            } else if (val instanceof float[]) {
                for (float f : (float[]) val) flat[offset++] = f;
            } else if (val instanceof int[]) {
                for (int i : (int[]) val) flat[offset++] = i;
            }
        }
        return flat;
    }

    /**
     * Compute the total dimension of observations from shapes.
     *
     * @param obsShapes Map of observation names to shapes
     * @return Total dimension
     */
    public static int computeObsDim(Map<String, int[]> obsShapes) {
        if (obsShapes == null || obsShapes.isEmpty()) {
            return 0;
        }

        int totalDim = 0;
        for (Map.Entry<String, int[]> entry : obsShapes.entrySet()) {
            int[] shape = entry.getValue();
            if (shape != null) {
                int prod = 1;
                for (int dim : shape) {
                    prod *= dim;
                }
                totalDim += prod;
            }
        }
        return totalDim;
    }

    /**
     * Flatten observation dict to single vector.
     *
     * @param obsDict Observation dictionary
     * @param obsKeys Keys to include (null for all)
     * @return Flattened observation
     */
    public static double[] flattenObs(Map<String, double[]> obsDict, String[] obsKeys) {
        if (obsDict == null) {
            return new double[0];
        }

        List<String> keys = (obsKeys != null) ? Arrays.asList(obsKeys) : new ArrayList<>(obsDict.keySet());
        
        // Calculate total size
        int totalSize = 0;
        for (String key : keys) {
            double[] arr = obsDict.get(key);
            if (arr != null) {
                totalSize += arr.length;
            }
        }

        double[] flat = new double[totalSize];
        int offset = 0;
        for (String key : keys) {
            double[] arr = obsDict.get(key);
            if (arr != null) {
                System.arraycopy(arr, 0, flat, offset, arr.length);
                offset += arr.length;
            }
        }

        return flat;
    }

    /**
     * Unflatten observation vector to dict.
     *
     * @param flat Flattened observation
     * @param obsShapes Target shapes for each key
     * @param obsKeys Keys to create
     * @return Observation dictionary
     */
    public static Map<String, double[]> unflattenObs(double[] flat, 
                                                    Map<String, int[]> obsShapes,
                                                    String[] obsKeys) {
        Map<String, double[]> result = new HashMap<>();
        
        if (obsKeys == null) {
            obsKeys = obsShapes.keySet().toArray(new String[0]);
        }

        int offset = 0;
        for (String key : obsKeys) {
            int[] shape = obsShapes.get(key);
            if (shape == null) continue;

            int size = 1;
            for (int dim : shape) {
                size *= dim;
            }

            double[] arr = new double[size];
            System.arraycopy(flat, offset, arr, 0, Math.min(size, flat.length - offset));
            result.put(key, arr);
            offset += size;
        }

        return result;
    }

    /**
     * Process raw observations from dataset.
     *
     * @param rawObs Raw observation dict
     * @param obsModality Modality for each key (e.g., "low_dim", "rgb")
     * @return Processed observations
     */
    public static Map<String, double[]> processObs(Map<String, Object> rawObs,
                                                  Map<String, String> obsModality) {
        Map<String, double[]> processed = new HashMap<>();

        for (Map.Entry<String, Object> entry : rawObs.entrySet()) {
            String key = entry.getKey();
            Object value = entry.getValue();

            if (value instanceof double[]) {
                processed.put(key, (double[]) value);
            } else if (value instanceof float[]) {
                float[] farr = (float[]) value;
                double[] darr = new double[farr.length];
                for (int i = 0; i < farr.length; i++) {
                    darr[i] = farr[i];
                }
                processed.put(key, darr);
            } else if (value instanceof int[]) {
                int[] iarr = (int[]) value;
                double[] darr = new double[iarr.length];
                for (int i = 0; i < iarr.length; i++) {
                    darr[i] = iarr[i];
                }
                processed.put(key, darr);
            }
            // For images, you'd need additional processing
        }

        return processed;
    }

    /**
     * Get observation encoder kwargs from config.
     *
     * @param encoderConfig Encoder configuration
     * @return Keyword arguments for encoder
     */
    public static Map<String, Object> obsEncoderKwargsFromConfig(Object encoderConfig) {
        Map<String, Object> kwargs = new HashMap<>();
        
        // Common encoder settings
        if (encoderConfig instanceof Map) {
            @SuppressWarnings("unchecked")
            Map<String, Object> config = (Map<String, Object>) encoderConfig;
            kwargs.put("obs_shape", config.get("obs_shape"));
            kwargs.put("feature_dim", config.get("feature_dim"));
            kwargs.put("encoder_type", config.get("encoder_type"));
        }

        return kwargs;
    }

    /**
     * Create default observation shapes for standard environments.
     *
     * @param obsType Type of observation (e.g., "LowDimPolicy", "RGBGoal")
     * @return Default shapes
     */
    public static Map<String, int[]> getDefaultObsShapes(String obsType) {
        Map<String, int[]> shapes = new HashMap<>();

        switch (obsType) {
            case "LowDimPolicy":
                shapes.put("obs", new int[]{41});  // Standard low-dim obs
                break;
            case "LowDimState":
                shapes.put("obs", new int[]{14});  // robot state
                break;
            case "RGBGoal":
                shapes.put("rgb_obs", new int[]{84, 84, 3});  // RGB image
                shapes.put("obs", new int[]{14});  // robot state
                break;
            case "RGBOnly":
                shapes.put("rgb_obs", new int[]{84, 84, 3});
                break;
            default:
                // Return empty
                break;
        }

        return shapes;
    }

    /**
     * Validate observation shapes match expected format.
     *
     * @param obsShapes Observation shapes
     * @throws IllegalArgumentException if invalid
     */
    public static void validateObsShapes(Map<String, int[]> obsShapes) {
        if (obsShapes == null || obsShapes.isEmpty()) {
            throw new IllegalArgumentException("obsShapes cannot be null or empty");
        }

        for (Map.Entry<String, int[]> entry : obsShapes.entrySet()) {
            String key = entry.getKey();
            int[] shape = entry.getValue();

            if (shape == null || shape.length == 0) {
                throw new IllegalArgumentException("Invalid shape for key: " + key);
            }

            for (int dim : shape) {
                if (dim <= 0) {
                    throw new IllegalArgumentException(
                        "Invalid dimension in shape for key " + key + ": " + Arrays.toString(shape));
                }
            }
        }
    }
}
