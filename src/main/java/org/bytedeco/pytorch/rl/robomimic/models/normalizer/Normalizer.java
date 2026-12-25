/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.models.normalizer.Normalizer.
 */
package org.bytedeco.pytorch.rl.robomimic.models.normalizer;

import java.util.HashMap;
import java.util.Map;

/**
 * Pure-Java port of robomimic's Welford-style normalizer. Tracks a
 * running mean and variance per named key and lets you standardize
 * observations on-the-fly.
 */
public final class Normalizer {

    private final Map<String, Stats> stats = new HashMap<>();
    private double defaultScale = 1.0e-6;

    public void record(String key, double[] v) {
        Stats s = stats.computeIfAbsent(key, k -> new Stats());
        for (double x : v) s.update(x);
    }

    /** Mean vector for {@code key}. Returns zeros if not yet seen. */
    public double[] mean(String key, int dim) {
        Stats s = stats.get(key);
        if (s == null || s.n == 0) return new double[dim];
        return new double[] { s.mean };
    }

    public double[] std(String key, int dim) {
        Stats s = stats.get(key);
        double stdev = (s == null || s.n == 0) ? 1.0 : Math.sqrt(s.var + 1e-8);
        double[] out = new double[dim];
        java.util.Arrays.fill(out, stdev);
        return out;
    }

    /** Apply {@code (x - mean) / std}. */
    public double[] normalize(String key, double[] v) {
        Stats s = stats.get(key);
        if (s == null || s.n == 0) return v.clone();
        double[] out = new double[v.length];
        double std = Math.sqrt(s.var + defaultScale);
        for (int i = 0; i < v.length; i++) out[i] = (v[i] - s.mean) / std;
        return out;
    }

    public double[] unnormalize(String key, double[] v) {
        Stats s = stats.get(key);
        if (s == null || s.n == 0) return v.clone();
        double[] out = new double[v.length];
        double std = Math.sqrt(s.var + defaultScale);
        for (int i = 0; i < v.length; i++) out[i] = v[i] * std + s.mean;
        return out;
    }

    public boolean has(String key) { return stats.containsKey(key); }

    private static final class Stats {
        long n = 0;
        double mean = 0.0;
        double m2 = 0.0;
        double var = 0.0;
        void update(double x) {
            n++;
            double delta = x - mean;
            mean += delta / n;
            m2 += delta * (x - mean);
            if (n > 1) var = m2 / (n - 1);
        }
    }
}