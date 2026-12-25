/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.rl.stable_baselines3.common.running_mean_std;

import java.util.Arrays;

/**
 * Online running mean and variance calculation.
 *
 * <p>Mirrors the Python sb3 implementation: uses a parallel algorithm so two streams of data
 * can be merged with the correct combined statistics.</p>
 */
public class RunningMeanStd {

    private double[] mean;
    private double[] var;
    private double count;
    private final double epsilon;

    /**
     * @param epsilon small value added to {@code count} for numerical stability.
     * @param shape shape of the data stream's output.
     */
    public RunningMeanStd(double epsilon, int[] shape) {
        this.epsilon = epsilon;
        if (shape == null) shape = new int[0];
        this.mean = new double[totalSize(shape)];
        Arrays.fill(this.mean, 0.0);
        this.var = new double[this.mean.length];
        Arrays.fill(this.var, 1.0);
        this.count = epsilon;
    }

    public RunningMeanStd(int[] shape) {
        this(1e-4, shape);
    }

    private static int totalSize(int[] shape) {
        int total = 1;
        for (int s : shape) total *= s;
        return total;
    }

    /** Deep-copy the running statistics. */
    public RunningMeanStd copy() {
        RunningMeanStd r = new RunningMeanStd(new int[]{mean.length});
        r.mean = this.mean.clone();
        r.var = this.var.clone();
        r.count = this.count;
        return r;
    }

    /** Combine with another {@link RunningMeanStd} as if data were interleaved. */
    public void combine(RunningMeanStd other) {
        updateFromMoments(other.mean, other.var, other.count - epsilon);
    }

    /** Update the running stats with a single new sample vector (length == mean.length). */
    public void update(double[] arr) {
        if (arr == null || arr.length == 0) return;
        double[] batchMean = mean(arr);
        double[] batchVar = variance(arr, batchMean);
        updateFromMoments(batchMean, batchVar, 1);
    }

    /** Update with N samples stacked along axis 0 (rows of a 2-D {@code arr}). */
    public void update(double[][] arr) {
        if (arr == null || arr.length == 0) return;
        int n = arr.length;
        int d = arr[0].length;
        double[] batchMean = new double[d];
        for (int j = 0; j < d; j++) {
            double s = 0;
            for (int i = 0; i < n; i++) s += arr[i][j];
            batchMean[j] = s / n;
        }
        double[] batchVar = new double[d];
        for (int j = 0; j < d; j++) {
            double s = 0;
            for (int i = 0; i < n; i++) {
                double diff = arr[i][j] - batchMean[j];
                s += diff * diff;
            }
            batchVar[j] = s / n;
        }
        updateFromMoments(batchMean, batchVar, n);
    }

    /**
     * Combine existing running statistics with new ones from a batch of {@code batch_count}
     * samples. Implements the parallel algorithm described in Chan et al. 1979.
     */
    public void updateFromMoments(double[] batchMean, double[] batchVar, double batchCount) {
        if (batchMean.length != mean.length) {
            throw new IllegalArgumentException("Shape mismatch: " + batchMean.length + " vs " + mean.length);
        }
        double totCount = this.count + batchCount;
        double[] delta = new double[mean.length];
        for (int i = 0; i < mean.length; i++) delta[i] = batchMean[i] - mean[i];
        double[] newMean = new double[mean.length];
        double[] newVar = new double[mean.length];
        for (int i = 0; i < mean.length; i++) {
            newMean[i] = mean[i] + delta[i] * batchCount / totCount;
            double mA = var[i] * count;
            double mB = batchVar[i] * batchCount;
            double m2 = mA + mB + Math.pow(delta[i], 2) * count * batchCount / totCount;
            newVar[i] = m2 / totCount;
        }
        this.mean = newMean;
        this.var = newVar;
        this.count = totCount;
    }

    private static double[] mean(double[] arr) {
        double s = 0;
        for (double v : arr) s += v;
        return new double[]{s / arr.length};
    }

    private static double[] variance(double[] arr, double[] mean) {
        double s = 0;
        for (double v : arr) {
            double d = v - mean[0];
            s += d * d;
        }
        return new double[]{s / arr.length};
    }

    public double[] getMean() { return mean; }
    public double[] getVar() { return var; }
    public double getCount() { return count; }

    public void setMean(double[] m) { this.mean = m.clone(); }
    public void setVar(double[] v) { this.var = v.clone(); }
    public void setCount(double c) { this.count = c; }
}
