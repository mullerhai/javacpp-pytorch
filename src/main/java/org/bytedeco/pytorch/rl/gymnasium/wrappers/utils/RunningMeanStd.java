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
package org.bytedeco.pytorch.rl.gymnasium.wrappers.utils;

import java.util.Arrays;

/**
 * Tracks the mean, variance and count of values.
 *
 * <h2>★ Python parity ★</h2>
 *
 * <p>Direct port of {@code gymnasium/wrappers/utils.py} {@code class RunningMeanStd}:</p>
 *
 * <pre>{@code
 * class RunningMeanStd:
 *     def __init__(self, epsilon=1e-4, shape=(), dtype=np.float64):
 *         self.mean = np.zeros(shape, dtype=dtype)
 *         self.var = np.ones(shape, dtype=dtype)
 *         self.count = epsilon
 *
 *     def update(self, x):
 *         batch_mean = np.mean(x, axis=0)
 *         batch_var = np.var(x, axis=0)
 *         batch_count = x.shape[0]
 *         self.update_from_moments(batch_mean, batch_var, batch_count)
 *
 *     def update_from_moments(self, batch_mean, batch_var, batch_count):
 *         self.mean, self.var, self.count = update_mean_var_count_from_moments(
 *             self.mean, self.var, self.count, batch_mean, batch_var, batch_count
 *         )
 * }</pre>
 *
 * <p>The parallel variance algorithm is the one referenced by upstream:
 * <a href="https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm">
 * Algorithms for calculating variance</a>.</p>
 *
 * <p>The variance is a <i>population</i> variance (NumPy's default {@code ddof=0}),
 * and the update is the Chan et al. pairwise merge, which keeps the accumulated
 * moments numerically stable over long rollouts.</p>
 */
public class RunningMeanStd {

    /** The running mean, with {@code shape} elements. */
    private double[] mean;

    /** The running variance, with {@code shape} elements. */
    private double[] var;

    /** The running sample count. */
    private double count;

    /** The shape of the tracked statistics. */
    private final long[] shape;

    /**
     * Create a running mean / variance tracker.
     *
     * @param epsilon the initial count (upstream default {@code 1e-4})
     * @param shape the shape of the tracked statistics
     */
    public RunningMeanStd(double epsilon, long[] shape) {
        this.shape = shape == null ? new long[0] : shape.clone();
        int size = 1;
        for (long s : this.shape) {
            size *= (int) s;
        }
        this.mean = new double[size];
        this.var = new double[size];
        Arrays.fill(this.var, 1.0);
        this.count = epsilon;
    }

    /**
     * Create a running mean / variance tracker over a flat shape.
     *
     * @param epsilon the initial count (upstream default {@code 1e-4})
     * @param size the number of tracked elements
     */
    public RunningMeanStd(double epsilon, int size) {
        this(epsilon, new long[]{size});
    }

    /**
     * Create a scalar running mean / variance tracker.
     *
     * @param epsilon the initial count (upstream default {@code 1e-4})
     */
    public RunningMeanStd(double epsilon) {
        this(epsilon, new long[0]);
    }

    /**
     * Update the statistics from a batch of samples.
     *
     * <p>★ Python parity ★ — {@code RunningMeanStd.update}.</p>
     *
     * @param x the batch of samples, laid out row-major with one row per sample
     */
    public void update(double[][] x) {
        if (x == null || x.length == 0) {
            return;
        }
        int n = x[0].length;
        double[] batchMean = new double[n];
        double[] batchVar = new double[n];
        for (double[] row : x) {
            for (int i = 0; i < n; i++) {
                batchMean[i] += row[i];
            }
        }
        for (int i = 0; i < n; i++) {
            batchMean[i] /= x.length;
        }
        for (double[] row : x) {
            for (int i = 0; i < n; i++) {
                double d = row[i] - batchMean[i];
                batchVar[i] += d * d;
            }
        }
        for (int i = 0; i < n; i++) {
            batchVar[i] /= x.length;
        }
        updateFromMoments(batchMean, batchVar, x.length);
    }

    /**
     * Update the statistics from a batch of moments.
     *
     * <p>★ Python parity ★ — {@code RunningMeanStd.update_from_moments}.</p>
     *
     * @param batchMean the per-element batch mean
     * @param batchVar the per-element batch variance (population variance)
     * @param batchCount the number of samples in the batch
     */
    public void updateFromMoments(double[] batchMean, double[] batchVar, int batchCount) {
        double[] newMean = new double[mean.length];
        double[] newVar = new double[var.length];
        for (int i = 0; i < mean.length; i++) {
            double bm = i < batchMean.length ? batchMean[i] : 0.0;
            double bv = i < batchVar.length ? batchVar[i] : 0.0;
            double delta = bm - mean[i];
            double totCount = count + batchCount;
            newMean[i] = mean[i] + delta * batchCount / totCount;
            double mA = var[i] * count;
            double mB = bv * batchCount;
            double m2 = mA + mB + delta * delta * count * batchCount / totCount;
            newVar[i] = m2 / totCount;
        }
        this.mean = newMean;
        this.var = newVar;
        this.count = count + batchCount;
    }

    /**
     * Get the running mean.
     *
     * @return a copy of the mean array
     */
    public double[] getMean() {
        return mean.clone();
    }

    /**
     * Get the running variance.
     *
     * @return a copy of the variance array
     */
    public double[] getVar() {
        return var.clone();
    }

    /**
     * Get the running count.
     *
     * @return the accumulated sample count
     */
    public double getCount() {
        return count;
    }

    /**
     * The shape of the tracked statistics.
     *
     * @return a copy of the shape
     */
    public long[] getShape() {
        return shape.clone();
    }

    /**
     * Overwrite the tracked statistics.
     *
     * @param mean the new mean
     * @param var the new variance
     * @param count the new count
     */
    public void setMoments(double[] mean, double[] var, double count) {
        this.mean = mean.clone();
        this.var = var.clone();
        this.count = count;
    }
}
