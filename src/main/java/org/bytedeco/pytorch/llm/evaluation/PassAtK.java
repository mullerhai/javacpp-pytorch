/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.evaluation;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The pass@k metric.
 *
 * <p>pass@k is the probability that at least one of $k$ sampled
 * completions is correct. The unbiased estimator (from the Codex paper,
 * Chen et al., 2021) is</p>
 *
 * \[ \text{pass@}k = \mathbb{E}_{\text{problems}}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right] \]
 *
 * <p>where $n$ is the number of samples drawn per problem and $c$ is the
 * number of correct ones. The naive estimator $c/n$ is <b>biased upward</b>
 * when $k \ll n$ — it reports the per-sample accuracy, not the
 * best-of-k probability — and the naive "at least one of k" is biased
 * upward too when the samples are drawn with replacement. The unbiased
 * estimator above is the one that must be used for reporting.</p>
 *
 * <p>The estimator is undefined when $n - c &lt; k$, in which case pass@k is
 * 1 (every sample drawn was correct, so any k of them must contain a
 * correct one).</p>
 */
public final class PassAtK {

    /**
     * The pass@k value for one problem.
     *
     * @param n the number of samples drawn
     * @param c the number of correct samples
     * @param k the number of samples considered
     * @return the unbiased estimate, in [0, 1]
     */
    public static double estimate(int n, int c, int k) {
        if (k <= 0 || n <= 0) return 0.0;
        if (c <= 0) return 0.0;
        if (c >= n) return 1.0;
        if (n - c < k) return 1.0;

        // 1 - C(n-c, k) / C(n, k), computed in a numerically stable way:
        //   C(n-c,k)/C(n,k) = prod_{i=0}^{k-1} (n-c-i)/(n-i)
        double ratio = 1.0;
        for (int i = 0; i < k; i++) {
            ratio *= (double) (n - c - i) / (double) (n - i);
        }
        double v = 1.0 - ratio;
        return Math.max(0.0, Math.min(1.0, v));
    }

    /**
     * The mean pass@k over a set of problems.
     *
     * @param counts the (n, c) pair per problem
     * @param k     the number of samples considered
     */
    public static double mean(List<int[]> counts, int k) {
        if (counts == null || counts.isEmpty()) return 0.0;
        double s = 0.0;
        for (int[] nc : counts) s += estimate(nc[0], nc[1], k);
        return s / counts.size();
    }

    /**
     * The mean pass@k for every k in the given list.
     */
    public static Map<Integer, Double> curve(List<int[]> counts, int[] ks) {
        Map<Integer, Double> out = new LinkedHashMap<>();
        for (int k : ks) out.put(k, mean(counts, k));
        return out;
    }

    /**
     * The standard error of the mean pass@k.
     *
     * <p>Needed because a pass@k difference of 1% is meaningless without
     * the uncertainty around it.</p>
     */
    public static double standardError(List<int[]> counts, int k) {
        if (counts == null || counts.size() < 2) return 0.0;
        double mean = mean(counts, k);
        double ss = 0.0;
        for (int[] nc : counts) {
            double d = estimate(nc[0], nc[1], k) - mean;
            ss += d * d;
        }
        return Math.sqrt(ss / (counts.size() - 1)) / Math.sqrt(counts.size());
    }
}
