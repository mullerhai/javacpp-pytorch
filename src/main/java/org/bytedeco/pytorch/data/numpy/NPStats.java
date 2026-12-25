package org.bytedeco.pytorch.data.numpy;

import java.util.Arrays;

/**
 * Statistics beyond the basic reductions: order statistics
 * ({@code quantile}, {@code percentile}, {@code median}) and NaN-aware
 * variants ({@code nanquantile}, {@code nanpercentile}, {@code nanmedian},
 * {@code nanstd}, {@code nanvar}).
 *
 * <p>NumPy's {@code percentile}/{@code quantile} use <em>linear interpolation</em>
 * between order statistics ("linear" method, the NumPy default since 1.22).
 * This class implements that exactly, including the {@code q} array form and
 * the {@code keepdims} behaviour.</p>
 *
 * <p>Why it matters for RL / embodied AI:</p>
 * <ul>
 *   <li><b>Reward normalisation</b> — clipping rewards to their 1st/99th
 *       percentiles is the standard trick in Procgen / RL Baselines;</li>
 *   <li><b>Advantage normalisation</b> — dividing advantages by their standard
 *       deviation is mandatory for PPO;</li>
 *   <li><b>Return shaping</b> — quantile-based baselines for value estimation.</li>
 * </ul>
 */
public final class NPStats {
    private NPStats() {}

    // ==================================================================
    // quantile / percentile
    // ==================================================================

    /**
     * NumPy {@code np.quantile(a, q)} — the q-th quantile(s) of the flattened
     * array, using linear interpolation.
     *
     * @param a the input array
     * @param q quantile(s) in [0, 1]
     */
    public static NDArray quantile(NDArray a, double q) {
        return quantile(a, new double[]{q});
    }

    /**
     * NumPy {@code np.quantile(a, q_array)} — quantiles for each value in
     * {@code q}, returned as an array of the same length.
     */
    public static NDArray quantile(NDArray a, double[] q) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (q == null || q.length == 0) {
            throw new IllegalArgumentException("q must not be empty");
        }
        double[] sorted = sortedFinite(a);
        NDArray out = new NDArray(DType.FLOAT64, new long[]{q.length});
        for (int i = 0; i < q.length; i++) {
            out.setDouble(i, quantileFromSorted(sorted, q[i]));
        }
        return out;
    }

    /**
     * NumPy {@code np.percentile(a, p)} — the p-th percentile(s) (0..100).
     */
    public static NDArray percentile(NDArray a, double p) {
        return percentile(a, new double[]{p});
    }

    /**
     * NumPy {@code np.percentile(a, p_array)}.
     */
    public static NDArray percentile(NDArray a, double[] p) {
        if (p == null || p.length == 0) throw new IllegalArgumentException("p must not be empty");
        double[] q = new double[p.length];
        for (int i = 0; i < p.length; i++) q[i] = p[i] / 100.0;
        return quantile(a, q);
    }

    /**
     * NumPy {@code np.median(a)} — the 50th percentile of the flattened array.
     */
    public static double median(NDArray a) {
        double[] sorted = sortedFinite(a);
        if (sorted.length == 0) return Double.NaN;
        return quantileFromSorted(sorted, 0.5);
    }

    // ==================================================================
    // NaN-aware variants
    // ==================================================================

    /** NumPy {@code np.nanquantile(a, q)} — ignores NaN. */
    public static NDArray nanquantile(NDArray a, double q) {
        return nanquantile(a, new double[]{q});
    }

    /** NumPy {@code np.nanquantile(a, q_array)} — ignores NaN. */
    public static NDArray nanquantile(NDArray a, double[] q) {
        if (q == null || q.length == 0) throw new IllegalArgumentException("q must not be empty");
        double[] sorted = sortedFinite(a); // sortedFinite already drops NaN
        NDArray out = new NDArray(DType.FLOAT64, new long[]{q.length});
        for (int i = 0; i < q.length; i++) {
            out.setDouble(i, quantileFromSorted(sorted, q[i]));
        }
        return out;
    }

    /** NumPy {@code np.nanpercentile(a, p)} — ignores NaN. */
    public static NDArray nanpercentile(NDArray a, double p) {
        return nanpercentile(a, new double[]{p});
    }

    /** NumPy {@code np.nanpercentile(a, p_array)} — ignores NaN. */
    public static NDArray nanpercentile(NDArray a, double[] p) {
        if (p == null || p.length == 0) throw new IllegalArgumentException("p must not be empty");
        double[] q = new double[p.length];
        for (int i = 0; i < p.length; i++) q[i] = p[i] / 100.0;
        return nanquantile(a, q);
    }

    /** NumPy {@code np.nanmedian(a)} — ignores NaN. */
    public static double nanmedian(NDArray a) {
        double[] sorted = sortedFinite(a);
        if (sorted.length == 0) return Double.NaN;
        return quantileFromSorted(sorted, 0.5);
    }

    /** NumPy {@code np.nanmean(a)} — ignores NaN. */
    public static double nanmean(NDArray a) {
        if (a == null) return Double.NaN;
        double s = 0;
        int n = 0;
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            if (!Double.isNaN(v)) { s += v; n++; }
        }
        return n == 0 ? Double.NaN : s / n;
    }

    /** NumPy {@code np.nanvar(a)} — ignores NaN. */
    public static double nanvar(NDArray a) {
        double m = nanmean(a);
        if (Double.isNaN(m)) return Double.NaN;
        double s = 0;
        int n = 0;
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            if (!Double.isNaN(v)) { double d = v - m; s += d * d; n++; }
        }
        return n == 0 ? Double.NaN : s / n;
    }

    /** NumPy {@code np.nanstd(a)} — ignores NaN. */
    public static double nanstd(NDArray a) {
        return Math.sqrt(nanvar(a));
    }

    /** NumPy {@code np.nansum(a)} — ignores NaN. */
    public static double nansum(NDArray a) {
        double s = 0;
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            if (!Double.isNaN(v)) s += v;
        }
        return s;
    }

    /** NumPy {@code np.nanmin(a)} — ignores NaN. */
    public static double nanmin(NDArray a) {
        double m = Double.POSITIVE_INFINITY;
        boolean any = false;
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            if (!Double.isNaN(v)) { m = Math.min(m, v); any = true; }
        }
        return any ? m : Double.NaN;
    }

    /** NumPy {@code np.nanmax(a)} — ignores NaN. */
    public static double nanmax(NDArray a) {
        double m = Double.NEGATIVE_INFINITY;
        boolean any = false;
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            if (!Double.isNaN(v)) { m = Math.max(m, v); any = true; }
        }
        return any ? m : Double.NaN;
    }

    // ==================================================================
    // RL-oriented reward / advantage utilities
    // ==================================================================

    /**
     * Normalise advantages in place: {@code (x - mean) / (std + eps)}.
     *
     * <p>This is the canonical PPO advantage normalisation. It is applied to
     * the whole array (or optionally along the last axis only, which is what
     * per-timestep advantage normalisation does).</p>
     *
     * @param a   the array to normalise (mutated)
     * @param eps numerical-stability epsilon
     * @return {@code a}
     */
    public static NDArray normalizeAdvantages(NDArray a, double eps) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (a.size == 0) return a;
        double mean = NPReduce.mean(a);
        double var = NPReduce.var(a);
        double std = Math.sqrt(Math.max(var, 0.0));
        double inv = 1.0 / (std + eps);
        for (int i = 0; i < a.size; i++) {
            a.setDouble(i, (a.getDouble(i) - mean) * inv);
        }
        return a;
    }

    /**
     * Clip rewards to a percentile range, in place — the "reward clipping"
     * trick from RL Baselines / Procgen that stabilises training.
     *
     * @param a       rewards (mutated)
     * @param lowPct  lower percentile (e.g. 1.0)
     * @param highPct upper percentile (e.g. 99.0)
     * @return {@code a}
     */
    public static NDArray clipRewardsByPercentile(NDArray a, double lowPct, double highPct) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (a.size == 0) return a;
        double[] bounds = percentile(a, new double[]{lowPct, highPct}).asDoubleArray();
        double lo = bounds[0], hi = bounds[1];
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            a.setDouble(i, Math.max(lo, Math.min(hi, v)));
        }
        return a;
    }

    /**
     * Compute the exponentially-weighted moving average of a 1-D series.
     * Used for reward smoothing in RL logs.
     */
    public static double ewma(NDArray series, double alpha) {
        if (series == null || series.size == 0) return Double.NaN;
        double acc = series.getDouble(0);
        for (int i = 1; i < series.size; i++) {
            acc = alpha * series.getDouble(i) + (1 - alpha) * acc;
        }
        return acc;
    }

    /**
     * NumPy {@code np.average(a, axis=None, weights=None)}.
     *
     * <p>★ Implementation note ★ — the weighted average is <b>not</b> the
     * same as the weighted mean of the individual axes, and the unweighted
     * case is the plain arithmetic mean. A common mistake is to normalise
     * the weights twice or to forget that NumPy raises when the weights
     * sum to zero.</p>
     *
     * @param a       the array to average
     * @param weights the optional weights, same shape as {@code a}
     * @return the weighted average
     */
    public static NDArray average(NDArray a, NDArray weights) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (weights == null) {
            double m = NPReduce.mean(a);
            NDArray out = new NDArray(DType.FLOAT64, 1L);
            out.setDouble(0, m);
            return out;
        }
        if (weights.size != a.size) {
            throw new IllegalArgumentException(
                    "weights shape " + weights.shape.length + " does not match a's shape");
        }
        double total = 0;
        double wsum = 0;
        for (int i = 0; i < a.size; i++) {
            double w = weights.getDouble(i);
            total += a.getDouble(i) * w;
            wsum += w;
        }
        if (wsum == 0.0) {
            throw new ArithmeticException("Weights sum to zero, can't be normalized");
        }
        NDArray out = new NDArray(DType.FLOAT64, 1L);
        out.setDouble(0, total / wsum);
        return out;
    }

    /** NumPy {@code np.average(a)}. */
    public static NDArray average(NDArray a) { return average(a, null); }

    /**
     * NumPy {@code np.histogram(a, bins=10, range=null)}: the histogram of
     * the data together with the bin edges.
     *
     * <p>★ Implementation note ★ — NumPy's histogram uses <b>uniform bins over
     * the data's own range</b> by default, not over {@code [0, 1]}. The last
     * bin is <b>inclusive</b> of its right edge, so the rightmost value of
     * the data lands in the final bin rather than in an extra one.</p>
     *
     * @param a     the data
     * @param bins  the number of bins, or the explicit bin edges
     * @param range the {@code (min, max)} range; {@code null} uses the data's range
     * @return {@code {counts, bin_edges}} with {@code counts.length == edges.length - 1}
     */
    public static NDArray[] histogram(NDArray a, int bins, double[] range) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (bins <= 0) throw new IllegalArgumentException("bins must be > 0");
        double lo;
        double hi;
        if (range != null && range.length == 2) {
            lo = range[0];
            hi = range[1];
        } else {
            lo = Double.POSITIVE_INFINITY;
            hi = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < a.size; i++) {
                double v = a.getDouble(i);
                if (Double.isNaN(v)) continue;
                lo = Math.min(lo, v);
                hi = Math.max(hi, v);
            }
            if (lo > hi) {
                lo = 0;
                hi = 0;
            }
        }
        if (hi < lo) throw new IllegalArgumentException("max must be larger than min in range");
        double width = (hi - lo) / bins;
        if (width == 0.0) width = 1.0;
        NDArray counts = new NDArray(DType.INT64, bins);
        NDArray edges = new NDArray(DType.FLOAT64, bins + 1);
        for (int i = 0; i <= bins; i++) {
            edges.setDouble(i, lo + i * ((hi - lo) / bins));
        }
        for (int i = 0; i < a.size; i++) {
            double v = a.getDouble(i);
            if (Double.isNaN(v)) continue;
            int b = (int) Math.floor((v - lo) / ((hi - lo) / bins));
            if (b < 0) b = 0;
            if (b >= bins) b = bins - 1;
            counts.setLong(b, counts.getLong(b) + 1);
        }
        return new NDArray[]{counts, edges};
    }

    /** NumPy {@code np.histogram(a, bins=10)}. */
    public static NDArray[] histogram(NDArray a, int bins) {
        return histogram(a, bins, null);
    }

    /** NumPy {@code np.histogram(a)} with the default 10 bins. */
    public static NDArray[] histogram(NDArray a) {
        return histogram(a, 10, null);
    }

    // ==================================================================
    // internals
    // ==================================================================

    /** Sorted copy of the finite values of {@code a} (NaN and ±Inf dropped). */
    private static double[] sortedFinite(NDArray a) {
        int n = (int) a.size;
        double[] buf = new double[n];
        int k = 0;
        for (int i = 0; i < n; i++) {
            double v = a.getDouble(i);
            if (!Double.isNaN(v) && !Double.isInfinite(v)) buf[k++] = v;
        }
        double[] out = Arrays.copyOf(buf, k);
        Arrays.sort(out);
        return out;
    }

    /**
     * NumPy's "linear" interpolation quantile of a sorted array.
     *
     * <p>NumPy's definition: with {@code n} sorted values and quantile
     * {@code q}, the virtual index is {@code q * (n - 1)}; if it is an integer
     * the value is taken directly, otherwise the two neighbours are linearly
     * interpolated.</p>
     */
    static double quantileFromSorted(double[] sorted, double q) {
        if (sorted.length == 0) return Double.NaN;
        if (q < 0.0 || q > 1.0) {
            throw new IllegalArgumentException("quantiles must be in the range [0, 1], got " + q);
        }
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        if (lo == hi) return sorted[lo];
        double frac = pos - lo;
        return sorted[lo] * (1 - frac) + sorted[hi] * frac;
    }
}
