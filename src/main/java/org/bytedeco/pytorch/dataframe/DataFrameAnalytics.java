package org.bytedeco.pytorch.dataframe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Enterprise-grade statistical analytics for {@link DataFrame}.
 *
 * <p>These are the operations that sit between "raw data" and "a model that
 * trains stably": feature scaling, outlier handling, correlation analysis and
 * windowed statistics. Each method is written so that it can be dropped into
 * a feature-engineering pipeline without surprises:</p>
 *
 * <ul>
 *   <li><b>Null-safe</b>: NaN and null values never poison a statistic; they
 *       are skipped (or propagated for the column-wise results, matching
 *       pandas' {@code skipna=True} default).</li>
 *   <li><b>Sample-corrected</b>: variances and covariances use the
 *       Bessel-corrected {@code n-1} denominator, and correlations are
 *       Pearson's r, exactly as in pandas.</li>
 *   <li><b>Deterministic</b>: no hidden randomness, so pipelines are
 *       reproducible.</li>
 * </ul>
 *
 * <p>Typical usage:</p>
 * <pre>
 *   // Standardise the numeric features
 *   DataFrame scaled = DataFrameAnalytics.zscore(df, featureCols);
 *
 *   // Clip extreme values before a robust model
 *   DataFrame clipped = DataFrameAnalytics.winsorize(df, 0.01, 0.99);
 *
 *   // Find redundant features
 *   Map&lt;String, Double&gt; corr = DataFrameAnalytics.correlation(df, featureCols);
 * </pre>
 */
public final class DataFrameAnalytics {
    private DataFrameAnalytics() {}

    // ==================================================================
    // scaling
    // ==================================================================

    /**
     * Standardise the numeric columns to zero mean and unit variance
     * (pandas' {@code StandardScaler}).
     *
     * <p>Columns whose standard deviation is zero (or which contain fewer than
     * two finite values) are left untouched rather than divided by zero.</p>
     *
     * @param df     the frame
     * @param cols   the columns to scale, or {@code null} for every numeric column
     * @param withMean whether to subtract the mean
     * @param withStd  whether to divide by the standard deviation
     */
    public static DataFrame zscore(DataFrame df, List<String> cols,
                                   boolean withMean, boolean withStd) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length < 2) continue;
            double mean = mean(v);
            double sd = sampleStd(v, mean);
            if (sd <= 0 || Double.isNaN(sd)) continue;
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x)) continue;
                double z = (withMean ? x - mean : x) / (withStd ? sd : 1.0);
                out.set(i, c, z);
            }
        }
        return out;
    }

    /** Standardise every numeric column. */
    public static DataFrame zscore(DataFrame df) { return zscore(df, null, true, true); }

    /** Standardise the given columns. */
    public static DataFrame zscore(DataFrame df, String... cols) {
        return zscore(df, cols == null ? null : Arrays.asList(cols), true, true);
    }

    /**
     * Scale the numeric columns to the unit interval {@code [0, 1]} using the
     * observed minimum and maximum (pandas' {@code MinMaxScaler}).
     */
    public static DataFrame minMaxScale(DataFrame df, List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length == 0) continue;
            double mn = v[0], mx = v[0];
            for (double x : v) { mn = Math.min(mn, x); mx = Math.max(mx, x); }
            double range = mx - mn;
            if (range <= 0) continue;
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x)) continue;
                out.set(i, c, (x - mn) / range);
            }
        }
        return out;
    }

    /** Scale every numeric column to {@code [0, 1]}. */
    public static DataFrame minMaxScale(DataFrame df) { return minMaxScale(df, null); }

    /**
     * Scale the numeric columns using the median and the inter-quartile range
     * (pandas' {@code RobustScaler}).
     *
     * <p>Far more resistant to outliers than the z-score, which matters when
     * the sensor stream contains spikes.</p>
     */
    public static DataFrame robustScale(DataFrame df, List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length == 0) continue;
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double median = quantileSorted(sorted, 0.5);
            double q1 = quantileSorted(sorted, 0.25);
            double q3 = quantileSorted(sorted, 0.75);
            double iqr = q3 - q1;
            if (iqr <= 0) continue;
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x)) continue;
                out.set(i, c, (x - median) / iqr);
            }
        }
        return out;
    }

    /** Robust-scale every numeric column. */
    public static DataFrame robustScale(DataFrame df) { return robustScale(df, null); }

    /**
     * Scale the numeric columns so that each has zero mean and unit
     * <em>L2</em> norm (pandas' {@code Normalizer}).
     */
    public static DataFrame l2Normalize(DataFrame df, List<String> cols) {        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length == 0) continue;
            double sumSq = 0;
            for (double x : v) sumSq += x * x;
            double norm = Math.sqrt(sumSq);
            if (norm <= 0) continue;
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x)) continue;
                out.set(i, c, x / norm);
            }
        }
        return out;
    }

    /** L2-normalise every numeric column. */
    public static DataFrame l2Normalize(DataFrame df) { return l2Normalize(df, null); }

    /**
     * Apply the log transform {@code log(1 + x)} to the numeric columns.
     *
     * <p>The {@code +1} keeps the transform defined for zero-valued features,
     * which is the standard count-data preprocessing.</p>
     */
    public static DataFrame log1p(DataFrame df, List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x) || x <= -1) continue;
                out.set(i, c, Math.log1p(x));
            }
        }
        return out;
    }

    /** Apply {@code log(1 + x)} to every numeric column. */
    public static DataFrame log1p(DataFrame df) { return log1p(df, null); }

    /**
     * Apply the Box–Cox transform, estimating lambda by maximum likelihood.
     *
     * @param lambda a fixed exponent, or {@code null} to estimate it
     */
    public static DataFrame boxCox(DataFrame df, List<String> cols, Double lambda) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length < 2) continue;
            for (double x : v) if (x <= 0) { x = 1e-9; }
            double lam = lambda != null ? lambda : estimateBoxCoxLambda(v);
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x) || x <= 0) continue;
                double y = Math.abs(lam) < 1e-9 ? Math.log(x)
                        : (Math.pow(x, lam) - 1.0) / lam;
                out.set(i, c, y);
            }
        }
        return out;
    }

    /** Box–Cox transform with an automatically estimated lambda. */
    public static DataFrame boxCox(DataFrame df) { return boxCox(df, null, null); }

    // ==================================================================
    // outliers
    // ==================================================================

    /**
     * Clip the numeric columns at the given quantiles (pandas'
     * {@code clip(lower=..., upper=...)} driven by percentiles).
     *
     * @param lowerPct the lower quantile in {@code [0, 1]}, e.g. {@code 0.01}
     * @param upperPct the upper quantile in {@code [0, 1]}
     */
    public static DataFrame winsorize(DataFrame df, double lowerPct, double upperPct,
                                      List<String> cols) {
        Objects.requireNonNull(df, "df");
        if (lowerPct < 0 || upperPct > 1 || lowerPct > upperPct) {
            throw new IllegalArgumentException(
                    "Invalid quantile bounds: lower=" + lowerPct + " upper=" + upperPct);
        }
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length == 0) continue;
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double lo = quantileSorted(sorted, lowerPct);
            double hi = quantileSorted(sorted, upperPct);
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x)) continue;
                out.set(i, c, Math.min(Math.max(x, lo), hi));
            }
        }
        return out;
    }

    /** Winsorize every numeric column at the 1st / 99th percentiles. */
    public static DataFrame winsorize(DataFrame df) { return winsorize(df, 0.01, 0.99, null); }

    /**
     * Winsorise the numeric columns at the given quantiles.
     *
     * @param df        the frame
     * @param lowerPct  the lower quantile, in {@code [0, 1]}
     * @param upperPct  the upper quantile, in {@code [0, 1]}
     */
    public static DataFrame winsorize(DataFrame df, double lowerPct, double upperPct) {
        return winsorize(df, lowerPct, upperPct, null);
    }

    /**
     * Mark the outliers of the numeric columns with NaN, using the
     * inter-quartile-range rule {@code [Q1 - k·IQR, Q3 + k·IQR]}.
     *
     * @param df   the frame
     * @param k    the IQR multiplier
     * @param cols the columns to inspect, or {@code null} for every numeric
     *             column
     */
    public static DataFrame markOutliers(DataFrame df, double k) {
        return markOutliers(df, k, null);
    }

    /**
     * Flag the outliers of the numeric columns with a dedicated boolean
     * column, instead of destroying the offending values.
     *
     * <p>This is the non-destructive counterpart of
     * {@link #markOutliers(DataFrame, double, List)}: the original values
     * survive, and a column named {@code <column>_outlier} holds {@code true}
     * for the rows whose value lies outside
     * {@code [Q1 - k·IQR, Q3 + k·IQR]}.</p>
     *
     * <p>Keeping the flag rather than the value is what a production
     * reinforcement-learning pipeline needs: a corrupted reward must not be
     * silently imputed, but it must be identifiable.</p>
     *
     * @param df   the frame
     * @param k    the IQR multiplier
     * @param cols the columns to inspect, or {@code null} for every numeric
     *             column
     */
    public static DataFrame flagOutliers(DataFrame df, double k, List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length < 4) continue;
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double q1 = quantileSorted(sorted, 0.25);
            double q3 = quantileSorted(sorted, 0.75);
            double iqr = q3 - q1;
            double lo = q1 - k * iqr;
            double hi = q3 + k * iqr;
            String flag = c + "_outlier";
            out.addColumnIfAbsent(flag, Column.DType.BOOLEAN);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) { out.set(i, flag, Boolean.FALSE); continue; }
                double x = ((Number) raw).doubleValue();
                boolean bad = !Double.isNaN(x) && (x < lo || x > hi);
                out.set(i, flag, bad);
            }
        }
        return out;
    }

    /**
     * Flag the outliers of every numeric column.
     */
    public static DataFrame flagOutliers(DataFrame df, double k) {
        return flagOutliers(df, k, null);
    }

    /**
     * Replace the outliers of the numeric columns with NaN, using the
     * inter-quartile-range rule {@code [Q1 - k·IQR, Q3 + k·IQR]}.
     */
    public static DataFrame markOutliers(DataFrame df, double k, List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        DataFrame out = df.copy();
        for (String c : targets) {
            double[] v = finiteValues(out, c);
            if (v.length < 4) continue;
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double q1 = quantileSorted(sorted, 0.25);
            double q3 = quantileSorted(sorted, 0.75);
            double iqr = q3 - q1;
            double lo = q1 - k * iqr;
            double hi = q3 + k * iqr;
            ensureFloatColumn(out, c);
            for (int i = 0; i < out.rowCount(); i++) {
                Object raw = out.get(i, c);
                if (!(raw instanceof Number)) continue;
                double x = ((Number) raw).doubleValue();
                if (Double.isNaN(x)) continue;
                if (x < lo || x > hi) out.set(i, c, Double.NaN);
            }
        }
        return out;
    }

    /** Mark outliers with the standard 1.5·IQR rule. */
    public static DataFrame markOutliers(DataFrame df) { return markOutliers(df, 1.5, null); }

    /**
     * Detect the outliers of a numeric column, returning the row indices.
     *
     * @param method {@code "iqr"} (1.5·IQR), {@code "zscore"} (3σ) or
     *               {@code "percentile"} (1st/99th)
     */
    public static int[] findOutliers(DataFrame df, String col, String method, double param) {
        Objects.requireNonNull(df, "df");
        double[] v = finiteValues(df, col);
        List<Integer> hits = new ArrayList<>();
        if (v.length < 2) return new int[0];
        String m = method == null ? "iqr" : method.toLowerCase(Locale.ROOT);
        double lo, hi;
        if ("iqr".equals(m)) {
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            double q1 = quantileSorted(sorted, 0.25);
            double q3 = quantileSorted(sorted, 0.75);
            double iqr = q3 - q1;
            lo = q1 - param * iqr;
            hi = q3 + param * iqr;
        } else if ("zscore".equals(m)) {
            double mean = mean(v);
            double sd = sampleStd(v, mean);
            lo = mean - param * sd;
            hi = mean + param * sd;
        } else if ("percentile".equals(m)) {
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            lo = quantileSorted(sorted, Math.max(0.0, 0.5 - param / 2.0));
            hi = quantileSorted(sorted, Math.min(1.0, 0.5 + param / 2.0));
        } else {
            throw new IllegalArgumentException("Unknown outlier method: " + method);
        }
        for (int i = 0; i < df.rowCount(); i++) {
            Object raw = df.get(i, col);
            if (!(raw instanceof Number)) continue;
            double x = ((Number) raw).doubleValue();
            if (Double.isNaN(x)) continue;
            if (x < lo || x > hi) hits.add(i);
        }
        int[] out = new int[hits.size()];
        for (int i = 0; i < out.length; i++) out[i] = hits.get(i);
        return out;
    }

    // ==================================================================
    // correlation / covariance
    // ==================================================================

    /**
     * The Pearson correlation matrix between the numeric columns.
     *
     * @return a map from column name to its correlation with every other
     *         column (the diagonal is 1.0)
     */
    public static Map<String, Map<String, Double>> correlationMatrix(DataFrame df,
                                                                      List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        Map<String, Map<String, Double>> result = new LinkedHashMap<>();
        double[][] data = new double[targets.size()][];
        for (int c = 0; c < targets.size(); c++) data[c] = finiteValues(df, targets.get(c));
        for (int i = 0; i < targets.size(); i++) {
            Map<String, Double> row = new LinkedHashMap<>();
            for (int j = 0; j < targets.size(); j++) {
                row.put(targets.get(j), pearson(data[i], data[j]));
            }
            result.put(targets.get(i), row);
        }
        return result;
    }

    /** The Pearson correlation matrix between every numeric column. */
    public static Map<String, Map<String, Double>> correlationMatrix(DataFrame df) {
        return correlationMatrix(df, null);
    }

    /**
     * The Pearson correlation of two columns.
     */
    public static double correlation(DataFrame df, String colA, String colB) {
        return pearson(finiteValues(df, colA), finiteValues(df, colB));
    }

    /**
     * The sample covariance matrix between the numeric columns (Bessel
     * corrected, {@code n-1} denominator).
     */
    public static Map<String, Map<String, Double>> covarianceMatrix(DataFrame df,
                                                                    List<String> cols) {
        Objects.requireNonNull(df, "df");
        List<String> targets = resolveNumericColumns(df, cols);
        Map<String, Map<String, Double>> result = new LinkedHashMap<>();
        double[][] data = new double[targets.size()][];
        for (int c = 0; c < targets.size(); c++) data[c] = finiteValues(df, targets.get(c));
        for (int i = 0; i < targets.size(); i++) {
            Map<String, Double> row = new LinkedHashMap<>();
            for (int j = 0; j < targets.size(); j++) {
                row.put(targets.get(j), sampleCov(data[i], data[j]));
            }
            result.put(targets.get(i), row);
        }
        return result;
    }

    /** The sample covariance matrix between every numeric column. */
    public static Map<String, Map<String, Double>> covarianceMatrix(DataFrame df) {
        return covarianceMatrix(df, null);
    }

    /**
     * Find the pairs of columns whose absolute correlation exceeds a
     * threshold — the standard way to prune redundant features.
     *
     * @param threshold the absolute correlation threshold, e.g. {@code 0.95}
     * @return a list of {@code [colA, colB, correlation]} triples
     */
    public static List<String[]> highlyCorrelated(DataFrame df, double threshold,
                                                  List<String> cols) {
        Map<String, Map<String, Double>> m = correlationMatrix(df, cols);
        List<String[]> out = new ArrayList<>();
        List<String> names = new ArrayList<>(m.keySet());
        for (int i = 0; i < names.size(); i++) {
            for (int j = i + 1; j < names.size(); j++) {
                Double r = m.get(names.get(i)).get(names.get(j));
                if (r != null && !Double.isNaN(r) && Math.abs(r) >= threshold) {
                    out.add(new String[]{names.get(i), names.get(j), String.valueOf(r)});
                }
            }
        }
        return out;
    }

    /** Find the column pairs whose absolute correlation is at least 0.95. */
    public static List<String[]> highlyCorrelated(DataFrame df) {
        return highlyCorrelated(df, 0.95, null);
    }

    /**
     * The mutual information between two discretised columns — a cheap
     * dependency measure that catches non-linear relationships which the
     * Pearson correlation cannot.
     *
     * <p>The columns are discretised into {@code bins} equal-frequency bins
     * before the entropy is computed.</p>
     */
    public static double mutualInformation(DataFrame df, String colA, String colB, int bins) {
        Objects.requireNonNull(df, "df");
        int b = bins <= 1 ? 2 : bins;
        int n = df.rowCount();
        if (n == 0) return 0.0;
        double[] a = finiteValues(df, colA);
        double[] c = finiteValues(df, colB);
        int[] ab = discretize(a, b);
        int[] cb = discretize(c, b);
        double[][] joint = new double[b][b];
        double[] pa = new double[b];
        double[] pb = new double[b];
        for (int i = 0; i < n; i++) {
            joint[ab[i]][cb[i]]++;
            pa[ab[i]]++;
            pb[cb[i]]++;
        }
        double mi = 0;
        for (int i = 0; i < b; i++) {
            for (int j = 0; j < b; j++) {
                double pxy = joint[i][j] / n;
                if (pxy <= 0) continue;
                double px = pa[i] / n;
                double py = pb[j] / n;
                mi += pxy * Math.log(pxy / (px * py));
            }
        }
        return mi;
    }

    // ==================================================================
    // windowed statistics
    // ==================================================================

    /**
     * A rolling-window aggregation over a numeric column.
     *
     * <p>The window is centred; the first and last {@code (window-1)/2} rows
     * use the truncated window, matching pandas' {@code min_periods=1}
     * behaviour.</p>
     *
     * @param agg the aggregation to apply
     */
    public static DataFrame rolling(DataFrame df, String col, int window,
                                    WindowAggregation agg) {
        return rolling(df, col, window, agg, WindowAlignment.CENTERED, 1);
    }

    /** The rolling aggregations supported by {@link #rolling}. */
    public enum WindowAggregation { MEAN, SUM, MIN, MAX, STD, MEDIAN }

    /** The alignment of a rolling window. */
    public enum WindowAlignment {
        /** The window covers the current row and the rows before it (pandas' default). */
        TRAILING,
        /** The window is centred on the current row. */
        CENTERED,
        /** The window covers the current row and the rows after it. */
        LEADING
    }

    /**
     * A rolling-window aggregation with an explicit alignment
     * (pandas' {@code rolling(window=...).mean()} and friends).
     *
     * <p>This is the workhorse behind time-series feature engineering: the
     * trailing window is the one that never leaks future information into
     * the past, which is what an offline dataset or a replay buffer
     * requires.</p>
     *
     * @param df        the frame
     * @param col       the column to aggregate
     * @param window    the window length
     * @param agg       the aggregation to apply
     * @param alignment where the window sits relative to the current row
     * @param minPeriods the minimum number of observations required for a
     *                  result; the entries before that are NaN. A value of
     *                  {@code 1} reproduces pandas' {@code min_periods=1}.
     */
    public static DataFrame rolling(DataFrame df, String col, int window,
                                    WindowAggregation agg, WindowAlignment alignment,
                                    int minPeriods) {
        Objects.requireNonNull(df, "df");
        Objects.requireNonNull(agg, "agg");
        Objects.requireNonNull(alignment, "alignment");
        if (window <= 0) throw new IllegalArgumentException("window must be positive");
        if (minPeriods < 1) throw new IllegalArgumentException("minPeriods must be positive");
        int n = df.rowCount();
        double[] v = finiteValues(df, col);
        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            int lo, hi;
            switch (alignment) {
                case TRAILING:
                    lo = Math.max(0, i - window + 1);
                    hi = i;
                    break;
                case LEADING:
                    lo = i;
                    hi = Math.min(n - 1, i + window - 1);
                    break;
                case CENTERED:
                default: {
                    int half = window / 2;
                    lo = Math.max(0, i - half);
                    hi = Math.min(n - 1, i + half);
                    break;
                }
            }
            int cnt = 0;
            for (int j = lo; j <= hi; j++) {
                if (!Double.isNaN(v[j])) cnt++;
            }
            if (cnt < minPeriods) { out[i] = Double.NaN; continue; }
            out[i] = aggregateWindow(v, lo, hi, cnt, agg);
        }
        DataFrame res = df.copy();
        String name = col + "_rolling_" + agg.name().toLowerCase(Locale.ROOT);
        res.addColumnIfAbsent(name, Column.DType.FLOAT64);
        for (int i = 0; i < n; i++) res.set(i, name, out[i]);
        return res;
    }

    /**
     * A trailing rolling-window aggregation with pandas' default
     * {@code min_periods}, which equals the window length: the first
     * {@code window - 1} entries are NaN.
     *
     * @param df     the frame
     * @param col    the column to aggregate
     * @param window the window length
     * @param agg    the aggregation, given by name
     */
    public static DataFrame rollingTrailing(DataFrame df, String col, int window, String agg) {
        if (agg == null) throw new IllegalArgumentException("agg must not be null");
        String a = agg.trim().toLowerCase(Locale.ROOT);
        WindowAggregation w;
        switch (a) {
            case "mean":   w = WindowAggregation.MEAN; break;
            case "sum":    w = WindowAggregation.SUM; break;
            case "min":    w = WindowAggregation.MIN; break;
            case "max":    w = WindowAggregation.MAX; break;
            case "std":    w = WindowAggregation.STD; break;
            case "median": w = WindowAggregation.MEDIAN; break;
            default:
                throw new IllegalArgumentException(
                        "Unsupported rolling aggregation: " + agg
                                + " (expected mean/sum/min/max/std/median)");
        }
        return rolling(df, col, window, w, WindowAlignment.TRAILING, window);
    }

    /** Aggregate a window of values. */
    private static double aggregateWindow(double[] v, int lo, int hi, int cnt, WindowAggregation agg) {
        switch (agg) {
            case MEAN: {
                double s = 0;
                for (int j = lo; j <= hi; j++) if (!Double.isNaN(v[j])) s += v[j];
                return s / cnt;
            }
            case SUM: {
                double s = 0;
                for (int j = lo; j <= hi; j++) if (!Double.isNaN(v[j])) s += v[j];
                return s;
            }
            case MIN: {
                double m = Double.POSITIVE_INFINITY;
                for (int j = lo; j <= hi; j++) if (!Double.isNaN(v[j])) m = Math.min(m, v[j]);
                return m;
            }
            case MAX: {
                double m = Double.NEGATIVE_INFINITY;
                for (int j = lo; j <= hi; j++) if (!Double.isNaN(v[j])) m = Math.max(m, v[j]);
                return m;
            }
            case STD: {
                double s = 0;
                for (int j = lo; j <= hi; j++) if (!Double.isNaN(v[j])) s += v[j];
                double mean = s / cnt;
                double q = 0;
                for (int j = lo; j <= hi; j++) {
                    if (Double.isNaN(v[j])) continue;
                    double d = v[j] - mean;
                    q += d * d;
                }
                return cnt > 1 ? Math.sqrt(q / (cnt - 1)) : 0.0;
            }
            case MEDIAN: {
                double[] tmp = new double[cnt];
                int k = 0;
                for (int j = lo; j <= hi; j++) if (!Double.isNaN(v[j])) tmp[k++] = v[j];
                Arrays.sort(tmp);
                return quantileSorted(tmp, 0.5);
            }
            default:
                return Double.NaN;
        }
    }

    /**
     * A rolling-window aggregation over a numeric column, with the
     * aggregation given by name ({@code "mean"}, {@code "sum"}, {@code "min"},
     * {@code "max"}, {@code "std"}, {@code "median"}).
     *
     * @param df     the frame
     * @param col    the column to aggregate
     * @param window the window length
     * @param agg    the aggregation name
     */
    public static DataFrame rolling(DataFrame df, String col, int window, String agg) {
        if (agg == null) throw new IllegalArgumentException("agg must not be null");
        String a = agg.trim().toLowerCase(Locale.ROOT);
        WindowAggregation w;
        switch (a) {
            case "mean":   w = WindowAggregation.MEAN; break;
            case "sum":    w = WindowAggregation.SUM; break;
            case "min":    w = WindowAggregation.MIN; break;
            case "max":    w = WindowAggregation.MAX; break;
            case "std":    w = WindowAggregation.STD; break;
            case "median": w = WindowAggregation.MEDIAN; break;
            default:
                throw new IllegalArgumentException(
                        "Unsupported rolling aggregation: " + agg
                                + " (expected mean/sum/min/max/std/median)");
        }
        return rolling(df, col, window, w, WindowAlignment.TRAILING, 1);
    }

    /**
     * An exponentially weighted moving average of a numeric column
     * (pandas' {@code ewm(span=...)} with {@code adjust=false}).
     *
     * @param alpha the smoothing factor in {@code (0, 1]}; larger means more
     *              weight on the recent samples
     */
    public static DataFrame ewm(DataFrame df, String col, double alpha, String outCol) {
        Objects.requireNonNull(df, "df");
        if (alpha <= 0 || alpha > 1) {
            throw new IllegalArgumentException("alpha must be in (0, 1], got " + alpha);
        }
        int n = df.rowCount();
        double[] v = finiteValues(df, col);
        DataFrame res = df.copy();
        String name = outCol != null ? outCol : col + "_ewm";
        res.addColumnIfAbsent(name, Column.DType.FLOAT64);
        double acc = Double.NaN;
        for (int i = 0; i < n; i++) {
            double x = v[i];
            if (Double.isNaN(x)) {
                res.set(i, name, acc);
                continue;
            }
            acc = Double.isNaN(acc) ? x : alpha * x + (1 - alpha) * acc;
            res.set(i, name, acc);
        }
        return res;
    }

    /**
     * The exponentially weighted moving average with the smoothing factor
     * derived from a span: {@code alpha = 2 / (span + 1)}.
     */
    public static DataFrame ewm(DataFrame df, String col, int span, String outCol) {
        if (span < 1) throw new IllegalArgumentException("span must be >= 1");
        return ewm(df, col, 2.0 / (span + 1.0), outCol);
    }

    /**
     * The exponentially weighted moving average of every numeric column,
     * written to {@code <col>_ewm}.
     */
    public static DataFrame ewm(DataFrame df, double alpha) {
        DataFrame res = df.copy();
        for (String c : resolveNumericColumns(df, null)) {
            res = ewm(res, c, alpha, c + "_ewm");
        }
        return res;
    }

    // ==================================================================
    // column statistics
    // ==================================================================

    /**
     * A comprehensive per-column summary: count, missing count, mean, standard
     * deviation, minimum, the quartiles and the maximum.
     */
    public static Map<String, Map<String, Double>> describe(DataFrame df) {
        Objects.requireNonNull(df, "df");
        Map<String, Map<String, Double>> out = new LinkedHashMap<>();
        for (Column c : df.columns()) {
            Map<String, Double> stats = new LinkedHashMap<>();
            if (!c.isNumeric()) {
                stats.put("count", (double) c.size());
                stats.put("missing", (double) c.data().stream().filter(java.util.Objects::isNull).count());
                out.put(c.name(), stats);
                continue;
            }
            double[] v = finiteValues(df, c.name());
            double[] sorted = v.clone();
            Arrays.sort(sorted);
            stats.put("count", (double) v.length);
            stats.put("missing", (double) (df.rowCount() - v.length));
            stats.put("mean", v.length == 0 ? Double.NaN : mean(v));
            stats.put("std", v.length < 2 ? Double.NaN : sampleStd(v, mean(v)));
            stats.put("min", v.length == 0 ? Double.NaN : sorted[0]);
            stats.put("q25", v.length == 0 ? Double.NaN : quantileSorted(sorted, 0.25));
            stats.put("q50", v.length == 0 ? Double.NaN : quantileSorted(sorted, 0.50));
            stats.put("q75", v.length == 0 ? Double.NaN : quantileSorted(sorted, 0.75));
            stats.put("max", v.length == 0 ? Double.NaN : sorted[sorted.length - 1]);
            stats.put("sum", sum(v));
            out.put(c.name(), stats);
        }
        return out;
    }

    /**
     * The skewness of a numeric column (the third standardised central
     * moment).
     */
    public static double skew(DataFrame df, String col) {
        double[] v = finiteValues(df, col);
        if (v.length < 3) return Double.NaN;
        double m = mean(v);
        double sd = sampleStd(v, m);
        if (sd <= 0) return Double.NaN;
        double s = 0;
        for (double x : v) {
            double d = (x - m) / sd;
            s += d * d * d;
        }
        return s * Math.sqrt(v.length * (v.length - 1.0)) / (v.length - 2.0);
    }

    /**
     * The excess kurtosis of a numeric column (0 for a normal distribution).
     */
    public static double kurtosis(DataFrame df, String col) {
        double[] v = finiteValues(df, col);
        if (v.length < 4) return Double.NaN;
        double m = mean(v);
        double sd = sampleStd(v, m);
        if (sd <= 0) return Double.NaN;
        double s = 0;
        for (double x : v) {
            double d = (x - m) / sd;
            s += d * d * d * d;
        }
        double n = v.length;
        double g2 = s / n - 3.0;
        return ((n + 1.0) * g2 + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
    }

    // ==================================================================
    // helpers
    // ==================================================================

    /** The numeric columns of the frame, or the requested subset. */
    static List<String> resolveNumericColumns(DataFrame df, List<String> cols) {        List<String> out = new ArrayList<>();
        if (cols != null && !cols.isEmpty()) {
            for (String c : cols) {
                if (!df.hasColumn(c)) {
                    throw new IllegalArgumentException("No such column: " + c);
                }
                if (df.column(c).isNumeric()) out.add(c);
            }
            return out;
        }
        for (Column c : df.columns()) {
            if (c.isNumeric()) out.add(c.name());
        }
        return out;
    }

    /**
     * Require that a column exists, throwing a clear error when it does not.
     */
    static void requireColumn(DataFrame df, String col) {
        if (!df.hasColumn(col)) throw new IllegalArgumentException("No such column: " + col);
    }

    /**
     * Promote a column to {@code FLOAT64} when it is not already a floating
     * point column, so that fractional results are not truncated by the
     * storage backend.
     */
    static void ensureFloatColumn(DataFrame df, String col) {
        Column c = df.requireColumn(col);
        if (c.dtype() == Column.DType.FLOAT64 || c.dtype() == Column.DType.FLOAT32) return;
        List<Object> data = new ArrayList<>(c.size());
        for (int i = 0; i < c.size(); i++) {
            Object v = c.get(i);
            data.add(v instanceof Number ? ((Number) v).doubleValue() : v);
        }
        df.replaceColumn(new Column(col, Column.DType.FLOAT64, data));
    }

    /** The finite values of a numeric column (nulls and NaNs removed). */
    static double[] finiteValues(DataFrame df, String col) {
        Column c = df.requireColumn(col);
        int n = c.size();
        double[] out = new double[n];
        int k = 0;
        for (int i = 0; i < n; i++) {
            Object v = c.get(i);
            if (v instanceof Number) {
                double d = ((Number) v).doubleValue();
                if (!Double.isNaN(d)) out[k++] = d;
            }
        }
        return Arrays.copyOf(out, k);
    }

    static double mean(double[] v) {
        if (v.length == 0) return Double.NaN;
        double s = 0;
        for (double x : v) s += x;
        return s / v.length;
    }

    static double sum(double[] v) {
        double s = 0;
        for (double x : v) s += x;
        return s;
    }

    /** The Bessel-corrected sample standard deviation. */
    static double sampleStd(double[] v, double mean) {
        if (v.length < 2) return Double.NaN;
        double s = 0;
        for (double x : v) {
            double d = x - mean;
            s += d * d;
        }
        return Math.sqrt(s / (v.length - 1));
    }

    static double sampleCov(double[] a, double[] b) {
        int n = Math.min(a.length, b.length);
        if (n < 2) return Double.NaN;
        double ma = 0, mb = 0;
        for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
        ma /= n; mb /= n;
        double s = 0;
        for (int i = 0; i < n; i++) s += (a[i] - ma) * (b[i] - mb);
        return s / (n - 1);
    }

    static double pearson(double[] a, double[] b) {
        int n = Math.min(a.length, b.length);
        if (n < 2) return Double.NaN;
        double ma = 0, mb = 0;
        for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
        ma /= n; mb /= n;
        double sab = 0, saa = 0, sbb = 0;
        for (int i = 0; i < n; i++) {
            double da = a[i] - ma, db = b[i] - mb;
            sab += da * db;
            saa += da * da;
            sbb += db * db;
        }
        double den = Math.sqrt(saa * sbb);
        return den == 0 ? Double.NaN : sab / den;
    }

    /** Linear-interpolated quantile of a sorted array (NumPy's default). */
    static double quantileSorted(double[] sorted, double q) {
        if (sorted.length == 0) return Double.NaN;
        if (sorted.length == 1) return sorted[0];
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        if (lo == hi) return sorted[lo];
        double frac = pos - lo;
        return sorted[lo] * (1 - frac) + sorted[hi] * frac;
    }

    /** Discretise a numeric array into {@code bins} equal-frequency bins. */
    private static int[] discretize(double[] v, int bins) {
        double[] sorted = v.clone();
        Arrays.sort(sorted);
        int[] out = new int[v.length];
        for (int i = 0; i < v.length; i++) {
            if (v[i] == sorted[0]) { out[i] = 0; continue; }
            if (v[i] == sorted[sorted.length - 1]) { out[i] = bins - 1; continue; }
            int lo = 0, hi = sorted.length - 1;
            while (hi - lo > 1) {
                int mid = (lo + hi) >>> 1;
                if (sorted[mid] <= v[i]) lo = mid; else hi = mid;
            }
            int idx = (int) Math.round((double) lo / Math.max(1, sorted.length - 1) * (bins - 1));
            out[i] = Math.min(bins - 1, Math.max(0, idx));
        }
        return out;
    }

    /** Estimate the Box–Cox exponent by maximum likelihood. */
    private static double estimateBoxCoxLambda(double[] v) {
        // Grid search over a sensible range; robust and dependency-free.
        double best = 0.0;
        double bestLogLik = Double.NEGATIVE_INFINITY;
        for (double lam = -2.0; lam <= 2.0; lam += 0.05) {
            double logLik = 0;
            boolean ok = true;
            for (double x : v) {
                double y;
                if (Math.abs(lam) < 1e-9) {
                    y = Math.log(x);
                } else {
                    y = (Math.pow(x, lam) - 1.0) / lam;
                }
                if (Double.isNaN(y) || Double.isInfinite(y)) { ok = false; break; }
                logLik += (lam - 1.0) * Math.log(x) - y;
            }
            if (!ok) continue;
            if (logLik > bestLogLik) { bestLogLik = logLik; best = lam; }
        }
        return best;
    }
}
