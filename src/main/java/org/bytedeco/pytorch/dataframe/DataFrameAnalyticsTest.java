package org.bytedeco.pytorch.dataframe;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Enterprise-grade self-test suite for the statistical analytics engine.
 *
 * <p>Run with:</p>
 * <pre>
 *   java -cp "target/classes:$(cat /tmp/cp.txt)" \
 *        org.bytedeco.pytorch.dataframe.DataFrameAnalyticsTest
 * </pre>
 */
public final class DataFrameAnalyticsTest {
    private DataFrameAnalyticsTest() {}

    private static int passed = 0;
    private static int failed = 0;

    private static void check(String name, boolean ok, String detail) {
        if (ok) {
            passed++;
            System.out.println("PASS " + name + (detail.isEmpty() ? "" : " :: " + detail));
        } else {
            failed++;
            System.out.println("FAIL " + name + (detail.isEmpty() ? "" : " :: " + detail));
        }
    }

    private static void checkEq(String name, Object expected, Object actual) {
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        check(name, ok, "expected=" + expected + " actual=" + actual);
    }

    private static void checkClose(String name, double expected, double actual, double tol) {
        boolean ok = Math.abs(expected - actual) <= tol;
        check(name, ok, "expected=" + expected + " actual=" + actual);
    }

    public static void main(String[] args) {
        System.out.println("======================================================================");
        System.out.println("  DataFrame Analytics Enterprise Test Suite");
        System.out.println("======================================================================");

        testZscore();
        testMinMax();
        testRobustScale();
        testL2Normalize();
        testLog1p();
        testBoxCox();
        testWinsorize();
        testOutliers();
        testCorrelation();
        testCovariance();
        testMutualInformation();
        testRolling();
        testEwm();
        testDescribe();
        testMoments();

        System.out.println();
        System.out.println("======================================================================");
        System.out.println("  Result: " + passed + " passed, " + failed + " failed");
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // fixtures
    // ==================================================================

    private static DataFrame numeric() {
        DataFrame df = new DataFrame();
        df.addColumn("x", Column.DType.FLOAT64);
        df.addColumn("y", Column.DType.FLOAT64);
        df.addRow(1.0, 2.0);
        df.addRow(2.0, 4.0);
        df.addRow(3.0, 6.0);
        df.addRow(4.0, 8.0);
        df.addRow(5.0, 10.0);
        return df;
    }

    // ==================================================================
    // tests
    // ==================================================================

    private static void testZscore() {
        System.out.println("-- zscore --");
        DataFrame df = numeric();
        DataFrame z = DataFrameAnalytics.zscore(df);
        checkClose("the mean becomes zero", 0.0, meanOf(z, "x"), 1e-9);
        checkClose("the standard deviation becomes one", 1.0, sampleStdOf(z, "x"), 1e-9);
        checkEq("the source frame is untouched", 1.0, df.get(0, "x"));
        checkEq("the column is promoted to float", Column.DType.FLOAT64,
                z.requireColumn("x").dtype());
    }

    private static void testMinMax() {
        System.out.println("-- min max scale --");
        DataFrame df = numeric();
        DataFrame s = DataFrameAnalytics.minMaxScale(df);
        checkClose("the minimum becomes zero", 0.0, minOf(s, "x"), 1e-9);
        checkClose("the maximum becomes one", 1.0, maxOf(s, "x"), 1e-9);
        checkClose("the middle value", 0.5, ((Number) s.get(2, "x")).doubleValue(), 1e-9);
    }

    private static void testRobustScale() {
        System.out.println("-- robust scale --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        for (int i = 0; i < 100; i++) df.addRow((double) i);
        df.addRow(1000.0); // a single extreme outlier

        DataFrame s = DataFrameAnalytics.robustScale(df);
        // The median of the scaled data is 0 (the median is not affected by
        // the outlier, and the IQR is not either).
        checkClose("the median is zero", 0.0, medianOf(s, "v"), 1e-9);
        // The IQR of the unscaled data is 49.5, so the outlier is scaled by
        // roughly 1/49.5 instead of 1/1000: the outlier is compressed, but
        // not by an order of magnitude.
        double scaled = ((Number) s.get(100, "v")).doubleValue();
        check("the outlier is compressed", scaled > 1.0 && scaled < 25.0,
                "value=" + scaled);
        // The bulk of the data stays within one IQR, i.e. within +/- 1.
        check("the bulk stays in the unit range", Math.abs(((Number) s.get(50, "v")).doubleValue()) <= 1.0001,
                "value=" + s.get(50, "v"));
    }

    private static void testL2Normalize() {
        System.out.println("-- l2 normalise --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(3.0);
        df.addRow(4.0);
        DataFrame s = DataFrameAnalytics.l2Normalize(df);
        checkClose("the first row is normalised", 1.0, normOf(s, "v", 0), 1e-9);
        checkClose("the second row is normalised", 1.0, normOf(s, "v", 1), 1e-9);
        checkClose("the first component", 0.6, ((Number) s.get(0, "v")).doubleValue(), 1e-9);
    }

    private static void testLog1p() {
        System.out.println("-- log1p --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.INT64);
        df.addRow(0L);
        df.addRow(1L);
        df.addRow(9L);
        DataFrame s = DataFrameAnalytics.log1p(df);
        checkClose("log1p(0)", 0.0, ((Number) s.get(0, "v")).doubleValue(), 1e-9);
        checkClose("log1p(1)", Math.log(2), ((Number) s.get(1, "v")).doubleValue(), 1e-9);
        checkClose("log1p(9)", Math.log(10), ((Number) s.get(2, "v")).doubleValue(), 1e-9);
    }

    private static void testBoxCox() {
        System.out.println("-- box cox --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(1.0);
        df.addRow(2.0);
        df.addRow(3.0);
        df.addRow(4.0);
        df.addRow(5.0);

        DataFrame s = DataFrameAnalytics.boxCox(df);
        check("the transform produced finite values", allFinite(s, "v"),
                "values are finite");
        // With lambda=0 the transform is log(x).
        DataFrame log = DataFrameAnalytics.boxCox(df, null, 0.0);
        checkClose("lambda=0 is the logarithm", Math.log(3.0),
                ((Number) log.get(2, "v")).doubleValue(), 1e-9);
    }

    private static void testWinsorize() {
        System.out.println("-- winsorize --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        for (int i = 0; i < 100; i++) df.addRow((double) i);
        df.addRow(1000.0);
        df.addRow(-1000.0);

        DataFrame s = DataFrameAnalytics.winsorize(df, 0.01, 0.99);
        check("the extreme value is clipped", ((Number) s.get(100, "v")).doubleValue() < 1000.0,
                "value=" + s.get(100, "v"));
        check("the extreme negative value is clipped",
                ((Number) s.get(101, "v")).doubleValue() > -1000.0,
                "value=" + s.get(101, "v"));
    }

    private static void testOutliers() {
        System.out.println("-- outliers --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        for (int i = 0; i < 20; i++) df.addRow(10.0);
        df.addRow(1000.0);

        int[] idx = DataFrameAnalytics.findOutliers(df, "v", "iqr", 1.5);
        checkEq("exactly one outlier is found", 1, idx.length);
        checkEq("the outlier is the last row", 20, idx[0]);

        DataFrame marked = DataFrameAnalytics.flagOutliers(df, 1.5, Arrays.asList("v"));
        check("the outlier is flagged", Boolean.TRUE.equals(marked.get(20, "v_outlier")),
                "value=" + marked.get(20, "v_outlier"));
        check("the normal rows are not flagged", Boolean.FALSE.equals(marked.get(0, "v_outlier")),
                "value=" + marked.get(0, "v_outlier"));
        check("the original value survives", ((Number) marked.get(20, "v")).doubleValue() == 1000.0,
                "value=" + marked.get(20, "v"));
    }

    private static void testCorrelation() {
        System.out.println("-- correlation --");
        DataFrame df = numeric();
        // y = 2x, so the correlation must be exactly 1.
        double r = DataFrameAnalytics.correlation(df, "x", "y");
        checkClose("a perfect linear relation correlates at one", 1.0, r, 1e-9);

        Map<String, Map<String, Double>> m = DataFrameAnalytics.correlationMatrix(df);
        checkEq("the matrix has an entry per column", 2, m.size());
        checkClose("the matrix diagonal is one", 1.0, m.get("x").get("x"), 1e-9);
    }

    private static void testCovariance() {
        System.out.println("-- covariance --");
        DataFrame df = numeric();
        Map<String, Map<String, Double>> cov = DataFrameAnalytics.covarianceMatrix(df);
        // The sample variance of 1..5 is 2.5.
        checkClose("the sample variance uses the n-1 denominator", 2.5,
                cov.get("x").get("x"), 1e-9);
        // The covariance of x and y=2x is 2 * 2.5 = 5.
        checkClose("the covariance of x and 2x", 5.0, cov.get("x").get("y"), 1e-9);
    }

    private static void testMutualInformation() {
        System.out.println("-- mutual information --");
        DataFrame df = new DataFrame();
        df.addColumn("a", Column.DType.INT64);
        df.addColumn("b", Column.DType.INT64);
        df.addRow(1L, 1L);
        df.addRow(1L, 1L);
        df.addRow(2L, 2L);
        df.addRow(2L, 2L);

        double mi = DataFrameAnalytics.mutualInformation(df, "a", "b", 2);
        check("the mutual information is positive", mi > 0.5,
                "value=" + mi);
    }

    private static void testRolling() {
        System.out.println("-- rolling --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        for (int i = 1; i <= 5; i++) df.addRow((double) i);

        DataFrame r = DataFrameAnalytics.rollingTrailing(df, "v", 3, "mean");
        // The first two entries are NaN because the window is not full yet.
        check("the warm-up entries are NaN", Double.isNaN(((Number) r.get(0, "v_rolling_mean")).doubleValue()),
                "value=" + r.get(0, "v_rolling_mean"));
        checkClose("the rolling mean of 1,2,3", 2.0, ((Number) r.get(2, "v_rolling_mean")).doubleValue(), 1e-9);
        checkClose("the rolling mean of 3,4,5", 4.0, ((Number) r.get(4, "v_rolling_mean")).doubleValue(), 1e-9);

        DataFrame s = DataFrameAnalytics.rollingTrailing(df, "v", 2, "sum");
        checkClose("the rolling sum", 3.0, ((Number) s.get(1, "v_rolling_sum")).doubleValue(), 1e-9);

        // The centred variant keeps the truncated window at the edges.
        DataFrame c = DataFrameAnalytics.rolling(df, "v", 3,
                DataFrameAnalytics.WindowAggregation.MEAN);
        checkClose("the centred rolling mean", 2.0, ((Number) c.get(1, "v_rolling_mean")).doubleValue(), 1e-9);

        // A trailing window must never see the future.
        DataFrame t = DataFrameAnalytics.rolling(df, "v", 3,
                DataFrameAnalytics.WindowAggregation.MEAN,
                DataFrameAnalytics.WindowAlignment.TRAILING, 1);
        checkClose("the trailing mean at the first row", 1.0,
                ((Number) t.get(0, "v_rolling_mean")).doubleValue(), 1e-9);
    }

    private static void testEwm() {
        System.out.println("-- ewm --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(1.0);
        df.addRow(2.0);
        df.addRow(3.0);

        DataFrame e = DataFrameAnalytics.ewm(df, "v", 0.5, "ewm");
        // alpha=0.5: y0 = 1, y1 = 0.5*2 + 0.5*1 = 1.5, y2 = 0.5*3 + 0.5*1.5 = 2.25
        checkClose("the first ewm value", 1.0, ((Number) e.get(0, "ewm")).doubleValue(), 1e-9);
        checkClose("the second ewm value", 1.5, ((Number) e.get(1, "ewm")).doubleValue(), 1e-9);
        checkClose("the third ewm value", 2.25, ((Number) e.get(2, "ewm")).doubleValue(), 1e-9);
    }

    private static void testDescribe() {
        System.out.println("-- describe --");
        DataFrame df = numeric();
        Map<String, Map<String, Double>> d = DataFrameAnalytics.describe(df);
        checkEq("the description covers every column", 2, d.size());
        checkClose("the mean is reported", 3.0, d.get("x").get("mean"), 1e-9);
        checkClose("the min is reported", 1.0, d.get("x").get("min"), 1e-9);
        checkClose("the max is reported", 5.0, d.get("x").get("max"), 1e-9);
        checkClose("the count is reported", 5.0, d.get("x").get("count"), 1e-9);
    }

    private static void testMoments() {
        System.out.println("-- skew / kurtosis --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(1.0);
        df.addRow(2.0);
        df.addRow(3.0);
        df.addRow(4.0);
        df.addRow(100.0);

        double skew = DataFrameAnalytics.skew(df, "v");
        check("the skewness is positive for a right tail", skew > 0,
                "value=" + skew);
        double kurt = DataFrameAnalytics.kurtosis(df, "v");
        check("the excess kurtosis is positive for a heavy tail", kurt > 0,
                "value=" + kurt);
    }

    // ==================================================================
    // helpers
    // ==================================================================

    private static double meanOf(DataFrame df, String col) {
        double s = 0;
        int n = 0;
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, col);
            if (v instanceof Number) { s += ((Number) v).doubleValue(); n++; }
        }
        return n == 0 ? Double.NaN : s / n;
    }

    private static double sampleStdOf(DataFrame df, String col) {
        double m = meanOf(df, col);
        double s = 0;
        int n = 0;
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, col);
            if (v instanceof Number) { double d = ((Number) v).doubleValue() - m; s += d * d; n++; }
        }
        return n < 2 ? Double.NaN : Math.sqrt(s / (n - 1));
    }

    private static double minOf(DataFrame df, String col) {
        double m = Double.POSITIVE_INFINITY;
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, col);
            if (v instanceof Number) m = Math.min(m, ((Number) v).doubleValue());
        }
        return m;
    }

    private static double maxOf(DataFrame df, String col) {
        double m = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, col);
            if (v instanceof Number) m = Math.max(m, ((Number) v).doubleValue());
        }
        return m;
    }

    private static double medianOf(DataFrame df, String col) {
        java.util.List<Double> v = new java.util.ArrayList<>();
        for (int i = 0; i < df.rowCount(); i++) {
            Object o = df.get(i, col);
            if (o instanceof Number) v.add(((Number) o).doubleValue());
        }
        java.util.Collections.sort(v);
        int n = v.size();
        if (n == 0) return Double.NaN;
        return n % 2 == 1 ? v.get(n / 2) : (v.get(n / 2 - 1) + v.get(n / 2)) / 2.0;
    }

    private static double normOf(DataFrame df, String col, int row) {
        double s = 0;
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, col);
            if (v instanceof Number) s += ((Number) v).doubleValue() * ((Number) v).doubleValue();
        }
        return Math.sqrt(s);
    }

    private static boolean allFinite(DataFrame df, String col) {
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, col);
            if (!(v instanceof Number)) return false;
            if (Double.isNaN(((Number) v).doubleValue()) || Double.isInfinite(((Number) v).doubleValue())) {
                return false;
            }
        }
        return true;
    }
}
