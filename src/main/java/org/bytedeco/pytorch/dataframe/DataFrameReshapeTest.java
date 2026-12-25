package org.bytedeco.pytorch.dataframe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Enterprise-grade self-test suite for the reshaping and vectorisation
 * operators of the DataFrame engine.
 *
 * <p>Run with:</p>
 * <pre>
 *   java -cp "target/classes:$(cat /tmp/cp.txt)" \
 *        org.bytedeco.pytorch.dataframe.DataFrameReshapeTest
 * </pre>
 */
public final class DataFrameReshapeTest {
    private DataFrameReshapeTest() {}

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
        System.out.println("  DataFrame Reshape / Vectorize Enterprise Test Suite");
        System.out.println("======================================================================");

        testPivot();
        testPivotDuplicates();
        testPivotTable();
        testMelt();
        testCrosstab();
        testGetDummies();
        testCut();
        testQcut();
        testStack();
        testTransform();
        testMapAndApply();
        testPipe();
        testExplode();
        testNlargest();
        testItertuples();

        System.out.println();
        System.out.println("======================================================================");
        System.out.println("  Result: " + passed + " passed, " + failed + " failed");
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // fixtures
    // ==================================================================

    /** A long frame: id, channel, value. */
    private static DataFrame longFrame() {
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("channel", Column.DType.STRING);
        df.addColumn("value", Column.DType.FLOAT64);
        df.addRow(1L, "a", 10.0);
        df.addRow(1L, "b", 20.0);
        df.addRow(2L, "a", 30.0);
        df.addRow(2L, "b", 40.0);
        df.addRow(3L, "a", 50.0);
        df.addRow(3L, "b", 60.0);
        return df;
    }

    // ==================================================================
    // tests
    // ==================================================================

    private static void testPivot() {
        System.out.println("-- pivot --");
        DataFrame df = longFrame();
        DataFrame wide = DataFrameReshape.pivot(df, Arrays.asList("id"), "channel", "value");
        checkEq("the pivot has one row per id", 3, wide.rowCount());
        checkEq("the pivot has id plus two channels", 3, wide.columnCount());
        checkEq("the first cell", 10.0, wide.get(0, "a"));
        checkEq("the second cell", 20.0, wide.get(0, "b"));
        checkEq("the last row first channel", 50.0, wide.get(2, "a"));
        checkEq("the id column is preserved", 2L, wide.get(1, "id"));
    }

    private static void testPivotDuplicates() {
        System.out.println("-- pivot: duplicates --");
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("ch", Column.DType.STRING);
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(1L, "a", 1.0);
        df.addRow(1L, "a", 2.0);
        boolean threw = false;
        try {
            DataFrameReshape.pivot(df, Arrays.asList("id"), "ch", "v");
        } catch (IllegalStateException e) {
            threw = true;
        }
        check("a duplicated pivot cell raises an error", threw, "the ambiguity is not silently averaged");
    }

    private static void testPivotTable() {
        System.out.println("-- pivot table --");
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("ch", Column.DType.STRING);
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(1L, "a", 1.0);
        df.addRow(1L, "a", 3.0);
        df.addRow(1L, "b", 10.0);

        DataFrame sum = DataFrameReshape.pivotTable(df, Arrays.asList("id"), Arrays.asList("ch"),
                Arrays.asList("v"), AggFunction.SUM, null);
        checkEq("the pivot table has one row", 1, sum.rowCount());
        checkEq("the sum of the duplicated cell", 4.0, sum.get(0, "a_v"));
        checkEq("the single cell", 10.0, sum.get(0, "b_v"));

        DataFrame mean = DataFrameReshape.pivotTable(df, Arrays.asList("id"), Arrays.asList("ch"),
                Arrays.asList("v"), AggFunction.MEAN, null);
        checkEq("the mean of the duplicated cell", 2.0, mean.get(0, "a_v"));

        DataFrame count = DataFrameReshape.pivotTable(df, Arrays.asList("id"), Arrays.asList("ch"),
                Arrays.asList("v"), AggFunction.COUNT, null);
        checkEq("the count of the duplicated cell", 2.0, count.get(0, "a_v"));

        DataFrame max = DataFrameReshape.pivotTable(df, Arrays.asList("id"), Arrays.asList("ch"),
                Arrays.asList("v"), AggFunction.MAX, null);
        checkEq("the max of the duplicated cell", 3.0, max.get(0, "a_v"));

        DataFrame min = DataFrameReshape.pivotTable(df, Arrays.asList("id"), Arrays.asList("ch"),
                Arrays.asList("v"), AggFunction.MIN, null);
        checkEq("the min of the duplicated cell", 1.0, min.get(0, "a_v"));
    }

    private static void testMelt() {
        System.out.println("-- melt --");
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("t0", Column.DType.FLOAT64);
        df.addColumn("t1", Column.DType.FLOAT64);
        df.addRow(1L, 1.0, 2.0);
        df.addRow(2L, 3.0, 4.0);

        DataFrame longDf = DataFrameReshape.melt(df, Arrays.asList("id"), null, "variable", "value");
        checkEq("the melted frame has one row per cell", 4, longDf.rowCount());
        checkEq("the melted frame has three columns", 3, longDf.columnCount());
        checkEq("the first variable name", "t0", longDf.get(0, "variable"));
        checkEq("the first value", 1.0, longDf.get(0, "value"));
        checkEq("the second variable name", "t1", longDf.get(1, "variable"));
        checkEq("the second value", 2.0, longDf.get(1, "value"));
        checkEq("the id is preserved", 2L, longDf.get(3, "id"));

        DataFrame onlyT0 = DataFrameReshape.melt(df, Arrays.asList("id"), Arrays.asList("t0"), "variable", "value");
        checkEq("only the requested column is melted", 2, onlyT0.rowCount());
    }

    private static void testCrosstab() {
        System.out.println("-- crosstab --");
        DataFrame df = new DataFrame();
        df.addColumn("gender", Column.DType.STRING);
        df.addColumn("smoker", Column.DType.STRING);
        df.addRow("m", "yes");
        df.addRow("m", "no");
        df.addRow("f", "no");
        df.addRow("f", "no");

        DataFrame ct = DataFrameReshape.crosstab(df, "gender", "smoker");
        checkEq("the crosstab has one row per gender", 2, ct.rowCount());
        // The genders are sorted, so "f" comes first.
        checkEq("the first row label", "f", ct.get(0, "gender"));
        checkEq("the first row, no smoker", 2.0, ct.get(0, "no"));
        checkEq("the first row, smoker", 0.0, ct.get(0, "yes"));
        checkEq("the second row, no smoker", 1.0, ct.get(1, "no"));

        DataFrame norm = DataFrameReshape.crosstab(df, "gender", "smoker", "index");
        checkClose("the row-normalised share", 1.0, ((Number) norm.get(0, "no")).doubleValue(), 1e-9);
        checkClose("the row-normalised share", 0.0, ((Number) norm.get(0, "yes")).doubleValue(), 1e-9);
    }

    private static void testGetDummies() {
        System.out.println("-- get dummies --");
        DataFrame df = new DataFrame();
        df.addColumn("kind", Column.DType.STRING);
        df.addColumn("x", Column.DType.INT64);
        df.addRow("cat", 1L);
        df.addRow("dog", 2L);
        df.addRow("cat", 3L);

        DataFrame dummies = DataFrameReshape.getDummies(df, Arrays.asList("kind"));
        checkEq("the dummies add two columns", 4, dummies.columnCount());
        checkEq("the cat indicator", 1L, dummies.get(0, "kind_cat"));
        checkEq("the dog indicator", 0L, dummies.get(0, "kind_dog"));
        checkEq("the dog indicator", 1L, dummies.get(1, "kind_dog"));
        checkEq("the original column survives", "cat", dummies.get(0, "kind"));

        DataFrame dropped = DataFrameReshape.getDummies(df, Arrays.asList("kind"), true, Column.DType.INT64);
        checkEq("dropping the first category removes one column", 3, dropped.columnCount());
    }

    private static void testCut() {
        System.out.println("-- cut --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(0.0);
        df.addRow(2.5);
        df.addRow(5.0);
        df.addRow(7.5);

        DataFrame cut = DataFrameReshape.cut(df, "v", 4);
        checkEq("the binned column exists", true, cut.hasColumn("v"));
        check("the labels are distinct", !cut.get(0, "v").equals(cut.get(3, "v")),
                "first=" + cut.get(0, "v") + " last=" + cut.get(3, "v"));

        List<String> labels = Arrays.asList("low", "mid", "high");
        DataFrame labelled = DataFrameReshape.cut(df, "v", 3, labels, true, true, "bin");
        checkEq("the first label", "low", labelled.get(0, "bin"));
        checkEq("the last label", "high", labelled.get(3, "bin"));
    }

    private static void testQcut() {
        System.out.println("-- qcut --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        for (int i = 0; i < 10; i++) df.addRow((double) i);

        DataFrame q = DataFrameReshape.qcut(df, "v", 4);
        // With the values 0..9 and 4 quantiles, the edges are 0, 2.25, 4.5,
        // 6.75 and 9, so the bins hold {0,1,2}, {3,4,5}, {6,7} and {8,9}.
        check("the lowest values share a bin", q.get(0, "v").equals(q.get(2, "v")),
                "v0=" + q.get(0, "v") + " v2=" + q.get(2, "v"));
        check("the bins change across the quantiles", !q.get(2, "v").equals(q.get(3, "v")),
                "v2=" + q.get(2, "v") + " v3=" + q.get(3, "v"));
        check("the highest values share the last bin", q.get(8, "v").equals(q.get(9, "v")),
                "v8=" + q.get(8, "v") + " v9=" + q.get(9, "v"));
        check("there are exactly four bins",
                new java.util.HashSet<>(Arrays.asList(
                        q.get(0, "v"), q.get(3, "v"), q.get(6, "v"), q.get(9, "v"))).size() == 4,
                "bins=" + q.get(0, "v") + ", " + q.get(3, "v") + ", " + q.get(6, "v") + ", " + q.get(9, "v"));
    }

    private static void testStack() {
        System.out.println("-- stack --");
        DataFrame df = new DataFrame();
        df.addColumn("a", Column.DType.FLOAT64);
        df.addColumn("b", Column.DType.FLOAT64);
        df.addRow(1.0, 2.0);

        DataFrame stacked = DataFrameReshape.stack(df, false, "level");
        checkEq("the stacked frame has one row per cell", 2, stacked.rowCount());
        checkEq("the level name", "a", stacked.get(0, "level"));
        checkEq("the value", 1.0, stacked.get(0, "value"));
    }

    private static void testTransform() {
        System.out.println("-- transform --");
        DataFrame df = new DataFrame();
        df.addColumn("reward", Column.DType.INT64);
        df.addRow(1L);
        df.addRow(2L);
        df.addRow(3L);

        DataFrame t = DataFrameVectorize.transform(df, "reward", v -> ((Number) v).doubleValue() / 2.0);
        checkEq("the transformed column is promoted to float", Column.DType.FLOAT64,
                t.requireColumn("reward").dtype());
        checkEq("the transformed value", 0.5, t.get(0, "reward"));
        checkEq("the source frame is untouched", 1L, df.get(0, "reward"));

        DataFrame t2 = DataFrameVectorize.transform(df, "reward", v -> "r" + v, "label");
        checkEq("the new column exists", true, t2.hasColumn("label"));
        checkEq("the new column value", "r1", t2.get(0, "label"));
        checkEq("the original column survives", 1L, t2.get(0, "reward"));

        DataFrame nulls = new DataFrame();
        nulls.addColumn("v", Column.DType.FLOAT64);
        nulls.addRow(1.0);
        nulls.addRow(null);
        DataFrame nt = DataFrameVectorize.transform(nulls, "v", v -> v);
        checkEq("a null input yields a null output", null, nt.get(1, "v"));
    }

    private static void testMapAndApply() {
        System.out.println("-- map / apply --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.INT64);
        df.addColumn("w", Column.DType.INT64);
        df.addRow(1L, 10L);
        df.addRow(2L, 20L);

        List<Object> mapped = DataFrameVectorize.map(df, "v", v -> ((Number) v).doubleValue() * 3);
        checkEq("the map length", 2, mapped.size());
        checkEq("the mapped value", 3.0, mapped.get(0));

        DataFrame cols = DataFrameVectorize.applyColumns(df, (name, values) -> {
            List<Object> out = new ArrayList<>();
            for (Object v : values) out.add(((Number) v).doubleValue() + 1.0);
            return out;
        });
        checkEq("every column is transformed", 2.0, cols.get(0, "v"));
        checkEq("every column is transformed", 11.0, cols.get(0, "w"));

        List<Object> rows = DataFrameVectorize.applyRows(df,
                r -> ((Number) r.get("v")).doubleValue() + ((Number) r.get("w")).doubleValue());        checkEq("the row result", 11.0, rows.get(0));
    }

    private static void testPipe() {
        System.out.println("-- pipe --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addRow(1.0);
        df.addRow(2.0);
        df.addRow(3.0);

        DataFrame out = DataFrameVectorize.pipe(df,
                f -> DataFrameVectorize.transform(f, "v", x -> -((Number) x).doubleValue()),
                f -> DataFrameAnalytics.zscore(f));
        check("the pipeline produced a scaled column", out.get(0, "v") instanceof Double,
                "value=" + out.get(0, "v"));
        // After the negation the values are -1, -2, -3, whose z-scores are
        // +1, 0 and -1 respectively.
        checkClose("the first z-score is positive", 1.0, ((Number) out.get(0, "v")).doubleValue(), 1e-4);
        checkClose("the second z-score is zero", 0.0, ((Number) out.get(1, "v")).doubleValue(), 1e-4);
        checkClose("the last z-score is negative", -1.0, ((Number) out.get(2, "v")).doubleValue(), 1e-4);
    }

    private static void testExplode() {
        System.out.println("-- explode --");
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("tags", Column.DType.LIST);
        df.addRow(1L, Arrays.asList("x", "y"));
        df.addRow(2L, Arrays.asList("z"));
        df.addRow(3L, null);

        DataFrame ex = DataFrameVectorize.explode(df, "tags");
        checkEq("the exploded frame has one row per item", 4, ex.rowCount());
        checkEq("the first item", "x", ex.get(0, "tags"));
        checkEq("the second item", "y", ex.get(1, "tags"));
        checkEq("the third item", "z", ex.get(2, "tags"));
        checkEq("the null row is kept", null, ex.get(3, "tags"));
        checkEq("the other columns are copied", 2L, ex.get(2, "id"));

        DataFrame dropped = DataFrameVectorize.explode(df, "tags", null, true);
        checkEq("dropping the nulls removes one row", 3, dropped.rowCount());
    }

    private static void testNlargest() {
        System.out.println("-- nlargest / nsmallest --");
        DataFrame df = new DataFrame();
        df.addColumn("v", Column.DType.FLOAT64);
        df.addColumn("k", Column.DType.STRING);
        df.addRow(1.0, "a");
        df.addRow(5.0, "b");
        df.addRow(3.0, "c");

        DataFrame big = DataFrameVectorize.nlargest(df, "v", 2);
        checkEq("the two largest rows", 2, big.rowCount());
        checkEq("the largest value", 5.0, big.get(0, "v"));
        checkEq("the second largest value", 3.0, big.get(1, "v"));

        DataFrame small = DataFrameVectorize.nsmallest(df, "v", 2);
        checkEq("the smallest value", 1.0, small.get(0, "v"));
        checkEq("the second smallest value", 3.0, small.get(1, "v"));

        DataFrame multi = DataFrameVectorize.nlargest(df, Arrays.asList("v", "k"), 1);
        checkEq("the multi-column ranking", 1, multi.rowCount());
    }

    private static void testItertuples() {
        System.out.println("-- itertuples / iterrows --");
        DataFrame df = new DataFrame();
        df.addColumn("a", Column.DType.INT64);
        df.addColumn("b", Column.DType.STRING);
        df.addRow(1L, "x");
        df.addRow(2L, "y");

        List<DataFrameVectorize.Tuple> tuples = new ArrayList<>();
        for (DataFrameVectorize.Tuple t : DataFrameVectorize.itertuples(df)) tuples.add(t);
        checkEq("the tuple count", 2, tuples.size());
        checkEq("the tuple value by position", 1L, tuples.get(0).get(0));
        checkEq("the tuple value by name", "y", tuples.get(1).get("b"));
        checkEq("the tuple index", 1, tuples.get(1).index());

        int count = 0;
        for (Map<String, Object> row : DataFrameVectorize.iterrows(df)) count++;
        checkEq("the row count", 2, count);
    }
}
