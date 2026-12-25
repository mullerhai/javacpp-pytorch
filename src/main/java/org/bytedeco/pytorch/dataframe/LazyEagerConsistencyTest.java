package org.bytedeco.pytorch.dataframe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Enterprise-grade self-test suite that pins down the <b>semantic
 * equivalence</b> between the eager {@link DataFrame} path and the lazy
 * {@link LazyDataFrame} path.
 *
 * <h2>Why this suite exists</h2>
 * <p>A lazy engine is only trustworthy if it produces <em>exactly</em> the
 * same rows, in the same order, with the same values as the eager engine.
 * Any divergence is a silent data-corruption bug: the training pipeline
 * works, the metrics look plausible, and the model is quietly wrong.</p>
 *
 * <p>Every check below therefore computes the same logical query twice —
 * once eagerly, once lazily — and asserts that the two results are
 * identical, cell by cell.</p>
 *
 * <p>Run with:</p>
 * <pre>
 *   java -cp "target/classes:$(cat /tmp/cp.txt)" \
 *        org.bytedeco.pytorch.dataframe.LazyEagerConsistencyTest
 * </pre>
 */
public final class LazyEagerConsistencyTest {
    private LazyEagerConsistencyTest() {}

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

    /**
     * Assert that two frames have the same shape, the same column names and
     * the same values.
     */
    private static void assertSame(String name, DataFrame eager, DataFrame lazy) {
        if (eager.rowCount() != lazy.rowCount()) {
            check(name, false, "row count eager=" + eager.rowCount() + " lazy=" + lazy.rowCount());
            return;
        }
        List<String> ec = eager.columnNames();
        List<String> lc = lazy.columnNames();
        if (!ec.equals(lc)) {
            check(name, false, "columns eager=" + ec + " lazy=" + lc);
            return;
        }
        for (int i = 0; i < eager.rowCount(); i++) {
            for (String c : ec) {
                Object a = eager.get(i, c);
                Object b = lazy.get(i, c);
                if (!sameValue(a, b)) {
                    check(name, false, "row " + i + " column " + c
                            + " eager=" + a + " lazy=" + b);
                    return;
                }
            }
        }
        check(name, true, "rows=" + eager.rowCount() + " cols=" + ec);
    }

    /** Compare two cell values, treating the numeric types as equal when the
     *  values are numerically equal. */
    private static boolean sameValue(Object a, Object b) {
        if (a == null && b == null) return true;
        if (a == null || b == null) return false;
        if (a instanceof Number && b instanceof Number) {
            double x = ((Number) a).doubleValue();
            double y = ((Number) b).doubleValue();
            if (Double.isNaN(x) && Double.isNaN(y)) return true;
            return x == y;
        }
        return a.equals(b);
    }

    public static void main(String[] args) throws Exception {
        System.out.println("======================================================================");
        System.out.println("  Lazy / Eager Semantic Consistency Test Suite");
        System.out.println("======================================================================");

        testSelectConsistency();
        testWithColumnConsistency();
        testFilterConsistency();
        testSortConsistency();
        testNullOrderingConsistency();
        testLimitConsistency();
        testHeadTailConsistency();
        testDropRenameConsistency();
        testUniqueConsistency();
        testTopKConsistency();
        testGroupByConsistency();
        testOptimizedVsUnoptimized();
        testStreamingConsistency();
        testExpressionArithmetic();
        testExpressionNullSemantics();
        testExpressionComparison();
        testQueryEvalConsistency();
        testOptimizedPlanIsSemanticallyEqual();
        testFrameGlobalExpressionsAreNotPushed();
        testStreamingWithFrameGlobalExpressions();
        testSortNullsLast();
        testStableSortForTies();
        testChunkSafetyClassification();

        System.out.println();
        System.out.println("======================================================================");
        System.out.println("  Result: " + passed + " passed, " + failed + " failed");
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // fixtures
    // ==================================================================

    /** A frame with mixed types, nulls and ties — the adversarial case. */
    private static DataFrame frame() {
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("grp", Column.DType.STRING);
        df.addColumn("val", Column.DType.FLOAT64);
        df.addColumn("cnt", Column.DType.INT64);
        df.addRow(1L, "a", 1.5, 10L);
        df.addRow(2L, "b", 2.5, 20L);
        df.addRow(3L, "a", 3.5, 30L);
        df.addRow(4L, "c", null, 40L);
        df.addRow(5L, "b", 1.5, 50L);
        df.addRow(6L, "a", 2.5, 60L);
        return df;
    }

    // ==================================================================
    // tests
    // ==================================================================

    private static void testSelectConsistency() {
        System.out.println("-- select --");
        DataFrame df = frame();
        DataFrame eager = df.select("id", "val");
        DataFrame lazy = df.lazy().select("id", "val").collect();
        assertSame("select(names) matches", eager, lazy);

        DataFrame eager2 = df.select(Functions.col("id"), Functions.col("val").multiply(2.0));
        DataFrame lazy2 = df.lazy()
                .select(Functions.col("id"), Functions.col("val").multiply(2.0))
                .collect();
        assertSame("select(exprs) matches", eager2, lazy2);
    }

    private static void testWithColumnConsistency() {
        System.out.println("-- withColumn --");
        DataFrame df = frame();
        DataFrame eager = df.withColumn("dbl", Functions.col("val").multiply(2.0));
        DataFrame lazy = df.lazy().withColumn("dbl", Functions.col("val").multiply(2.0)).collect();
        assertSame("withColumn matches", eager, lazy);

        // Overwriting an existing column must behave identically.
        DataFrame eager2 = df.withColumn("val", Functions.col("val").plus(1.0));
        DataFrame lazy2 = df.lazy().withColumn("val", Functions.col("val").plus(1.0)).collect();
        assertSame("withColumn over an existing column matches", eager2, lazy2);
    }

    private static void testFilterConsistency() {
        System.out.println("-- filter --");
        DataFrame df = frame();
        DataFrame eager = df.filter(Functions.col("val").gt(1.5));
        DataFrame lazy = df.lazy().filter(Functions.col("val").gt(1.5)).collect();
        assertSame("filter matches", eager, lazy);

        // A filter that references a null value must drop the row in both paths.
        DataFrame eager2 = df.filter(Functions.col("val").gt(0.0));
        DataFrame lazy2 = df.lazy().filter(Functions.col("val").gt(0.0)).collect();
        assertSame("filter over nulls matches", eager2, lazy2);
    }

    private static void testSortConsistency() {
        System.out.println("-- sort --");
        DataFrame df = frame();
        DataFrame eager = df.sortValues("val", true);
        DataFrame lazy = df.lazy().sort(Functions.asc("val")).collect();
        assertSame("sort ascending matches", eager, lazy);

        DataFrame eager2 = df.sortValues("val", false);
        DataFrame lazy2 = df.lazy().sort(Functions.desc("val")).collect();
        assertSame("sort descending matches", eager2, lazy2);

        // Sorting on a string column.
        DataFrame eager3 = df.sortValues("grp", true);
        DataFrame lazy3 = df.lazy().sort(Functions.asc("grp")).collect();
        assertSame("sort on a string column matches", eager3, lazy3);
    }

    private static void testNullOrderingConsistency() {
        System.out.println("-- null ordering --");
        DataFrame df = frame();
        // The eager sortValues uses DataFrame.compareVals, which puts nulls
        // first. The lazy sortByExpressions uses Expression.compareVals,
        // which also puts nulls first — but only if the two agree on the
        // tie-breaking of equal values.
        DataFrame eager = df.sortValues("val", true);
        DataFrame lazy = df.lazy().sort(Functions.asc("val")).collect();
        assertSame("null ordering matches", eager, lazy);
    }

    private static void testLimitConsistency() {
        System.out.println("-- limit / head / tail --");
        DataFrame df = frame();
        assertSame("limit matches", df.head(3), df.lazy().limit(3).collect());
        assertSame("head matches", df.head(2), df.lazy().head(2).collect());
        assertSame("tail matches", df.tail(2), df.lazy().tail(2).collect());
    }

    private static void testHeadTailConsistency() {
        System.out.println("-- head / tail beyond the frame --");
        DataFrame df = frame();
        assertSame("head beyond the frame matches", df.head(100), df.lazy().head(100).collect());
        assertSame("tail beyond the frame matches", df.tail(100), df.lazy().tail(100).collect());
    }

    private static void testDropRenameConsistency() {
        System.out.println("-- drop / rename --");
        DataFrame df = frame();
        DataFrame eager = df.copy();
        eager.renameColumn("grp", "group");
        DataFrame lazy = df.lazy().rename("grp", "group").collect();
        assertSame("rename matches", eager, lazy);
    }

    private static void testUniqueConsistency() {
        System.out.println("-- unique --");
        DataFrame df = frame();
        assertSame("unique matches", df.dropDuplicates(), df.lazy().unique().collect());
    }

    private static void testTopKConsistency() {
        System.out.println("-- topK --");
        DataFrame df = frame();
        DataFrame eager = df.sortValues("val", false).head(3);
        DataFrame lazy = df.lazy().topK(3, "val", false).collect();
        assertSame("topK matches", eager, lazy);
    }

    private static void testGroupByConsistency() throws Exception {
        System.out.println("-- groupBy --");
        DataFrame df = frame();
        DataFrame eager = df.groupBy("grp").agg(Functions.col("val").sum().alias("total"));
        DataFrame lazy = df.lazy().groupBy("grp").agg(Functions.col("val").sum().alias("total")).collect();
        assertSame("groupBy agg matches", eager, lazy);
    }

    private static void testOptimizedVsUnoptimized() {
        System.out.println("-- optimized vs unoptimized --");
        DataFrame df = frame();
        // A plan where the optimizer pushes a filter past a withColumn.
        LazyDataFrame plan = df.lazy()
                .withColumn("dbl", Functions.col("val").multiply(2.0))
                .filter(Functions.col("grp").eq("a"));
        DataFrame optimized = plan.collect(true);
        DataFrame unoptimized = plan.collect(false);
        assertSame("the optimized plan matches the logical plan", unoptimized, optimized);

        // The optimizer must also produce the same result as the eager path.
        DataFrame eager = df.withColumn("dbl", Functions.col("val").multiply(2.0))
                .filter(Functions.col("grp").eq("a"));
        assertSame("the optimized plan matches the eager path", eager, optimized);
    }

    private static void testStreamingConsistency() {
        System.out.println("-- streaming --");
        DataFrame df = frame();
        DataFrame eager = df.withColumn("dbl", Functions.col("val").multiply(2.0))
                .filter(Functions.col("grp").eq("a"));
        DataFrame streamed = df.lazy()
                .withColumn("dbl", Functions.col("val").multiply(2.0))
                .filter(Functions.col("grp").eq("a"))
                .collectStreaming(2);
        assertSame("the streaming plan matches the eager path", eager, streamed);
    }

    private static void testExpressionArithmetic() {
        System.out.println("-- expression arithmetic --");
        DataFrame df = frame();
        Expression[] exprs = {
                Functions.col("val").plus(1.0),
                Functions.col("val").minus(1.0),
                Functions.col("val").multiply(2.0),
                Functions.col("val").divide(2.0),
                Functions.col("cnt").plus(Functions.col("cnt")),
        };
        for (Expression e : exprs) {
            DataFrame eager = df.withColumn("out", e);
            DataFrame lazy = df.lazy().withColumn("out", e).collect();
            assertSame("arithmetic '" + e + "' matches", eager, lazy);
        }
    }

    private static void testExpressionNullSemantics() {
        System.out.println("-- expression null semantics --");
        DataFrame df = frame();
        // A null operand must propagate a null result in both paths, and the
        // resulting column dtype must agree as well.
        Expression e = Functions.col("val").plus(1.0);
        DataFrame eager = df.withColumn("out", e);
        DataFrame lazy = df.lazy().withColumn("out", e).collect();
        assertSame("null propagation matches", eager, lazy);
        check("the null row stays null in both paths",
                eager.get(3, "out") == null && lazy.get(3, "out") == null,
                "eager=" + eager.get(3, "out") + " lazy=" + lazy.get(3, "out"));
    }

    private static void testExpressionComparison() {
        System.out.println("-- expression comparison --");
        DataFrame df = frame();
        Expression[] exprs = {
                Functions.col("val").gt(1.5),
                Functions.col("val").lt(1.5),
                Functions.col("val").eq(1.5),
                Functions.col("grp").eq("a"),
                Functions.col("val").isBetween(1.5, 3.0),
                Functions.col("val").isIn(1.5, 2.5),
        };
        for (Expression e : exprs) {
            DataFrame eager = df.withColumn("out", e);
            DataFrame lazy = df.lazy().withColumn("out", e).collect();
            assertSame("comparison '" + e + "' matches", eager, lazy);
        }
    }

    private static void testQueryEvalConsistency() {
        System.out.println("-- QueryEval --");
        DataFrame df = frame();
        // The string parser must produce the same result as the typed API.
        DataFrame byString = df.query("val > 1.5");
        DataFrame byExpression = df.filter(Functions.col("val").gt(1.5));
        assertSame("query(string) matches the typed filter", byExpression, byString);

        DataFrame evalString = QueryEval.eval(df, "out = val * 2");
        DataFrame evalExpression = df.withColumn("out", Functions.col("val").multiply(2.0));
        assertSame("eval(string) matches the typed withColumn", evalExpression, evalString);

        // And the lazy path must agree with both.
        DataFrame lazy = df.lazy().filter(Functions.col("val").gt(1.5)).collect();
        assertSame("the lazy filter matches the query result", byString, lazy);

        // The regex *search* filter is a different operation and must not
        // silently return the whole frame.
        DataFrame searched = df.filter("1.5");
        check("the regex search returns only the matching rows", searched.rowCount() < df.rowCount(),
                "matched=" + searched.rowCount() + " of " + df.rowCount());
        check("the regex search keeps the column count", df.columnCount() == searched.columnCount(),
                "cols=" + searched.columnCount());
        // Every returned row must actually contain the pattern.
        boolean allMatch = true;
        for (int i = 0; i < searched.rowCount(); i++) {
            StringBuilder sb = new StringBuilder();
            for (String c : searched.columnNames()) sb.append(searched.get(i, c)).append(' ');
            if (!sb.toString().contains("1.5")) allMatch = false;
        }
        check("every searched row contains the pattern", allMatch,
                "the search must not return non-matching rows");
    }

    private static void testOptimizedPlanIsSemanticallyEqual() {
        System.out.println("-- optimized plan semantics --");
        DataFrame df = frame();
        // A filter that DOES depend on the derived column must not be pushed
        // past it: the optimizer has to respect the dependency.
        LazyDataFrame plan = df.lazy()
                .withColumn("dbl", Functions.col("val").multiply(2.0))
                .filter(Functions.col("dbl").gt(4.0));
        DataFrame optimized = plan.collect(true);
        DataFrame unoptimized = plan.collect(false);
        assertSame("a dependent filter is not pushed past its dependency",
                unoptimized, optimized);

        DataFrame eager = df.withColumn("dbl", Functions.col("val").multiply(2.0))
                .filter(Functions.col("dbl").gt(4.0));
        assertSame("the dependent filter matches the eager path", eager, optimized);
    }

    /**
     * A frame-global expression (an aggregation) sees the whole frame. If
     * the optimizer pushed it past a filter, its value would change from
     * "the sum of everything" to "the sum of the surviving rows".
     */
    private static void testFrameGlobalExpressionsAreNotPushed() {
        System.out.println("-- frame-global expressions --");
        DataFrame df = frame();
        LazyDataFrame plan = df.lazy()
                .withColumn("total", Functions.col("val").sum())
                .filter(Functions.col("grp").eq("a"));
        DataFrame optimized = plan.collect(true);
        DataFrame logical = plan.collect(false);
        DataFrame eager = df.withColumn("total", Functions.col("val").sum())
                .filter(Functions.col("grp").eq("a"));
        assertSame("the aggregation is not pushed past the filter", logical, optimized);
        assertSame("the aggregation matches the eager path", eager, optimized);
        check("the aggregation sees the whole frame",
                ((Number) optimized.get(0, "total")).doubleValue() == 11.5,
                "total=" + optimized.get(0, "total")
                        + " (expected 11.5, the sum of every non-null row)");

        // The same must hold for every frame-global expression kind.
        Expression[] globalExprs = {
                Functions.col("val").sum(),
                Functions.col("val").mean(),
                Functions.col("val").max(),
                Functions.col("val").min(),
                Functions.col("val").median(),
                Functions.col("val").quantile(0.5),
                Functions.col("val").nUnique(),
        };
        for (Expression e : globalExprs) {
            LazyDataFrame p = df.lazy()
                    .withColumn("g", e)
                    .filter(Functions.col("grp").eq("a"));
            DataFrame o = p.collect(true);
            DataFrame l = p.collect(false);
            assertSame("the global expression '" + e.suggestedName() + "' is not pushed",
                    l, o);
        }
    }

    /**
     * The streaming collector must not evaluate a frame-global expression on
     * a chunk: the sum of a chunk is not the sum of the frame.
     */
    private static void testStreamingWithFrameGlobalExpressions() {
        System.out.println("-- streaming with frame-global expressions --");
        DataFrame df = frame();
        DataFrame normal = df.lazy()
                .withColumn("total", Functions.col("val").sum())
                .collect();
        DataFrame streamed = df.lazy()
                .withColumn("total", Functions.col("val").sum())
                .collectStreaming(2);
        assertSame("the streamed aggregation matches the whole-frame one", normal, streamed);

        // A row-local plan must still be streamed correctly.
        DataFrame localNormal = df.lazy()
                .withColumn("dbl", Functions.col("val").multiply(2.0))
                .collect();
        DataFrame localStreamed = df.lazy()
                .withColumn("dbl", Functions.col("val").multiply(2.0))
                .collectStreaming(2);
        assertSame("the streamed row-local plan matches", localNormal, localStreamed);

        // A limit must not be applied per chunk.
        DataFrame limitNormal = df.lazy().limit(2).collect();
        DataFrame limitStreamed = df.lazy().limit(2).collectStreaming(2);
        assertSame("the streamed limit matches", limitNormal, limitStreamed);
        check("the streamed limit keeps the row count", limitStreamed.rowCount() == 2,
                "rows=" + limitStreamed.rowCount());

        // A global sort must not be applied per chunk.
        DataFrame sortNormal = df.lazy().sort(Functions.asc("val")).collect();
        DataFrame sortStreamed = df.lazy().sort(Functions.asc("val")).collectStreaming(2);
        assertSame("the streamed sort matches", sortNormal, sortStreamed);
    }

    /** The null placement option must be honoured identically in both paths. */
    private static void testSortNullsLast() {
        System.out.println("-- sort null placement --");
        DataFrame df = frame();
        DataFrame lazyNullsLast = df.lazy()
                .sort(Functions.asc("val"), true, true)
                .collect();
        // The null must now be at the end, not at the beginning.
        check("the null sorts last when requested",
                lazyNullsLast.get(lazyNullsLast.rowCount() - 1, "val") == null,
                "last value=" + lazyNullsLast.get(lazyNullsLast.rowCount() - 1, "val"));

        // The eager path must agree.
        DataFrame eagerNullsLast = df.sortValues(new String[]{"val"}, new boolean[]{true}, true);
        assertSame("the eager and lazy null placements agree", eagerNullsLast, lazyNullsLast);
    }

    /**
     * Rows with equal sort keys must keep their original relative order, in
     * both paths. Without a stable sort, the two paths could disagree on the
     * order of the tied rows.
     */
    private static void testStableSortForTies() {
        System.out.println("-- stable sort for ties --");
        DataFrame df = frame();
        // Two rows share the value 1.5 and two share 2.5.
        DataFrame eager = df.sortValues("val", true);
        DataFrame lazy = df.lazy().sort(Functions.asc("val")).collect();
        assertSame("the tied rows keep the same order", eager, lazy);

        // Explicitly: within the tie group, the original id order is kept.
        // The null row sorts first by default, so the tie group starts after it.
        List<Integer> tieIds = new ArrayList<>();
        for (int i = 0; i < eager.rowCount(); i++) {
            Object v = eager.get(i, "val");
            if (v instanceof Number && ((Number) v).doubleValue() == 1.5) {
                tieIds.add(((Number) eager.get(i, "id")).intValue());
            }
        }
        check("the tie group was found", tieIds.size() == 2,
                "tie ids=" + tieIds);
        check("the tie group keeps the original order",
                tieIds.size() == 2 && tieIds.get(0) < tieIds.get(1),
                "tie ids=" + tieIds);
    }

    /** The chunk-safety classification must be correct. */
    private static void testChunkSafetyClassification() {
        System.out.println("-- chunk safety classification --");
        check("a row-local expression is row-local",
                Functions.col("val").multiply(2.0).isRowLocal(), "arithmetic");
        check("an aggregation is not row-local",
                !Functions.col("val").sum().isRowLocal(), "sum");
        check("a quantile is not row-local",
                !Functions.col("val").quantile(0.5).isRowLocal(), "quantile");
        check("a comparison is row-local",
                Functions.col("val").gt(1.0).isRowLocal(), "comparison");
        check("a cast is row-local",
                Functions.col("val").cast(Column.DType.INT32).isRowLocal(), "cast");
    }
}
