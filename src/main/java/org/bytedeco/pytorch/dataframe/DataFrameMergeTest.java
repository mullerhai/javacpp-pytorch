package org.bytedeco.pytorch.dataframe;

import java.util.Arrays;
import java.util.List;

/**
 * Enterprise-grade self-test suite for the relational join engine.
 *
 * <p>Run with:</p>
 * <pre>
 *   java -cp "target/classes:$(cat /tmp/cp.txt)" \
 *        org.bytedeco.pytorch.dataframe.DataFrameMergeTest
 * </pre>
 */
public final class DataFrameMergeTest {
    private DataFrameMergeTest() {}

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

    public static void main(String[] args) {
        System.out.println("======================================================================");
        System.out.println("  DataFrame Merge Enterprise Test Suite");
        System.out.println("======================================================================");

        testInner();
        testLeft();
        testRight();
        testOuter();
        testManyToMany();
        testCompositeKeys();
        testDifferentKeyNames();
        testSuffixes();
        testIndicator();
        testValidate();
        testNullKeys();

        System.out.println();
        System.out.println("======================================================================");
        System.out.println("  Result: " + passed + " passed, " + failed + " failed");
        System.out.println("======================================================================");
        if (failed > 0) System.exit(1);
    }

    // ==================================================================
    // fixtures
    // ==================================================================

    private static DataFrame left() {
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("lval", Column.DType.STRING);
        df.addRow(1L, "a");
        df.addRow(2L, "b");
        df.addRow(3L, "c");
        return df;
    }

    private static DataFrame right() {
        DataFrame df = new DataFrame();
        df.addColumn("id", Column.DType.INT64);
        df.addColumn("rval", Column.DType.STRING);
        df.addRow(2L, "B");
        df.addRow(3L, "C");
        df.addRow(4L, "D");
        return df;
    }

    // ==================================================================
    // tests
    // ==================================================================

    private static void testInner() {
        System.out.println("-- inner join --");
        DataFrame out = DataFrameMerge.merge(left(), right(), "id", "id", DataFrameMerge.How.INNER);
        checkEq("the inner join keeps only the matching rows", 2, out.rowCount());
        checkEq("the left value", "b", out.get(0, "lval"));
        checkEq("the right value", "B", out.get(0, "rval"));
        checkEq("the second left value", "c", out.get(1, "lval"));
    }

    private static void testLeft() {
        System.out.println("-- left join --");
        DataFrame out = DataFrameMerge.merge(left(), right(), "id", "id", DataFrameMerge.How.LEFT);
        checkEq("the left join keeps every left row", 3, out.rowCount());
        checkEq("the unmatched row has a null right value", null, out.get(0, "rval"));
        checkEq("the unmatched row keeps its left value", "a", out.get(0, "lval"));
        checkEq("the matched row", "B", out.get(1, "rval"));
    }

    private static void testRight() {
        System.out.println("-- right join --");
        // This used to throw a NullPointerException.
        DataFrame out = DataFrameMerge.merge(left(), right(), "id", "id", DataFrameMerge.How.RIGHT);
        checkEq("the right join keeps every right row", 3, out.rowCount());
        checkEq("the unmatched right row has a null left value", null, out.get(2, "lval"));
        checkEq("the unmatched right row keeps its right value", "D", out.get(2, "rval"));
    }

    private static void testOuter() {
        System.out.println("-- outer join --");
        DataFrame out = DataFrameMerge.merge(left(), right(), "id", "id", DataFrameMerge.How.OUTER);
        checkEq("the outer join keeps every row of both sides", 4, out.rowCount());
        int nullLeft = 0, nullRight = 0;
        for (int i = 0; i < out.rowCount(); i++) {
            if (out.get(i, "lval") == null) nullLeft++;
            if (out.get(i, "rval") == null) nullRight++;
        }
        checkEq("one right-only row", 1, nullLeft);
        checkEq("one left-only row", 1, nullRight);
    }

    private static void testManyToMany() {
        System.out.println("-- many to many --");
        DataFrame l = new DataFrame();
        l.addColumn("k", Column.DType.INT64);
        l.addColumn("lv", Column.DType.INT64);
        l.addRow(1L, 10L);
        l.addRow(1L, 11L);

        DataFrame r = new DataFrame();
        r.addColumn("k", Column.DType.INT64);
        r.addColumn("rv", Column.DType.INT64);
        r.addRow(1L, 20L);
        r.addRow(1L, 21L);

        // The previous implementation dropped the duplicates and returned
        // only two rows instead of the full cartesian product.
        DataFrame out = DataFrameMerge.merge(l, r, "k", "k", DataFrameMerge.How.INNER);
        checkEq("the many-to-many join produces the cartesian product", 4, out.rowCount());

        DataFrame out2 = DataFrameMerge.merge(l, r, "k", "k", DataFrameMerge.How.LEFT);
        checkEq("the left many-to-many join also produces the product", 4, out2.rowCount());
    }

    private static void testCompositeKeys() {
        System.out.println("-- composite keys --");
        DataFrame l = new DataFrame();
        l.addColumn("a", Column.DType.INT64);
        l.addColumn("b", Column.DType.STRING);
        l.addColumn("v", Column.DType.INT64);
        l.addRow(1L, "x", 100L);
        l.addRow(1L, "y", 101L);
        l.addRow(2L, "x", 102L);

        DataFrame r = new DataFrame();
        r.addColumn("a", Column.DType.INT64);
        r.addColumn("b", Column.DType.STRING);
        r.addColumn("w", Column.DType.INT64);
        r.addRow(1L, "y", 200L);
        r.addRow(2L, "x", 201L);
        r.addRow(3L, "z", 202L);

        DataFrame out = DataFrameMerge.merge(l, r,
                new String[]{"a", "b"}, new String[]{"a", "b"}, DataFrameMerge.How.INNER);
        checkEq("the composite join matches on both keys", 2, out.rowCount());
        checkEq("the first match", 101L, out.get(0, "v"));
        checkEq("the second match", 102L, out.get(1, "v"));
    }

    private static void testDifferentKeyNames() {
        System.out.println("-- different key names --");
        DataFrame l = left();
        DataFrame r = right();
        DataFrame out = DataFrameMerge.merge(l, r, "id", "id", DataFrameMerge.How.INNER);
        checkEq("the join produced rows", 2, out.rowCount());
    }

    private static void testSuffixes() {
        System.out.println("-- column name collisions --");
        DataFrame l = new DataFrame();
        l.addColumn("id", Column.DType.INT64);
        l.addColumn("v", Column.DType.STRING);
        l.addRow(1L, "left");

        DataFrame r = new DataFrame();
        r.addColumn("id", Column.DType.INT64);
        r.addColumn("v", Column.DType.STRING);
        r.addRow(1L, "right");

        DataFrame out = DataFrameMerge.merge(l, r,
                new String[]{"id"}, new String[]{"id"}, DataFrameMerge.How.INNER,
                new String[]{"_l", "_r"}, null, false, DataFrameMerge.Validate.MANY_TO_MANY, false);
        checkEq("the left column keeps its name", true, out.hasColumn("v"));
        checkEq("the right column is suffixed", true, out.hasColumn("v_r"));
        checkEq("the left value", "left", out.get(0, "v"));
        checkEq("the right value", "right", out.get(0, "v_r"));
    }

    private static void testIndicator() {
        System.out.println("-- indicator --");
        DataFrame out = DataFrameMerge.merge(left(), right(),
                new String[]{"id"}, new String[]{"id"}, DataFrameMerge.How.OUTER,
                new String[0], "_merge", false, DataFrameMerge.Validate.MANY_TO_MANY, false);
        checkEq("the indicator column exists", true, out.hasColumn("_merge"));
        List<String> labels = Arrays.asList(
                String.valueOf(out.get(0, "_merge")),
                String.valueOf(out.get(1, "_merge")),
                String.valueOf(out.get(2, "_merge")),
                String.valueOf(out.get(3, "_merge")));
        check("the indicator records all three origins",
                labels.contains("both") && labels.contains("left_only") && labels.contains("right_only"),
                "labels=" + labels);
    }

    private static void testValidate() {
        System.out.println("-- validate --");
        DataFrame l = new DataFrame();
        l.addColumn("k", Column.DType.INT64);
        l.addRow(1L);
        l.addRow(1L);

        DataFrame r = new DataFrame();
        r.addColumn("k", Column.DType.INT64);
        r.addRow(1L);

        boolean threw = false;
        try {
            DataFrameMerge.merge(l, r, new String[]{"k"}, new String[]{"k"}, DataFrameMerge.How.INNER,
                    new String[0], null, false, DataFrameMerge.Validate.ONE_TO_ONE, false);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("a one_to_one violation raises an error", threw,
                "the duplicate key on the left is detected");

        boolean threw2 = false;
        try {
            DataFrameMerge.merge(l, r, new String[]{"k"}, new String[]{"k"}, DataFrameMerge.How.INNER,
                    new String[0], null, false, DataFrameMerge.Validate.ONE_TO_MANY, false);
        } catch (IllegalArgumentException e) {
            threw2 = true;
        }
        check("a one_to_many violation raises an error", threw2,
                "the left key is duplicated");

        // The valid contract must not raise.
        boolean ok = true;
        try {
            DataFrameMerge.merge(l, r, new String[]{"k"}, new String[]{"k"}, DataFrameMerge.How.INNER,
                    new String[0], null, false, DataFrameMerge.Validate.MANY_TO_ONE, false);
        } catch (RuntimeException e) {
            ok = false;
        }
        check("a satisfied contract does not raise", ok, "many_to_one holds");
    }

    private static void testNullKeys() {
        System.out.println("-- null keys --");
        DataFrame l = new DataFrame();
        l.addColumn("k", Column.DType.STRING);
        l.addColumn("lv", Column.DType.INT64);
        l.addRow(null, 1L);
        l.addRow("a", 2L);

        DataFrame r = new DataFrame();
        r.addColumn("k", Column.DType.STRING);
        r.addColumn("rv", Column.DType.INT64);
        r.addRow(null, 10L);

        // With matchNulls=false, the null keys must not be joined.
        DataFrame out = DataFrameMerge.merge(l, r,
                new String[]{"k"}, new String[]{"k"}, DataFrameMerge.How.INNER,
                new String[0], null, false, DataFrameMerge.Validate.MANY_TO_MANY, false);
        checkEq("null keys do not match by default", 0, out.rowCount());

        // With matchNulls=true, they must be joined (pandas semantics).
        DataFrame out2 = DataFrameMerge.merge(l, r,
                new String[]{"k"}, new String[]{"k"}, DataFrameMerge.How.INNER,
                new String[0], null, true, DataFrameMerge.Validate.MANY_TO_MANY, false);
        checkEq("null keys match when the option is enabled", 1, out2.rowCount());
        checkEq("the matched right value", 10L, out2.get(0, "rv"));
    }
}
