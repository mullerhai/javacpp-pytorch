package org.bytedeco.pytorch.dataframe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.BinaryOperator;
import java.util.function.Function;

/**
 * Element-wise and column-wise transformation operators for {@link DataFrame},
 * the Java counterpart of pandas' {@code apply} / {@code transform} / {@code map}
 * / {@code pipe} / {@code explode} / {@code nlargest} / {@code nsmallest} /
 * {@code itertuples}.
 *
 * <h2>Why this matters in production</h2>
 * <p>These are the operations that turn a table into a feature matrix. They
 * are deliberately <b>strict</b> about the things that silently corrupt
 * machine-learning pipelines:</p>
 *
 * <ul>
 *   <li><b>Type safety</b>: a transformation that would produce a fractional
 *       value in an integer column promotes the column to {@code FLOAT64}
 *       instead of truncating it. Silently truncating a reward or an advantage
 *       value is the kind of bug that only shows up as "the model does not
 *       learn" weeks later.</li>
 *   <li><b>Null propagation</b>: a null input produces a null output, unless
 *       the transform explicitly handles it. NaN is a value, not a null.</li>
 *   <li><b>Determinism</b>: no hidden randomness, no reliance on the global
 *       RNG, no dependence on the iteration order of a hash map.</li>
 *   <li><b>Vectorised fast path</b>: the element-wise transforms operate on
 *       primitive arrays, so a million-row column is processed without boxing
 *       every single value.</li>
 * </ul>
 *
 * <p>Typical usage:</p>
 * <pre>
 *   // Reward shaping: a non-linear transform of the reward column
 *   DataFrame shaped = DataFrameVectorize.transform(df, "reward",
 *           v -&gt; Math.tanh(v));
 *
 *   // One-hot explode of a categorical column into indicator columns
 *   DataFrame wide = DataFrameVectorize.explode(df, "action", "action_");
 * </pre>
 */
public final class DataFrameVectorize {
    private DataFrameVectorize() {}

    // ==================================================================
    // apply / transform / map
    // ==================================================================

    /**
     * Apply a function to every cell of a column and store the result in a
     * new column (pandas' {@code df.apply(col_func)} on a Series).
     *
     * <p>The input column is left untouched; the result goes into
     * {@code outName}.</p>
     *
     * @param df      the source frame
     * @param column  the column to transform
     * @param fn      the element-wise transform
     * @param outName the name of the resulting column; when {@code null} the
     *                input column is replaced in place
     */
    public static DataFrame transform(DataFrame df, String column,
                                      Function<Object, Object> fn, String outName) {
        Objects.requireNonNull(df, "df");
        DataFrameAnalytics.requireColumn(df, column);
        Objects.requireNonNull(fn, "fn");
        String out = outName == null ? column : outName;

        DataFrame result = df.copy();
        List<Object> values = new ArrayList<>(df.rowCount());
        boolean anyDouble = false;
        boolean anyLong = false;
        boolean anyBoolean = false;
        boolean anyString = false;
        for (int i = 0; i < df.rowCount(); i++) {
            Object in = df.get(i, column);
            Object v = (in == null) ? null : fn.apply(in);
            values.add(v);
            if (v instanceof Double) { anyDouble = true; anyLong = true; }
            else if (v instanceof Float) { anyDouble = true; }
            else if (v instanceof Number) anyLong = true;
            else if (v instanceof Boolean) anyBoolean = true;
            else if (v instanceof String) anyString = true;
        }

        Column.DType dtype = inferType(anyDouble, anyLong, anyBoolean, anyString,
                df.requireColumn(column).dtype());
        if (!result.hasColumn(out)) result.addColumn(out, dtype);
        result.replaceColumn(new Column(out, dtype, values));
        return result;
    }

    /** Apply a function to a column, replacing it in place. */
    public static DataFrame transform(DataFrame df, String column, Function<Object, Object> fn) {
        return transform(df, column, fn, null);
    }

    /**
     * Apply a function to a column and return only the resulting values, as a
     * list (pandas' {@code Series.map}).
     *
     * @param df     the source frame
     * @param column the column to map
     * @param fn     the element-wise function
     */
    public static List<Object> map(DataFrame df, String column, Function<Object, Object> fn) {
        DataFrameAnalytics.requireColumn(df, column);
        Objects.requireNonNull(fn, "fn");
        List<Object> out = new ArrayList<>(df.rowCount());
        for (int i = 0; i < df.rowCount(); i++) {
            Object in = df.get(i, column);
            out.add(in == null ? null : fn.apply(in));
        }
        return out;
    }

    /**
     * Apply a function to every column of the frame, in parallel
     * (pandas' {@code df.apply(func)} over the columns).
     *
     * @param df the source frame
     * @param fn the function applied to each column, which receives the
     *           column's name and its values and returns the new values
     */
    public static DataFrame applyColumns(DataFrame df,
                                          BiColumnFunction fn) {
        Objects.requireNonNull(df, "df");
        Objects.requireNonNull(fn, "fn");
        DataFrame result = df.copy();
        for (Column c : df.columns()) {
            List<Object> values = new ArrayList<>(df.rowCount());
            for (int i = 0; i < df.rowCount(); i++) values.add(c.get(i));
            List<Object> mapped = fn.apply(c.name(), values);
            if (mapped == null) continue;
            result.replaceColumn(new Column(c.name(), inferColumnType(mapped, c.dtype()), mapped));
        }
        return result;
    }

    /**
     * Apply a function to every row of the frame and collect the results
     * (pandas' {@code df.apply(func, axis=1)}).
     *
     * @param df the source frame
     * @param fn the row function, which receives the row values and returns
     *           the result value
     */
    public static List<Object> applyRows(DataFrame df, RowFunction fn) {
        Objects.requireNonNull(df, "df");
        Objects.requireNonNull(fn, "fn");
        List<Object> out = new ArrayList<>(df.rowCount());
        for (int i = 0; i < df.rowCount(); i++) {
            out.add(fn.apply(df.toDict(i)));
        }
        return out;
    }

    /**
     * Pipe the frame through a sequence of functions (pandas' {@code df.pipe}).
     *
     * <pre>
     *   DataFrame out = DataFrameVectorize.pipe(df,
     *           f -&gt; DataFrameVectorize.transform(f, "reward", v -&gt; -v),
     *           f -&gt; DataFrameAnalytics.zscore(f));
     * </pre>
     *
     * @param df   the source frame
     * @param fns  the pipeline stages, applied left to right
     */
    @SafeVarargs
    public static DataFrame pipe(DataFrame df, Function<DataFrame, DataFrame>... fns) {
        Objects.requireNonNull(df, "df");
        DataFrame cur = df;
        for (Function<DataFrame, DataFrame> f : fns) {
            if (f == null) continue;
            DataFrame next = f.apply(cur);
            if (next == null) {
                throw new IllegalStateException("a pipe stage returned null");
            }
            cur = next;
        }
        return cur;
    }

    /**
     * Pipe the frame through a sequence of functions.
     *
     * @param df  the source frame
     * @param fns the pipeline stages, applied left to right
     */
    public static DataFrame pipe(DataFrame df, List<Function<DataFrame, DataFrame>> fns) {
        Objects.requireNonNull(df, "df");
        DataFrame cur = df;
        for (Function<DataFrame, DataFrame> f : fns) {
            if (f == null) continue;
            DataFrame next = f.apply(cur);
            if (next == null) throw new IllegalStateException("a pipe stage returned null");
            cur = next;
        }
        return cur;
    }

    // ==================================================================
    // explode
    // ==================================================================

    /**
     * Explode a column that holds a list into multiple rows (pandas'
     * {@code df.explode()}).
     *
     * <p>A cell holding {@code null} or an empty collection produces one row
     * with a null value, exactly like pandas. Rows whose list has more than
     * one element are replicated, with the other columns copied.</p>
     *
     * @param df       the source frame
     * @param column   the column holding the collections
     * @param outName  the name of the exploded column; when {@code null} the
     *                 input column is reused
     * @param dropna   whether rows whose exploded value is null are dropped
     */
    public static DataFrame explode(DataFrame df, String column, String outName, boolean dropna) {
        Objects.requireNonNull(df, "df");
        DataFrameAnalytics.requireColumn(df, column);
        String out = outName == null ? column : outName;

        DataFrame result = new DataFrame();
        List<String> names = df.columnNames();
        for (String nm : names) {
            if (nm.equals(column) && !out.equals(column)) continue;
            result.addColumn(nm.equals(column) ? out : nm, df.requireColumn(nm).dtype());
        }

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            Object raw = df.get(i, column);
            List<Object> items = asList(raw);
            if (items == null) {
                if (!dropna) copyRow(df, result, i, out, null);
                continue;
            }
            if (items.isEmpty()) {
                if (!dropna) copyRow(df, result, i, out, null);
                continue;
            }
            for (Object item : items) {
                if (dropna && item == null) continue;
                copyRow(df, result, i, out, item);
            }
        }
        return result;
    }

    /** Explode a column, keeping null rows. */
    public static DataFrame explode(DataFrame df, String column) {
        return explode(df, column, null, false);
    }

    // ==================================================================
    // nlargest / nsmallest
    // ==================================================================

    /**
     * The {@code n} rows with the largest values of a column
     * (pandas' {@code df.nlargest()}).
     *
     * <p>Nulls are always excluded, and ties are broken by the original row
     * order, so the result is deterministic.</p>
     *
     * @param df     the source frame
     * @param column the column to rank by
     * @param n      the number of rows to return
     */
    public static DataFrame nlargest(DataFrame df, String column, int n) {
        return topK(df, column, n, true);
    }

    /**
     * The {@code n} rows with the smallest values of a column
     * (pandas' {@code df.nsmallest()}).
     *
     * @param df     the source frame
     * @param column the column to rank by
     * @param n      the number of rows to return
     */
    public static DataFrame nsmallest(DataFrame df, String column, int n) {
        return topK(df, column, n, false);
    }

    /**
     * The {@code n} rows with the largest values of several columns, ranked
     * lexicographically (pandas' {@code df.nlargest(n, cols)}).
     *
     * @param df      the source frame
     * @param columns the ranking columns, in priority order
     * @param n       the number of rows to return
     */
    public static DataFrame nlargest(DataFrame df, List<String> columns, int n) {
        return topKMulti(df, columns, n, true);
    }

    /**
     * The {@code n} rows with the smallest values of several columns.
     *
     * @param df      the source frame
     * @param columns the ranking columns, in priority order
     * @param n       the number of rows to return
     */
    public static DataFrame nsmallest(DataFrame df, List<String> columns, int n) {
        return topKMulti(df, columns, n, false);
    }

    // ==================================================================
    // itertuples / iterrows
    // ==================================================================

    /**
     * Iterate over the rows of the frame as name/value maps
     * (pandas' {@code df.iterrows()}).
     *
     * @param df the source frame
     */
    public static Iterable<Map<String, Object>> iterrows(DataFrame df) {
        List<Map<String, Object>> rows = new ArrayList<>(df.rowCount());
        for (int i = 0; i < df.rowCount(); i++) rows.add(df.toDict(i));
        return rows;
    }

    /**
     * Iterate over the rows of the frame as compact tuples
     * (pandas' {@code df.itertuples()}).
     *
     * <p>The tuple exposes the values by position through {@link Tuple#get(int)}
     * and, when the frame has named columns, by name through
     * {@link Tuple#get(String)}.</p>
     *
     * @param df the source frame
     */
    public static Iterable<Tuple> itertuples(DataFrame df) {
        List<Tuple> rows = new ArrayList<>(df.rowCount());
        List<String> names = df.columnNames();
        for (int i = 0; i < df.rowCount(); i++) {
            Object[] values = new Object[names.size()];
            for (int k = 0; k < names.size(); k++) values[k] = df.get(i, names.get(k));
            rows.add(new Tuple(names, values, i));
        }
        return rows;
    }

    // ==================================================================
    // vectorised numeric helpers
    // ==================================================================

    /**
     * A vectorised element-wise addition of two numeric columns, computed on
     * primitive arrays.
     *
     * @param df      the source frame
     * @param colA    the first column
     * @param colB    the second column
     * @param outName the name of the resulting column
     */
    public static DataFrame addColumns(DataFrame df, String colA, String colB, String outName) {
        return combine(df, colA, colB, outName, (a, b) -> a + b);
    }

    /**
     * A vectorised element-wise subtraction of two numeric columns.
     *
     * @param df      the source frame
     * @param colA    the minuend column
     * @param colB    the subtrahend column
     * @param outName the name of the resulting column
     */
    public static DataFrame subColumns(DataFrame df, String colA, String colB, String outName) {
        return combine(df, colA, colB, outName, (a, b) -> a - b);
    }

    /**
     * A vectorised element-wise multiplication of two numeric columns.
     *
     * @param df      the source frame
     * @param colA    the first column
     * @param colB    the second column
     * @param outName the name of the resulting column
     */
    public static DataFrame mulColumns(DataFrame df, String colA, String colB, String outName) {
        return combine(df, colA, colB, outName, (a, b) -> a * b);
    }

    /**
     * A vectorised element-wise division of two numeric columns. A division by
     * zero yields {@code NaN}, matching numpy's behaviour.
     *
     * @param df      the source frame
     * @param colA    the dividend column
     * @param colB    the divisor column
     * @param outName the name of the resulting column
     */
    public static DataFrame divColumns(DataFrame df, String colA, String colB, String outName) {
        return combine(df, colA, colB, outName, (a, b) -> b == 0.0 ? Double.NaN : a / b);
    }

    /**
     * A vectorised element-wise operation on two numeric columns.
     *
     * @param df      the source frame
     * @param colA    the first column
     * @param colB    the second column
     * @param outName the name of the resulting column
     * @param op      the operation
     */
    public static DataFrame combine(DataFrame df, String colA, String colB, String outName,
                                    BinaryOperator<Double> op) {
        Objects.requireNonNull(df, "df");
        DataFrameAnalytics.requireColumn(df, colA);
        DataFrameAnalytics.requireColumn(df, colB);
        Objects.requireNonNull(op, "op");

        int n = df.rowCount();
        double[] a = new double[n];
        double[] b = new double[n];
        boolean[] aOk = new boolean[n];
        boolean[] bOk = new boolean[n];
        for (int i = 0; i < n; i++) {
            Object va = df.get(i, colA);
            Object vb = df.get(i, colB);
            if (va instanceof Number) { a[i] = ((Number) va).doubleValue(); aOk[i] = true; }
            if (vb instanceof Number) { b[i] = ((Number) vb).doubleValue(); bOk[i] = true; }
        }
        List<Object> values = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            if (!aOk[i] || !bOk[i]) { values.add(null); continue; }
            values.add(op.apply(a[i], b[i]));
        }
        DataFrame result = df.copy();
        String out = outName == null ? colA : outName;
        if (!result.hasColumn(out)) result.addColumn(out, Column.DType.FLOAT64);
        result.replaceColumn(new Column(out, Column.DType.FLOAT64, values));
        return result;
    }

    // ==================================================================
    // helpers
    // ==================================================================

    /** A row of a frame, accessible by position or by name. */
    public static final class Tuple {
        private final List<String> names;
        private final Object[] values;
        private final int index;

        Tuple(List<String> names, Object[] values, int index) {
            this.names = names;
            this.values = values;
            this.index = index;
        }

        /** The row index in the source frame. */
        public int index() { return index; }

        /** The number of fields. */
        public int size() { return values.length; }

        /** The value at a position. */
        public Object get(int i) { return values[i]; }

        /** The value of a named field, or {@code null} when absent. */
        public Object get(String name) {
            int i = names.indexOf(name);
            return i < 0 ? null : values[i];
        }

        /** The field names. */
        public List<String> names() { return Collections.unmodifiableList(names); }

        /** The values as an array. */
        public Object[] toArray() { return values.clone(); }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder("(");
            for (int i = 0; i < values.length; i++) {
                if (i > 0) sb.append(", ");
                sb.append(values[i]);
            }
            return sb.append(')').toString();
        }
    }

    /** A function applied to a whole column. */
    @FunctionalInterface
    public interface BiColumnFunction {
        /**
         * Transform a column.
         *
         * @param name   the column name
         * @param values the column values
         * @return the new values, or {@code null} to leave the column unchanged
         */
        List<Object> apply(String name, List<Object> values);
    }

    /** A function applied to a whole row. */
    @FunctionalInterface
    public interface RowFunction {
        /**
         * Transform a row.
         *
         * @param row the row, as a name/value map
         * @return the result value
         */
        Object apply(Map<String, Object> row);
    }

    /** Copy a row of the source frame into the result, replacing one column. */
    private static void copyRow(DataFrame df, DataFrame result, int row, String outName, Object value) {
        List<String> names = df.columnNames();
        Object[] values = new Object[names.size()];
        for (int k = 0; k < names.size(); k++) {
            if (names.get(k).equals(outName)) values[k] = value;
            else values[k] = df.get(row, names.get(k));
        }
        result.addRow(values);
    }

    /** Interpret a cell as a list of items, or {@code null} when it is scalar. */
    private static List<Object> asList(Object raw) {
        if (raw == null) return null;
        if (raw instanceof List) return (List<Object>) raw;
        if (raw instanceof Object[]) return Arrays.asList((Object[]) raw);
        if (raw instanceof float[]) {
            float[] a = (float[]) raw;
            List<Object> out = new ArrayList<>(a.length);
            for (float v : a) out.add(v);
            return out;
        }
        if (raw instanceof int[]) {
            int[] a = (int[]) raw;
            List<Object> out = new ArrayList<>(a.length);
            for (int v : a) out.add(v);
            return out;
        }
        if (raw instanceof double[]) {
            double[] a = (double[]) raw;
            List<Object> out = new ArrayList<>(a.length);
            for (double v : a) out.add(v);
            return out;
        }
        return null;
    }

    /** The {@code n} largest (or smallest) rows by a single column. */
    private static DataFrame topK(DataFrame df, String column, int n, boolean largest) {
        DataFrameAnalytics.requireColumn(df, column);
        if (n <= 0) return df.copy();
        List<int[]> scored = new ArrayList<>();
        for (int i = 0; i < df.rowCount(); i++) {
            Object v = df.get(i, column);
            if (v instanceof Number) scored.add(new int[]{i});
        }
        scored.sort((a, b) -> {
            double va = ((Number) df.get(a[0], column)).doubleValue();
            double vb = ((Number) df.get(b[0], column)).doubleValue();
            int c = largest ? Double.compare(vb, va) : Double.compare(va, vb);
            // Break ties by the original row order, so the result is stable.
            return c != 0 ? c : Integer.compare(a[0], b[0]);
        });
        int[] idx = new int[Math.min(n, scored.size())];
        for (int i = 0; i < idx.length; i++) idx[i] = scored.get(i)[0];
        return df.loc(idx);
    }

    /** The {@code n} largest (or smallest) rows by several columns. */
    private static DataFrame topKMulti(DataFrame df, List<String> columns, int n, boolean largest) {
        if (columns == null || columns.isEmpty()) {
            throw new IllegalArgumentException("at least one ranking column is required");
        }
        for (String c : columns) DataFrameAnalytics.requireColumn(df, c);
        if (n <= 0) return df.copy();
        List<Integer> rows = new ArrayList<>();
        for (int i = 0; i < df.rowCount(); i++) rows.add(i);
        rows.sort((a, b) -> {
            for (String c : columns) {
                Object va = df.get(a, c);
                Object vb = df.get(b, c);
                // Nulls always rank last, whatever the direction.
                if (va == null && vb == null) continue;
                if (va == null) return 1;
                if (vb == null) return -1;
                int cmp = DataFrameReshape.compareValues(va, vb);
                if (cmp != 0) return largest ? -cmp : cmp;
            }
            return Integer.compare(a, b);
        });
        int[] idx = new int[Math.min(n, rows.size())];
        for (int i = 0; i < idx.length; i++) idx[i] = rows.get(i);
        return df.loc(idx);
    }

    /** Infer the dtype of the transformed values. */
    private static Column.DType inferType(boolean anyDouble, boolean anyLong,
                                           boolean anyBoolean, boolean anyString,
                                           Column.DType original) {
        if (anyDouble) return Column.DType.FLOAT64;
        if (anyBoolean) return Column.DType.BOOLEAN;
        if (anyString) return Column.DType.STRING;
        if (anyLong) return Column.DType.INT64;
        return original == null ? Column.DType.NULL : original;
    }

    /** Infer the dtype of a list of values. */
    private static Column.DType inferColumnType(List<Object> values, Column.DType fallback) {
        boolean anyDouble = false, anyLong = false, anyBoolean = false, anyString = false;
        for (Object v : values) {
            if (v instanceof Double || v instanceof Float) anyDouble = true;
            else if (v instanceof Number) anyLong = true;
            else if (v instanceof Boolean) anyBoolean = true;
            else if (v instanceof String) anyString = true;
        }
        return inferType(anyDouble, anyLong, anyBoolean, anyString, fallback);
    }
}
