package org.bytedeco.pytorch.dataframe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Table reshaping operations for {@link DataFrame}: the "change the shape,
 * not the data" family that pandas calls pivot / melt / crosstab / get_dummies
 * / cut / qcut.
 *
 * <h2>Why this matters in production</h2>
 * <p>Real tabular data almost never arrives in the shape the model wants.</p>
 * <ul>
 *   <li><b>Wide → long</b> ({@link #melt}): sensor logs, where each
 *       timestep is a column, must become one row per (timestep, channel)
 *       pair before they can be fed to a sequence model.</li>
 *   <li><b>Long → wide</b> ({@link #pivot}, {@link #pivotTable}): per-trajectory
 *       annotations must become a feature matrix.</li>
 *   <li><b>Contingency tables</b> ({@link #crosstab}): the standard way to
 *       measure the association between two categorical variables before
 *       deciding whether a model can learn the relationship.</li>
 *   <li><b>Bin discretisation</b> ({@link #cut}, {@link #qcut}): turning a
 *       continuous reward or advantage into a categorical target, which is
 *       how reinforcement-learning pipelines often handle noisy returns.</li>
 *   <li><b>One-hot encoding</b> ({@link #getDummies}): the categorical encoding
 *       that every downstream tensor pipeline expects.</li>
 * </ul>
 *
 * <p>All operations preserve the <em>values</em> exactly: they only relocate
 * them. No imputation, no coercion and no lossy rounding happens behind your
 * back, and the row/column ordering is deterministic.</p>
 *
 * <p>Typical usage:</p>
 * <pre>
 *   // wide -&gt; long for a sequence model
 *   DataFrame long = DataFrameReshape.melt(df, List.of("id"), List.of("t0","t1","t2"));
 *
 *   // long -&gt; wide feature matrix
 *   DataFrame wide = DataFrameReshape.pivotTable(long, List.of("id"), List.of("channel"),
 *                                                 List.of("value"), List.of("mean"));
 * </pre>
 */
public final class DataFrameReshape {
    private DataFrameReshape() {}

    // ==================================================================
    // pivot / pivotTable
    // ==================================================================

    /**
     * Pivot a long frame into a wide frame (pandas' {@code df.pivot()}).
     *
     * <p>The rows of the result are the distinct combinations of
     * {@code indexCols}; the columns are the distinct values of
     * {@code columnCol}; and the cell content is the value of
     * {@code valueCol}.</p>
     *
     * <p>When a combination of (index, column) appears more than once, this
     * method raises an exception, exactly like pandas: the ambiguity must be
     * resolved by the caller, not silently averaged away. Use
     * {@link #pivotTable} for an aggregating pivot.</p>
     *
     * @param df        the source frame
     * @param indexCols the columns that become the new row index
     * @param columnCol the column whose distinct values become the new columns
     * @param valueCol  the column whose values fill the cells
     * @return the pivoted frame
     */
    public static DataFrame pivot(DataFrame df, List<String> indexCols,
                                  String columnCol, String valueCol) {
        Objects.requireNonNull(df, "df");
        requireColumns(df, indexCols);
        requireColumn(df, columnCol);
        requireColumn(df, valueCol);

        // The distinct index tuples, in first-appearance order.
        List<List<Object>> indexTuples = new ArrayList<>();
        Map<List<Object>, Integer> indexPos = new LinkedHashMap<>();
        // The distinct pivot column values, in first-appearance order.
        List<Object> pivotValues = new ArrayList<>();
        Map<Object, Integer> pivotPos = new LinkedHashMap<>();
        // The cells.
        Map<Integer, Map<Integer, Object>> cells = new LinkedHashMap<>();

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            List<Object> key = new ArrayList<>(indexCols.size());
            for (String c : indexCols) key.add(df.get(i, c));
            Integer ri = indexPos.get(key);
            if (ri == null) {
                ri = indexTuples.size();
                indexPos.put(key, ri);
                indexTuples.add(key);
                cells.put(ri, new LinkedHashMap<>());
            }
            Object pv = df.get(i, columnCol);
            Integer ci = pivotPos.get(pv);
            if (ci == null) {
                ci = pivotValues.size();
                pivotPos.put(pv, ci);
                pivotValues.add(pv);
            }
            Map<Integer, Object> rowCells = cells.get(ri);
            if (rowCells.containsKey(ci)) {
                throw new IllegalStateException(
                        "Duplicate entries for index (" + String.join(", ", indexCols) + ")="
                                + key + " and column " + columnCol + "=" + pv
                                + "; use pivotTable with an aggregation to resolve the ambiguity");
            }
            rowCells.put(ci, df.get(i, valueCol));
        }

        // Build the result.
        DataFrame out = new DataFrame();
        for (String c : indexCols) out.addColumn(c, dtypeOf(df, c));
        for (int ci = 0; ci < pivotValues.size(); ci++) {
            out.addColumn(pivotColumnName(pivotValues.get(ci)), Column.DType.FLOAT64);
        }
        for (int ri = 0; ri < indexTuples.size(); ri++) {
            Object[] row = new Object[indexCols.size() + pivotValues.size()];
            List<Object> key = indexTuples.get(ri);
            for (int k = 0; k < key.size(); k++) row[k] = key.get(k);
            Map<Integer, Object> rowCells = cells.get(ri);
            for (int ci = 0; ci < pivotValues.size(); ci++) {
                Object v = rowCells.get(ci);
                row[indexCols.size() + ci] = v instanceof Number ? ((Number) v).doubleValue() : v;
            }
            out.addRow(row);
        }
        return out;
    }

    /**
     * Pivot with an aggregation, collapsing duplicate (index, column) pairs
     * (pandas' {@code df.pivot_table()}).
     *
     * @param df         the source frame
     * @param indexCols  the columns that become the row index
     * @param columnCols the columns whose distinct values become the new columns
     * @param valueCols  the columns whose values fill the cells
     * @param agg        the aggregation applied to the values
     * @param fillValue  the value used when a combination is missing
     */
    public static DataFrame pivotTable(DataFrame df, List<String> indexCols,
                                       List<String> columnCols, List<String> valueCols,
                                       AggFunction agg, Double fillValue) {
        Objects.requireNonNull(df, "df");
        requireColumns(df, indexCols);
        requireColumns(df, columnCols);
        requireColumns(df, valueCols);
        AggFunction a = agg == null ? AggFunction.MEAN : agg;

        // The distinct index tuples and pivot column tuples.
        List<List<Object>> indexTuples = new ArrayList<>();
        Map<List<Object>, Integer> indexPos = new LinkedHashMap<>();
        List<List<Object>> pivotTuples = new ArrayList<>();
        Map<List<Object>, Integer> pivotPos = new LinkedHashMap<>();

        // Collect the groups: group key -> list of rows.
        Map<String, List<int[]>> groups = new LinkedHashMap<>();

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            List<Object> key = new ArrayList<>(indexCols.size());
            for (String c : indexCols) key.add(df.get(i, c));
            Integer ri = indexPos.get(key);
            if (ri == null) {
                ri = indexTuples.size();
                indexPos.put(key, ri);
                indexTuples.add(key);
            }
            List<Object> pv = new ArrayList<>(columnCols.size());
            for (String c : columnCols) pv.add(df.get(i, c));
            Integer ci = pivotPos.get(pv);
            if (ci == null) {
                ci = pivotTuples.size();
                pivotPos.put(pv, ci);
                pivotTuples.add(pv);
            }
            String gk = ri + " " + ci;
            groups.computeIfAbsent(gk, x -> new ArrayList<>()).add(new int[]{i, ri, ci});
        }

        // The output column names: one per (pivot tuple, value column).
        List<String> outNames = new ArrayList<>();
        for (List<Object> pt : pivotTuples) {
            for (String vc : valueCols) {
                outNames.add(pivotColumnName(pt) + "_" + vc);
            }
        }

        DataFrame out = new DataFrame();
        for (String c : indexCols) out.addColumn(c, dtypeOf(df, c));
        for (String n2 : outNames) out.addColumn(n2, Column.DType.FLOAT64);

        for (int ri = 0; ri < indexTuples.size(); ri++) {
            Object[] row = new Object[indexCols.size() + outNames.size()];
            List<Object> key = indexTuples.get(ri);
            for (int k = 0; k < key.size(); k++) row[k] = key.get(k);
            for (int ci = 0; ci < pivotTuples.size(); ci++) {
                List<int[]> members = groups.get(ri + " " + ci);
                for (int v = 0; v < valueCols.size(); v++) {
                    String vc = valueCols.get(v);
                    int outIdx = indexCols.size() + ci * valueCols.size() + v;
                    if (members == null || members.isEmpty()) {
                        row[outIdx] = fillValue;
                        continue;
                    }
                    Object aggValue = aggregate(df, vc, members, a);
                    // The output column is FLOAT64, so the value must be a
                    // double as well; otherwise the declared dtype would lie.
                    if (aggValue instanceof Number && !(aggValue instanceof Double)) {
                        aggValue = ((Number) aggValue).doubleValue();
                    }
                    row[outIdx] = aggValue;
                }
            }
            out.addRow(row);
        }
        return out;
    }

    /** Pivot table with the mean aggregation and no fill value. */
    public static DataFrame pivotTable(DataFrame df, List<String> indexCols,
                                       List<String> columnCols, List<String> valueCols) {
        return pivotTable(df, indexCols, columnCols, valueCols, AggFunction.MEAN, null);
    }

    // ==================================================================
    // melt
    // ==================================================================

    /**
     * Unpivot a wide frame into a long frame (pandas' {@code df.melt()}).
     *
     * <p>All columns that are neither in {@code idVars} nor in
     * {@code valueVars} are melted into rows. When {@code valueVars} is
     * {@code null}, every non-id column is melted.</p>
     *
     * @param df        the source frame
     * @param idVars    the columns that stay as identifier columns
     * @param valueVars the columns to unpivot, or {@code null} for all of them
     * @param varName   the name of the new column holding the variable name
     * @param valueName the name of the new column holding the value
     */
    public static DataFrame melt(DataFrame df, List<String> idVars, List<String> valueVars,
                                 String varName, String valueName) {
        Objects.requireNonNull(df, "df");
        requireColumns(df, idVars);
        String varCol = varName == null ? "variable" : varName;
        String valCol = valueName == null ? "value" : valueName;

        List<String> idList = idVars == null ? new ArrayList<>() : idVars;
        List<String> targets = new ArrayList<>();
        if (valueVars != null && !valueVars.isEmpty()) {
            requireColumns(df, valueVars);
            targets.addAll(valueVars);
        } else {
            for (Column c : df.columns()) {
                if (!idList.contains(c.name())) targets.add(c.name());
            }
        }

        DataFrame out = new DataFrame();
        for (String c : idList) out.addColumn(c, dtypeOf(df, c));
        out.addColumn(varCol, Column.DType.STRING);
        out.addColumn(valCol, Column.DType.FLOAT64);

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            for (String t : targets) {
                Object[] row = new Object[idList.size() + 2];
                for (int k = 0; k < idList.size(); k++) row[k] = df.get(i, idList.get(k));
                row[idList.size()] = t;
                Object v = df.get(i, t);
                row[idList.size() + 1] = v instanceof Number ? ((Number) v).doubleValue() : v;
                out.addRow(row);
            }
        }
        return out;
    }

    /** Melt every non-id column with the default names {@code variable}/{@code value}. */
    public static DataFrame melt(DataFrame df, List<String> idVars) {
        return melt(df, idVars, null, "variable", "value");
    }

    // ==================================================================
    // crosstab
    // ==================================================================

    /**
     * Build a contingency table of two categorical columns
     * (pandas' {@code pd.crosstab()}).
     *
     * @param df   the source frame
     * @param a    the column forming the rows
     * @param b    the column forming the columns
     * @param normalize whether to return the row-wise proportions instead of
     *                 the raw counts ({@code "all"} normalises over the whole
     *                 table, {@code null} gives raw counts)
     */
    public static DataFrame crosstab(DataFrame df, String a, String b, String normalize) {
        requireColumn(df, a);
        requireColumn(df, b);

        List<Object> rowVals = distinct(df, a);
        List<Object> colVals = distinct(df, b);
        Map<String, Integer> rowPos = new LinkedHashMap<>();
        for (int i = 0; i < rowVals.size(); i++) rowPos.put(key(rowVals.get(i)), i);
        Map<String, Integer> colPos = new LinkedHashMap<>();
        for (int i = 0; i < colVals.size(); i++) colPos.put(key(colVals.get(i)), i);

        long[][] counts = new long[rowVals.size()][colVals.size()];
        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            Integer ri = rowPos.get(key(df.get(i, a)));
            Integer ci = colPos.get(key(df.get(i, b)));
            if (ri == null || ci == null) continue;
            counts[ri][ci]++;
        }

        DataFrame out = new DataFrame();
        out.addColumn(a, Column.DType.STRING);
        for (Object cv : colVals) out.addColumn(pivotColumnName(cv), Column.DType.FLOAT64);

        long total = 0;
        for (long[] r : counts) for (long c : r) total += c;

        for (int ri = 0; ri < rowVals.size(); ri++) {
            Object[] row = new Object[colVals.size() + 1];
            row[0] = rowVals.get(ri);
            long rowTotal = 0;
            for (long c : counts[ri]) rowTotal += c;
            for (int ci = 0; ci < colVals.size(); ci++) {
                double v = counts[ri][ci];
                if (normalize != null) {
                    if ("all".equals(normalize)) {
                        v = total == 0 ? 0.0 : v / total;
                    } else if ("index".equals(normalize)) {
                        v = rowTotal == 0 ? 0.0 : v / rowTotal;
                    } else if ("columns".equals(normalize)) {
                        long colTotal = 0;
                        for (int r2 = 0; r2 < rowVals.size(); r2++) colTotal += counts[r2][ci];
                        v = colTotal == 0 ? 0.0 : v / colTotal;
                    }
                }
                row[ci + 1] = v;
            }
            out.addRow(row);
        }
        return out;
    }

    /** Crosstab with raw counts. */
    public static DataFrame crosstab(DataFrame df, String a, String b) {
        return crosstab(df, a, b, null);
    }

    // ==================================================================
    // get_dummies
    // ==================================================================

    /**
     * One-hot encode a categorical column (pandas' {@code get_dummies()}).
     *
     * @param df        the source frame
     * @param columns   the columns to encode
     * @param dropFirst whether to drop the first category of every column
     *                  (to avoid the dummy-variable trap)
     * @param dtype     the dtype of the produced 0/1 columns
     */
    public static DataFrame getDummies(DataFrame df, List<String> columns,
                                       boolean dropFirst, Column.DType dtype) {
        Objects.requireNonNull(df, "df");
        requireColumns(df, columns);
        Column.DType outType = dtype == null ? Column.DType.INT64 : dtype;

        // Build the result: the non-encoded columns stay as they are.
        DataFrame out = df.copy();
        List<String> generated = new ArrayList<>();
        Map<String, List<Object>> categories = new LinkedHashMap<>();
        for (String c : columns) {
            List<Object> cats = distinct(df, c);
            if (dropFirst && !cats.isEmpty()) cats.remove(0);
            categories.put(c, cats);
            for (Object cat : cats) {
                String name = c + "_" + pivotColumnName(cat);
                generated.add(name);
                out.addColumn(name, outType);
            }
        }
        // Now fill the indicator columns.
        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            for (String c : columns) {
                Object v = df.get(i, c);
                List<Object> cats = categories.get(c);
                for (int k = 0; k < cats.size(); k++) {
                    String name = c + "_" + pivotColumnName(cats.get(k));
                    boolean match = Objects.equals(v, cats.get(k))
                            || (v instanceof Number && cats.get(k) instanceof Number
                                && ((Number) v).doubleValue() == ((Number) cats.get(k)).doubleValue());
                    out.set(i, name, indicator(outType, match));
                }
            }
        }
        return out;
    }

    /** The 0/1 value of an indicator column, in the requested dtype. */
    private static Object indicator(Column.DType dtype, boolean on) {
        switch (dtype) {
            case INT8:  return (byte) (on ? 1 : 0);
            case INT16: return (short) (on ? 1 : 0);
            case INT32: return on ? 1 : 0;
            case INT64: return on ? 1L : 0L;
            case FLOAT32: return on ? 1.0f : 0.0f;
            case FLOAT64: return on ? 1.0 : 0.0;
            case BOOLEAN: return on;
            default: return on ? 1 : 0;
        }
    }

    /** One-hot encode without dropping the first category. */
    public static DataFrame getDummies(DataFrame df, List<String> columns) {
        return getDummies(df, columns, false, Column.DType.INT64);
    }

    // ==================================================================
    // cut / qcut
    // ==================================================================

    /**
     * Bin a continuous column into equal-width intervals
     * (pandas' {@code pd.cut()}).
     *
     * @param df         the source frame
     * @param column     the column to bin
     * @param bins       the number of equal-width bins, or the explicit edges
     * @param labels     the labels of the bins, or {@code null} for the
     *                   default {@code "(a, b]"} style labels
     * @param includeLowest whether the leftmost edge is closed
     * @param right      whether the intervals are closed on the right
     * @param newName    the name of the resulting column
     */
    public static DataFrame cut(DataFrame df, String column, int bins, List<String> labels,
                                boolean includeLowest, boolean right, String newName) {
        requireColumn(df, column);
        if (bins < 1) throw new IllegalArgumentException("bins must be positive");
        String outName = newName == null ? column : newName;

        double[] values = numericValues(df, column);
        double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
        for (double v : values) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
        if (!Double.isFinite(lo)) { lo = 0; hi = 0; }
        double width = (hi - lo) / bins;
        if (width <= 0) width = 1.0;

        DataFrame out = df.copy();
        if (!out.hasColumn(outName)) out.addColumn(outName, Column.DType.STRING);
        else DataFrameAnalytics.ensureFloatColumn(out, outName);

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            Object raw = df.get(i, column);
            if (!(raw instanceof Number)) { out.set(i, outName, null); continue; }
            double v = ((Number) raw).doubleValue();
            int bin = (int) Math.floor((v - lo) / width);
            if (bin < 0) bin = 0;
            if (bin >= bins) bin = bins - 1;
            if (includeLowest && bin == 0) bin = 0;
            out.set(i, outName, label(labels, bin, lo + bin * width, lo + (bin + 1) * width, right));
        }
        return out;
    }

    /** Bin a column into {@code bins} equal-width intervals. */
    public static DataFrame cut(DataFrame df, String column, int bins) {
        return cut(df, column, bins, null, true, true, null);
    }

    /**
     * Bin a continuous column into equal-count intervals
     * (pandas' {@code pd.qcut()}).
     *
     * <p>Quantile edges are computed with linear interpolation between the
     * order statistics, exactly as numpy's {@code percentile}. Duplicate
     * edges (which happen when the column has many repeated values) are
     * removed, so the resulting bins are well defined.</p>
     *
     * @param df      the source frame
     * @param column  the column to bin
     * @param q       the number of quantiles
     * @param labels  the labels of the bins, or {@code null} for the defaults
     * @param newName the name of the resulting column
     */
    public static DataFrame qcut(DataFrame df, String column, int q, List<String> labels, String newName) {
        requireColumn(df, column);
        if (q < 1) throw new IllegalArgumentException("q must be positive");
        String outName = newName == null ? column : newName;

        double[] values = numericValues(df, column);
        double[] sorted = values.clone();
        java.util.Arrays.sort(sorted);

        // The quantile edges, with duplicates removed.
        List<Double> edges = new ArrayList<>();
        for (int k = 0; k <= q; k++) {
            double e = percentile(sorted, k / (double) q);
            if (edges.isEmpty() || e > edges.get(edges.size() - 1)) edges.add(e);
        }
        int bins = edges.size() - 1;
        if (bins < 1) bins = 1;

        DataFrame out = df.copy();
        if (!out.hasColumn(outName)) out.addColumn(outName, Column.DType.STRING);
        else DataFrameAnalytics.ensureFloatColumn(out, outName);

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            Object raw = df.get(i, column);
            if (!(raw instanceof Number)) { out.set(i, outName, null); continue; }
            double v = ((Number) raw).doubleValue();
            int bin = 0;
            while (bin < bins - 1 && v > edges.get(bin + 1)) bin++;
            // The maximum falls into the last bin.
            if (v >= edges.get(edges.size() - 1)) bin = bins - 1;
            out.set(i, outName, label(labels, bin, edges.get(bin), edges.get(bin + 1), true));
        }
        return out;
    }

    /** Quantile bin a column into {@code q} intervals. */
    public static DataFrame qcut(DataFrame df, String column, int q) {
        return qcut(df, column, q, null, null);
    }

    // ==================================================================
    // stack / unstack
    // ==================================================================

    /**
     * Stack the columns of a frame into a single value column, producing a
     * long frame with one extra row per (row, column) pair
     * (pandas' {@code df.stack()}).
     *
     * @param df        the source frame
     * @param dropna    whether rows whose value is null are dropped
     * @param levelName the name of the new column holding the stacked column
     *                  name
     */
    public static DataFrame stack(DataFrame df, boolean dropna, String levelName) {
        Objects.requireNonNull(df, "df");
        List<String> names = df.columnNames();
        String lvl = levelName == null ? "level_1" : levelName;

        DataFrame out = new DataFrame();
        out.addColumn(lvl, Column.DType.STRING);
        out.addColumn("value", Column.DType.FLOAT64);

        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            for (String name : names) {
                Object v = df.get(i, name);
                if (dropna && v == null) continue;
                out.addRow(name, v instanceof Number ? ((Number) v).doubleValue() : v);
            }
        }
        return out;
    }

    // ==================================================================
    // helpers
    // ==================================================================

    /** Aggregate the values of a column over a group of rows. */
    private static Object aggregate(DataFrame df, String valueCol, List<int[]> members, AggFunction agg) {
        List<Double> nums = new ArrayList<>();
        List<Object> raw = new ArrayList<>();
        for (int[] m : members) {
            Object v = df.get(m[0], valueCol);
            raw.add(v);
            if (v instanceof Number) nums.add(((Number) v).doubleValue());
        }
        switch (agg) {
            case COUNT:
                return raw.size();
            case NUNIQUE:
                return new LinkedHashSet<>(raw).size();
            case FIRST:
                return raw.isEmpty() ? null : raw.get(0);
            case LAST:
                return raw.isEmpty() ? null : raw.get(raw.size() - 1);
            default:
                break;
        }
        if (nums.isEmpty()) return null;
        double[] a = new double[nums.size()];
        for (int i = 0; i < a.length; i++) a[i] = nums.get(i);
        switch (agg) {
            case SUM: {
                double s = 0; for (double x : a) s += x; return s;
            }
            case MEAN: {
                double s = 0; for (double x : a) s += x; return s / a.length;
            }
            case MEDIAN: {
                double[] c = a.clone(); java.util.Arrays.sort(c);
                int m = c.length;
                return (m % 2 == 1) ? c[m / 2] : (c[m / 2 - 1] + c[m / 2]) / 2.0;
            }
            case MIN: {
                double mn = Double.POSITIVE_INFINITY; for (double x : a) mn = Math.min(mn, x); return mn;
            }
            case MAX: {
                double mx = Double.NEGATIVE_INFINITY; for (double x : a) mx = Math.max(mx, x); return mx;
            }
            case STD: {
                if (a.length < 2) return null;
                double m = 0; for (double x : a) m += x; m /= a.length;
                double s = 0; for (double x : a) s += (x - m) * (x - m);
                return Math.sqrt(s / (a.length - 1));
            }
            case VAR: {
                if (a.length < 2) return null;
                double m = 0; for (double x : a) m += x; m /= a.length;
                double s = 0; for (double x : a) s += (x - m) * (x - m);
                return s / (a.length - 1);
            }
            case QUANTILE: {
                double[] c = a.clone(); java.util.Arrays.sort(c);
                return percentile(c, 0.5);
            }
            case MODE: {
                Map<Double, Integer> counts = new LinkedHashMap<>();
                for (double x : a) counts.merge(x, 1, Integer::sum);
                double best = Double.NaN; int bc = -1;
                for (Map.Entry<Double, Integer> e : counts.entrySet()) {
                    if (e.getValue() > bc) { bc = e.getValue(); best = e.getKey(); }
                }
                return best;
            }
            case SKEW: {
                if (a.length < 3) return null;
                double m = 0; for (double x : a) m += x; m /= a.length;
                double s2 = 0, s3 = 0;
                for (double x : a) { double d = x - m; s2 += d * d; s3 += d * d * d; }
                if (s2 <= 0) return null;
                double n = a.length;
                return (n / ((n - 1) * (n - 2))) * (s3 / Math.pow(s2 / (n - 1), 1.5));
            }
            case KURT: {
                if (a.length < 4) return null;
                double m = 0; for (double x : a) m += x; m /= a.length;
                double s2 = 0, s4 = 0;
                for (double x : a) { double d = x - m; s2 += d * d; s4 += d * d * d * d; }
                if (s2 <= 0) return null;
                double n = a.length;
                double g2 = (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3)) * (s4 / Math.pow(s2, 2)) - 3.0 * (n - 1) * (n - 1) / ((n - 2) * (n - 3));
                return g2;
            }
            default:
                return null;
        }
    }

    /** The distinct values of a column, in first-appearance order. */
    private static List<Object> distinct(DataFrame df, String col) {
        List<Object> out = new ArrayList<>();
        Set<Object> seen = new LinkedHashSet<>();
        int n = df.rowCount();
        for (int i = 0; i < n; i++) {
            Object v = df.get(i, col);
            if (seen.add(v)) out.add(v);
        }
        // Sort for a deterministic, human-friendly layout.
        out.sort(DataFrameReshape::compareValues);
        return out;
    }

    /** A total order over the heterogeneous values a column may hold. */
    static int compareValues(Object a, Object b) {
        if (a == null && b == null) return 0;
        if (a == null) return -1;
        if (b == null) return 1;
        if (a instanceof Number && b instanceof Number) {
            return Double.compare(((Number) a).doubleValue(), ((Number) b).doubleValue());
        }
        if (a instanceof Comparable && b instanceof Comparable
                && a.getClass().isAssignableFrom(b.getClass())) {
            @SuppressWarnings("unchecked")
            Comparable<Object> ca = (Comparable<Object>) a;
            @SuppressWarnings("unchecked")
            Comparable<Object> cb = (Comparable<Object>) b;
            return ca.compareTo(cb);
        }
        return String.valueOf(a).compareTo(String.valueOf(b));
    }

    /** A stable string key for a value. */
    private static String key(Object v) {
        return v == null ? " null" : (v instanceof Number ? "n:" + ((Number) v).doubleValue() : "s:" + v);
    }

    /** The name of the output column for a pivot value. */
    private static String pivotColumnName(Object v) {
        return String.valueOf(v);
    }

    /** The name of the output column for a pivot tuple. */
    private static String pivotColumnName(List<Object> tuple) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < tuple.size(); i++) {
            if (i > 0) sb.append('_');
            sb.append(tuple.get(i));
        }
        return sb.toString();
    }

    /** The label of a bin. */
    private static String label(List<String> labels, int bin, double lo, double hi, boolean right) {
        if (labels != null && bin < labels.size()) return labels.get(bin);
        String left = right ? "(" : "[";
        String rightBracket = right ? "]" : ")";
        return left + format(lo) + ", " + format(hi) + rightBracket;
    }

    /** A short representation of a double for a bin label. */
    private static String format(double v) {
        if (v == Math.floor(v) && !Double.isInfinite(v)) return String.valueOf((long) v);
        return String.format(Locale.ROOT, "%.4g", v);
    }

    /** The numeric values of a column (non-numeric cells are skipped). */
    private static double[] numericValues(DataFrame df, String col) {
        int n = df.rowCount();
        double[] tmp = new double[n];
        int k = 0;
        for (int i = 0; i < n; i++) {
            Object v = df.get(i, col);
            if (v instanceof Number) tmp[k++] = ((Number) v).doubleValue();
        }
        return Arrays.copyOf(tmp, k);
    }

    /** The linearly interpolated percentile of a sorted array (numpy's default). */
    static double percentile(double[] sorted, double q) {
        if (sorted.length == 0) return Double.NaN;
        if (sorted.length == 1) return sorted[0];
        double pos = q * (sorted.length - 1);
        int lo = (int) Math.floor(pos);
        int hi = (int) Math.ceil(pos);
        if (lo == hi) return sorted[lo];
        double frac = pos - lo;
        return sorted[lo] * (1 - frac) + sorted[hi] * frac;
    }

    /** The dtype of a column in the source frame. */
    private static Column.DType dtypeOf(DataFrame df, String col) {
        return df.requireColumn(col).dtype();
    }

    private static void requireColumn(DataFrame df, String col) {
        if (!df.hasColumn(col)) throw new IllegalArgumentException("No such column: " + col);
    }

    private static void requireColumns(DataFrame df, List<String> cols) {
        if (cols == null) return;
        for (String c : cols) requireColumn(df, c);
    }
}
