package org.bytedeco.pytorch.dataframe;

import java.util.List;

/**
 * The single, canonical <b>total order</b> over the heterogeneous values a
 * column may hold.
 *
 * <h2>Why this class exists</h2>
 * <p>Before this class there were <em>two</em> independent comparison
 * implementations in the DataFrame engine:</p>
 * <ul>
 *   <li>{@code DataFrame.compareVals}, used by the eager
 *       {@code sortValues} path;</li>
 *   <li>{@code Expression.compareVals}, used by the lazy
 *       {@code sort(Expression...)} path.</li>
 * </ul>
 *
 * <p>They happened to agree today, but nothing structurally forced them to.
 * The moment one of them gained a feature — a null-placement option, a
 * temporal comparison, a case-insensitive string mode — the two paths would
 * silently diverge, and the symptom would be a lazy frame whose row order
 * differs from the eager one. That is precisely the class of bug that makes
 * a lazy engine untrustworthy, because the pipeline still runs, the metrics
 * still look plausible, and the results are quietly wrong.</p>
 *
 * <p>Both paths now delegate here, so there is exactly one definition of
 * "sorted" in the engine.</p>
 *
 * <h2>The order</h2>
 * <ol>
 *   <li>Numbers compare numerically (as {@code double}), so an {@code INT64}
 *       column and a {@code FLOAT64} column with the same values sort
 *       identically.</li>
 *   <li>Booleans compare {@code false} before {@code true}.</li>
 *   <li>Comparables of the same type compare naturally (this covers the
 *       temporal types).</li>
 *   <li>Everything else falls back to the lexicographic order of its string
 *       representation, which is total and deterministic.</li>
 *   <li>Nulls sort before every other value by default; with
 *       {@code nullsLast=true} they sort after.</li>
 * </ol>
 */
public final class ValueOrdering {
    private ValueOrdering() {}

    /**
     * The canonical comparison, with the nulls first.
     *
     * @param a the first value
     * @param b the second value
     * @return a negative number, zero or a positive number
     */
    public static int compare(Object a, Object b) {
        return compare(a, b, false);
    }

    /**
     * The canonical comparison with an explicit null placement.
     *
     * @param a         the first value
     * @param b         the second value
     * @param nullsLast whether the nulls sort after every other value
     * @return a negative number, zero or a positive number
     */
    public static int compare(Object a, Object b, boolean nullsLast) {
        if (a == null && b == null) return 0;
        if (a == null) return nullsLast ? 1 : -1;
        if (b == null) return nullsLast ? -1 : 1;
        return compareNonNull(a, b);
    }

    /**
     * The comparison of two non-null values.
     *
     * @param a the first value
     * @param b the second value
     */
    public static int compareNonNull(Object a, Object b) {
        if (a == null && b == null) return 0;
        if (a == null) return -1;
        if (b == null) return 1;

        if (a instanceof Number && b instanceof Number) {
            return Double.compare(((Number) a).doubleValue(), ((Number) b).doubleValue());
        }
        if (a instanceof Boolean && b instanceof Boolean) {
            return Boolean.compare((Boolean) a, (Boolean) b);
        }
        // Two values of the same Comparable type compare naturally. The
        // class check keeps the comparison total: comparing a LocalDate with
        // a String would throw, so it falls through to the string order.
        if (a instanceof Comparable && b instanceof Comparable
                && a.getClass().isAssignableFrom(b.getClass())) {
            @SuppressWarnings("unchecked")
            Comparable<Object> ca = (Comparable<Object>) a;
            @SuppressWarnings("unchecked")
            Comparable<Object> cb = (Comparable<Object>) b;
            try {
                return ca.compareTo(cb);
            } catch (RuntimeException ignored) {
                // Fall through to the string order below.
            }
        }
        return String.valueOf(a).compareTo(String.valueOf(b));
    }

    /**
     * Sort the given row indices by the given key columns, using the
     * canonical order.
     *
     * <p>The sort is <b>stable</b>: rows whose keys compare equal keep their
     * original relative order. This matters for reproducibility: without it,
     * two runs over the same data could produce different orderings, and the
     * eager and the lazy paths could disagree on the order of the tied
     * rows.</p>
     *
     * @param keys         the key values, one array per column
     * @param descending   the sort direction of each column
     * @param nullsLast    whether the nulls sort last in every column
     * @return the sorted row indices
     */
    public static int[] sortIndices(Object[][] keys, boolean[] descending, boolean nullsLast) {
        int n = keys.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;

        java.util.Arrays.sort(order, (x, y) -> {
            for (int c = 0; c < keys[x].length; c++) {
                int cmp = compare(keys[x][c], keys[y][c], nullsLast);
                if (cmp != 0) return descending[c] ? -cmp : cmp;
            }
            // Equal keys: keep the original order (stable sort).
            return Integer.compare(x, y);
        });

        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = order[i];
        return idx;
    }
}
