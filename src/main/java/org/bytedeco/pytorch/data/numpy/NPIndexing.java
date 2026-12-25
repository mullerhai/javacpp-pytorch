package org.bytedeco.pytorch.data.numpy;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * NumPy <em>advanced indexing</em>: fancy indexing, boolean masks, scatter/gather
 * and {@code take_along_axis} / {@code put_along_axis} semantics.
 *
 * <p>These are the primitives required by reinforcement-learning workloads:</p>
 * <ul>
 *   <li>sampling a batch of trajectories from a replay buffer ({@link #take}, {@link #takeAlongAxis});</li>
 *   <li>filtering valid transitions with a boolean mask ({@link #booleanMask});</li>
 *   <li>writing per-sample advantages back into a buffer ({@link #putAlongAxis});</li>
 *   <li>finding the indices of the top-k returns ({@link #argwhere}, {@link #argsort});</li>
 * </ul>
 *
 * <p>All routines follow NumPy semantics precisely, including the
 * "advanced indices are broadcast against each other, and a single advanced index
 * keeps the axis in place" rule that trips up most re-implementations.</p>
 */
public final class NPIndexing {
    private NPIndexing() {}

    // ==================================================================
    // take / put along a single axis
    // ==================================================================

    /**
     * NumPy {@code np.take(a, indices, axis)}: copy of {@code a} with
     * {@code indices} applied along {@code axis}.
     *
     * <p>Negative indices count from the end (like Python). When {@code indices}
     * is a scalar the result keeps the axis but with length 1 (NumPy ≥ 1.23
     * behaviour with {@code axis} specified).</p>
     */
    public static NDArray take(NDArray a, NDArray indices, int axis) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        if (indices == null) throw new IllegalArgumentException("indices must not be null");
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        long n = a.shape[ax];

        long[] idx = indices.asLongArray();
        long[] newShape = a.shape.clone();
        newShape[ax] = indices.size;

        NDArray out = new NDArray(a.dtype, newShape);
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(newShape);
        int[] aIdx = new int[a.shape.length];
        int[] oIdx = new int[newShape.length];

        long outer = 1;
        for (int d = 0; d < a.shape.length; d++) if (d != ax) outer *= a.shape[d];

        for (long o = 0; o < outer; o++) {
            // unravel o into the non-reduced coordinates
            long rem = o;
            for (int d = a.shape.length - 1; d >= 0; d--) {
                if (d == ax) { aIdx[d] = 0; continue; }
                aIdx[d] = (int) (rem % a.shape[d]);
                rem /= a.shape[d];
            }
            for (int k = 0; k < idx.length; k++) {
                long sel = idx[k];
                if (sel < 0) sel += n;
                if (sel < 0 || sel >= n) {
                    throw new IndexOutOfBoundsException(
                            "index " + idx[k] + " is out of bounds for axis " + ax + " with size " + n);
                }
                aIdx[ax] = (int) sel;
                int src = NPArrayUtil.ravel(aIdx, aSt);
                // The output keeps the axis in place, so compute the flat
                // destination from the output multi-index.
                System.arraycopy(aIdx, 0, oIdx, 0, a.shape.length);
                oIdx[ax] = k;
                int dst = NPArrayUtil.ravel(oIdx, oSt);
                if (NDArray.isFloatOrComplex(a.dtype)) out.setDouble(dst, a.getDouble(src));
                else out.setLong(dst, a.getLong(src));
            }
        }
        return out;
    }

    /** {@code np.take(a, indices)} along axis 0. */
    public static NDArray take(NDArray a, NDArray indices) { return take(a, indices, 0); }

    /**
     * NumPy {@code np.compress(condition, a, axis=0)}: the elements of
     * {@code a} along {@code axis} where {@code condition} is true.
     *
     * <p>★ Implementation note ★ — {@code compress} differs from
     * {@code a[condition]} in an important way: the condition is applied
     * along a single axis, so the result keeps the rank of the input, and a
     * 1-D condition on a 2-D array selects whole rows.</p>
     *
     * @param condition the boolean condition, one value per element of the axis
     * @param a         the array to compress
     * @param axis      the axis along which to select
     * @return the compressed array
     */
    public static NDArray compress(NDArray condition, NDArray a, int axis) {
        if (condition == null || a == null) {
            throw new IllegalArgumentException("condition and a must not be null");
        }
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        long n = a.shape[ax];
        if (condition.size != n) {
            throw new IllegalArgumentException(
                    "condition length " + condition.size + " does not match axis length " + n);
        }
        int count = 0;
        for (int i = 0; i < condition.size; i++) {
            if (condition.getDouble(i) != 0) count++;
        }
        long[] newShape = a.shape.clone();
        newShape[ax] = count;
        NDArray out = new NDArray(a.dtype, newShape);
        if (count == 0) {
            return out;
        }
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(newShape);
        long outer = 1;
        for (int d = 0; d < a.shape.length; d++) if (d != ax) outer *= a.shape[d];
        int[] aIdx = new int[a.shape.length];
        for (long o = 0; o < outer; o++) {
            long rem = o;
            for (int d = a.shape.length - 1; d >= 0; d--) {
                if (d == ax) { aIdx[d] = 0; continue; }
                aIdx[d] = (int) (rem % a.shape[d]);
                rem /= a.shape[d];
            }
            int k = 0;
            for (int i = 0; i < n; i++) {
                if (condition.getDouble(i) == 0) continue;
                int[] src = aIdx.clone();
                src[ax] = i;
                int[] dst = aIdx.clone();
                dst[ax] = k;
                out.setDouble(NPArrayUtil.ravel(dst, oSt),
                        a.getDouble(NPArrayUtil.ravel(src, aSt)));
                k++;
            }
        }
        return out;
    }

    /** NumPy {@code np.compress(condition, a)} along the first axis. */
    public static NDArray compress(NDArray condition, NDArray a) {
        return compress(condition, a, 0);
    }

    /**
     * NumPy {@code np.delete(a, obj, axis)}: removes the elements at the
     * given indices along {@code axis}.
     *
     * <p>The indices need not be sorted or unique; NumPy removes each
     * occurrence. Negative indices count from the end.</p>
     *
     * @param a    the array to modify
     * @param obj  the indices to remove
     * @param axis the axis along which to remove
     * @return the array with the elements removed
     */
    public static NDArray delete(NDArray a, NDArray obj, int axis) {
        if (a == null || obj == null) {
            throw new IllegalArgumentException("a and obj must not be null");
        }
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        long n = a.shape[ax];
        boolean[] drop = new boolean[(int) n];
        for (int i = 0; i < obj.size; i++) {
            long sel = obj.getLong(i);
            if (sel < 0) sel += n;
            if (sel < 0 || sel >= n) {
                throw new IndexOutOfBoundsException(
                        "index " + obj.getLong(i) + " is out of bounds for axis " + ax
                                + " with size " + n);
            }
            drop[(int) sel] = true;
        }
        int keep = 0;
        for (int i = 0; i < n; i++) if (!drop[i]) keep++;
        long[] newShape = a.shape.clone();
        newShape[ax] = keep;
        NDArray out = new NDArray(a.dtype, newShape);
        if (keep == 0) {
            return out;
        }
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(newShape);
        long outer = 1;
        for (int d = 0; d < a.shape.length; d++) if (d != ax) outer *= a.shape[d];
        int[] aIdx = new int[a.shape.length];
        for (long o = 0; o < outer; o++) {
            long rem = o;
            for (int d = a.shape.length - 1; d >= 0; d--) {
                if (d == ax) { aIdx[d] = 0; continue; }
                aIdx[d] = (int) (rem % a.shape[d]);
                rem /= a.shape[d];
            }
            int k = 0;
            for (int i = 0; i < n; i++) {
                if (drop[i]) continue;
                int[] src = aIdx.clone();
                src[ax] = i;
                int[] dst = aIdx.clone();
                dst[ax] = k;
                out.setDouble(NPArrayUtil.ravel(dst, oSt),
                        a.getDouble(NPArrayUtil.ravel(src, aSt)));
                k++;
            }
        }
        return out;
    }

    /** NumPy {@code np.delete(a, obj)} along the first axis. */
    public static NDArray delete(NDArray a, NDArray obj) {
        return delete(a, obj, 0);
    }

    /**
     * NumPy {@code np.insert(a, obj, values, axis)}: inserts {@code values}
     * before the given index along {@code axis}.
     *
     * <p>★ Implementation note ★ — the index is <b>clipped</b> rather than
     * validated: NumPy accepts {@code obj} past the end of the axis and
     * appends there, and negative indices count from the end. The number of
     * inserted rows comes from the extent of {@code values} along the axis
     * when {@code values} has the same rank as {@code a}, and is 1
     * otherwise; the remaining dimensions of {@code values} are broadcast
     * against the shape of {@code a} with the axis removed. Inserting
     * {@code [9, 9, 9, 9]} into a {@code (3, 4)} array along axis 0 gives a
     * {@code (4, 4)} array whose second row is the inserted one, whereas
     * inserting a scalar gives a {@code (4, 4)} array whose second row is
     * filled with that scalar.</p>
     *
     * @param a      the array to insert into
     * @param obj    the index at which to insert, before the existing element
     * @param values the values to insert
     * @param axis   the axis along which to insert
     * @return the array with the values inserted
     */
    public static NDArray insert(NDArray a, int obj, NDArray values, int axis) {
        if (a == null || values == null) {
            throw new IllegalArgumentException("a and values must not be null");
        }
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        long n = a.shape[ax];
        // Clip the insertion point into [0, n].
        int at = obj < 0 ? (int) (n + obj) : obj;
        if (at < 0) at = 0;
        if (at > n) at = (int) n;

        // The shape of one inserted slice: a's shape without the axis.
        long[] sliceShape = dropAxis(a.shape, ax);
        // How many rows are inserted along the axis?
        long nIns = (values.shape.length == a.shape.length) ? values.shape[ax] : 1;
        // The values are broadcast against the slice shape. The insertion
        // axis of the values is dropped when it is present.
        long[] vShape = values.shape.length == a.shape.length
                ? dropAxis(values.shape, ax) : values.shape;
        // NumPy treats a 1-D values array as a row of the slice shape when
        // the slice shape has more than one dimension.
        if (vShape.length == 1 && sliceShape.length > 1 && vShape[0] == sliceShape[sliceShape.length - 1]) {
            long[] promoted = new long[sliceShape.length];
            System.arraycopy(sliceShape, 0, promoted, 0, sliceShape.length - 1);
            promoted[sliceShape.length - 1] = vShape[0];
            vShape = promoted;
        }
        long[] vBc = NPArrayUtil.broadcastShapes(vShape, sliceShape);
        long[] vStr = NPArrayUtil.stridesOf(vShape);

        long[] newShape = a.shape.clone();
        newShape[ax] = n + nIns;
        NDArray out = new NDArray(a.dtype, newShape);

        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(newShape);
        long totalSlices = 1;
        for (long d : sliceShape) totalSlices *= d;

        for (long s = 0; s < totalSlices; s++) {
            int[] sIdx = new int[sliceShape.length];
            long rem = s;
            for (int d = sliceShape.length - 1; d >= 0; d--) {
                sIdx[d] = (int) (rem % sliceShape[d]);
                rem /= sliceShape[d];
            }
            // Copy the elements before the insertion point.
            for (int i = 0; i < at; i++) {
                copyElement(a, aSt, sIdx, ax, i, i, out, oSt);
            }
            // Insert the new rows.
            for (long v = 0; v < nIns; v++) {
                int[] vIdx = new int[vShape.length];
                for (int d = 0; d < vShape.length; d++) {
                    // Broadcast the slice coordinate onto the value axis.
                    int coord = (d < sIdx.length) ? sIdx[d] : 0;
                    if (vShape[d] == 1) coord = 0;
                    vIdx[d] = coord;
                }
                double val = values.getDouble((int) NPArrayUtil.ravel(vIdx, vStr));
                copyValue(sIdx, ax, (int) (at + v), out, oSt, val);
            }
            // Copy the elements after the insertion point.
            for (int i = at; i < n; i++) {
                copyElement(a, aSt, sIdx, ax, i, (int) (at + nIns + (i - at)), out, oSt);
            }
        }
        return out;
    }

    /** Drops one axis from a shape. */
    private static long[] dropAxis(long[] shape, int ax) {
        long[] out = new long[shape.length - 1];
        int k = 0;
        for (int d = 0; d < shape.length; d++) if (d != ax) out[k++] = shape[d];
        return out;
    }

    /** Copies one element of {@code a} into {@code out}. */
    private static void copyElement(NDArray a, long[] aSt, int[] sIdx,
                                    int ax, int srcPos, int outPos, NDArray out, long[] oSt) {
        int[] src = new int[a.shape.length];
        int q = 0;
        for (int d = 0; d < a.shape.length; d++) {
            src[d] = d == ax ? srcPos : sIdx[q++];
        }
        int[] dst = src.clone();
        dst[ax] = outPos;
        out.setDouble(NPArrayUtil.ravel(dst, oSt), a.getDouble(NPArrayUtil.ravel(src, aSt)));
    }

    /** Copies a constant value into one position of {@code out}. */
    private static void copyValue(int[] sIdx, int ax, int outPos, NDArray out, long[] oSt,
                                  double val) {
        int[] dst = new int[out.shape.length];
        int q = 0;
        for (int d = 0; d < out.shape.length; d++) {
            dst[d] = d == ax ? outPos : (q < sIdx.length ? sIdx[q] : 0);
            if (d != ax) q++;
        }
        out.setDouble(NPArrayUtil.ravel(dst, oSt), val);
    }

    /** NumPy {@code np.insert(a, obj, values)} along the first axis. */
    public static NDArray insert(NDArray a, int obj, NDArray values) {
        return insert(a, obj, values, 0);
    }

    /**
     * NumPy {@code np.put(a, indices, values, axis)}: in-place scatter along
     * {@code axis}. Values beyond the index list are ignored; missing values are
     * broadcast.
     */
    public static void put(NDArray a, NDArray indices, NDArray values, int axis) {
        if (a == null || indices == null || values == null) {
            throw new IllegalArgumentException("a, indices and values must not be null");
        }
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        long n = a.shape[ax];
        long[] idx = indices.asLongArray();
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        int[] aIdx = new int[a.shape.length];

        long outer = 1;
        for (int d = 0; d < a.shape.length; d++) if (d != ax) outer *= a.shape[d];

        // Values may be scalar (size 1) or match the indexed length.
        boolean valuesScalar = values.size == 1;

        for (long o = 0; o < outer; o++) {
            long rem = o;
            for (int d = a.shape.length - 1; d >= 0; d--) {
                if (d == ax) { aIdx[d] = 0; continue; }
                aIdx[d] = (int) (rem % a.shape[d]);
                rem /= a.shape[d];
            }
            for (int k = 0; k < idx.length; k++) {
                long sel = idx[k];
                if (sel < 0) sel += n;
                if (sel < 0 || sel >= n) {
                    throw new IndexOutOfBoundsException(
                            "index " + idx[k] + " is out of bounds for axis " + ax + " with size " + n);
                }
                aIdx[ax] = (int) sel;
                int dst = NPArrayUtil.ravel(aIdx, aSt);
                double v = valuesScalar
                        ? values.getDouble(0)
                        : values.getDouble((int) (k % values.size));
                if (NDArray.isFloatOrComplex(a.dtype)) a.setDouble(dst, v);
                else a.setLong(dst, (long) v);
            }
        }
    }

    /** {@code np.put(a, indices, values)} along axis 0. */
    public static void put(NDArray a, NDArray indices, NDArray values) { put(a, indices, values, 0); }

    /**
     * NumPy {@code np.put(a, indices, values)}: writes {@code values} into
     * {@code a} at the given <b>flat</b> indices.
     *
     * <p>★ Implementation note ★ — NumPy's {@code np.put} indexes the
     * <b>flattened</b> array, unlike {@code np.put_along_axis}, which works
     * along a single axis. Writing {@code np.put(a, [0, 1], v)} therefore
     * touches the first two elements of the first row, not the first two
     * rows. Passing the axis-aware {@code put(a, idx, val, axis)} where NumPy
     * would use {@code np.put} silently scatters the values to the wrong
     * places.</p>
     *
     * <p>Values beyond the length of the index list are ignored, and a
     * single value is repeated for every index.</p>
     *
     * @param a       the array to modify in place
     * @param indices the flat indices to write to
     * @param values  the values to write
     */
    public static void putFlat(NDArray a, NDArray indices, NDArray values) {
        if (a == null || indices == null || values == null) {
            throw new IllegalArgumentException("a, indices and values must not be null");
        }
        long n = a.size;
        long[] idx = indices.asLongArray();
        for (int k = 0; k < idx.length; k++) {
            long sel = idx[k];
            if (sel < 0) sel += n;
            if (sel < 0 || sel >= n) {
                throw new IndexOutOfBoundsException(
                        "index " + idx[k] + " is out of bounds for a flat size of " + n);
            }
            double v = values.size == 1 ? values.getDouble(0) : values.getDouble(k);
            a.setDouble((int) sel, v);
        }
    }

    // ==================================================================
    // take_along_axis / put_along_axis
    // ==================================================================

    /**
     * NumPy {@code np.take_along_axis(a, indices, axis)}: gather elements from
     * {@code a} at {@code indices}, where {@code indices} has the same rank as
     * {@code a} and matches its shape along every axis except {@code axis}.
     *
     * <p>This is the workhorse for RL: e.g. gathering per-timestep advantages
     * for a batch of sampled trajectories.</p>
     */
    public static NDArray takeAlongAxis(NDArray a, NDArray indices, int axis) {
        if (a == null || indices == null) {
            throw new IllegalArgumentException("a and indices must not be null");
        }
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        if (indices.shape.length != a.shape.length) {
            throw new IllegalArgumentException(
                    "indices must have the same rank as a: " + indices.shape.length
                            + " vs " + a.shape.length);
        }
        for (int d = 0; d < a.shape.length; d++) {
            if (d != ax && indices.shape[d] != a.shape[d]) {
                throw new IllegalArgumentException(
                        "indices.shape[" + d + "] (" + indices.shape[d]
                                + ") must match a.shape[" + d + "] (" + a.shape[d] + ")");
            }
        }
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(indices.shape);
        int[] aIdx = new int[a.shape.length];
        NDArray out = new NDArray(a.dtype, indices.shape);

        for (int flat = 0; flat < out.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, indices.shape, oSt, aIdx);
            long sel = indices.getLong(flat);
            long n = a.shape[ax];
            if (sel < 0) sel += n;
            if (sel < 0 || sel >= n) {
                throw new IndexOutOfBoundsException(
                        "index " + sel + " is out of bounds for axis " + ax + " with size " + n);
            }
            aIdx[ax] = (int) sel;
            int src = NPArrayUtil.ravel(aIdx, aSt);
            if (NDArray.isFloatOrComplex(a.dtype)) out.setDouble(flat, a.getDouble(src));
            else out.setLong(flat, a.getLong(src));
        }
        return out;
    }

    /**
     * NumPy {@code np.put_along_axis(a, indices, values, axis)}: scatter
     * {@code values} into {@code a} at the positions given by {@code indices}.
     */
    public static void putAlongAxis(NDArray a, NDArray indices, NDArray values, int axis) {
        if (a == null || indices == null || values == null) {
            throw new IllegalArgumentException("a, indices and values must not be null");
        }
        int ax = NPArrayUtil.normalizeAxis(axis, a.shape.length);
        if (indices.shape.length != a.shape.length) {
            throw new IllegalArgumentException("indices must have the same rank as a");
        }
        long[] aSt = NPArrayUtil.stridesOf(a.shape);
        long[] oSt = NPArrayUtil.stridesOf(indices.shape);
        int[] aIdx = new int[a.shape.length];
        boolean valuesScalar = values.size == 1;

        for (int flat = 0; flat < indices.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, indices.shape, oSt, aIdx);
            long sel = indices.getLong(flat);
            long n = a.shape[ax];
            if (sel < 0) sel += n;
            if (sel < 0 || sel >= n) {
                throw new IndexOutOfBoundsException(
                        "index " + sel + " is out of bounds for axis " + ax + " with size " + n);
            }
            aIdx[ax] = (int) sel;
            int dst = NPArrayUtil.ravel(aIdx, aSt);
            double v = valuesScalar ? values.getDouble(0) : values.getDouble(flat);
            if (NDArray.isFloatOrComplex(a.dtype)) a.setDouble(dst, v);
            else a.setLong(dst, (long) v);
        }
    }

    // ==================================================================
    // boolean masking
    // ==================================================================

    /**
     * NumPy boolean-mask indexing: {@code a[mask]} where {@code mask} is a
     * boolean array. The result is 1-D with the elements of {@code a} whose
     * corresponding mask entry is true, in C-order.
     *
     * <p>When {@code mask} has fewer dimensions than {@code a}, it is matched
     * against the <em>leading</em> dimensions of {@code a} (NumPy semantics):
     * {@code a.shape[k]} must equal {@code mask.shape[k]} for the first
     * {@code mask.ndim} dimensions.</p>
     */
    public static NDArray booleanMask(NDArray a, NDArray mask) {
        if (a == null || mask == null) throw new IllegalArgumentException("a and mask must not be null");
        if (mask.dtype == DType.BOOL || NDArray.isFloatFamily(mask.dtype)) {
            // Accepted: NumPy allows any dtype for a boolean index; non-zero is true.
        } else if (mask.dtype.isComplex()) {
            throw new IllegalArgumentException("mask must not have a complex dtype");
        }
        if (mask.shape.length > a.shape.length) {
            throw new IllegalArgumentException(
                    "boolean index did not match indexed array along dimension " + a.shape.length);
        }
        // The mask must be compatible with the leading dimensions of `a`.
        for (int d = 0; d < mask.shape.length; d++) {
            if (mask.shape[d] != a.shape[d]) {
                throw new IllegalArgumentException(
                        "boolean index did not match indexed array along dimension " + d
                                + "; boolean index has shape " + java.util.Arrays.toString(mask.shape)
                                + " but indexed array has shape " + java.util.Arrays.toString(a.shape));
            }
        }
        int[] aIdx = new int[a.shape.length];
        long[] maskSt = NPArrayUtil.stridesOf(mask.shape);

        // The mask covers the leading axes of `a`; the remaining axes are free.
        List<Integer> kept = new ArrayList<>();
        for (int flat = 0; flat < a.size; flat++) {
            NPArrayUtil.fillMultiIndex(flat, a.shape, NPArrayUtil.stridesOf(a.shape), aIdx);
            int mFlat = 0;
            for (int d = 0; d < mask.shape.length; d++) {
                mFlat += (int) (aIdx[d] * maskSt[d]);
            }
            if (mask.getLong(mFlat) != 0) kept.add(flat);
        }
        NDArray out = new NDArray(a.dtype, new long[]{kept.size()});
        for (int i = 0; i < kept.size(); i++) {
            int src = kept.get(i);
            if (NDArray.isFloatOrComplex(a.dtype)) out.setDouble(i, a.getDouble(src));
            else out.setLong(i, a.getLong(src));
        }
        return out;
    }

    /**
     * NumPy {@code np.argwhere(a)}: indices of the non-zero elements as an
     * {@code (N, ndim)} array, in C-order.
     */
    public static NDArray argwhere(NDArray a) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        int ndim = a.shape.length;
        long[] st = NPArrayUtil.stridesOf(a.shape);
        int[] idx = new int[Math.max(ndim, 1)];
        int count = 0;
        for (int flat = 0; flat < a.size; flat++) {
            if (a.getDouble(flat) != 0) count++;
        }
        NDArray out = new NDArray(DType.INT64, new long[]{count, Math.max(ndim, 1)});
        int k = 0;
        for (int flat = 0; flat < a.size; flat++) {
            if (a.getDouble(flat) == 0) continue;
            NPArrayUtil.fillMultiIndex(flat, a.shape, st, idx);
            for (int d = 0; d < ndim; d++) out.setLong(k * Math.max(ndim, 1) + d, idx[d]);
            k++;
        }
        return out;
    }

    /**
     * NumPy {@code np.nonzero(a)} for 1-D arrays: the indices of the non-zero
     * elements. For multi-dimensional arrays the NumPy API returns one array
     * per dimension — use {@link #nonzeroMulti} for that.
     */
    public static NDArray nonzero1d(NDArray a) {
        int count = 0;
        for (int i = 0; i < a.size; i++) if (a.getDouble(i) != 0) count++;
        NDArray out = new NDArray(DType.INT64, new long[]{count});
        int k = 0;
        for (int i = 0; i < a.size; i++) if (a.getDouble(i) != 0) out.setLong(k++, i);
        return out;
    }

    /** NumPy {@code np.nonzero(a)} for N-D arrays: one index array per dimension. */
    public static NDArray[] nonzeroMulti(NDArray a) {
        int ndim = a.shape.length;
        int[] counts = new int[Math.max(ndim, 1)];
        long[] st = NPArrayUtil.stridesOf(a.shape);
        int[] idx = new int[Math.max(ndim, 1)];
        for (int flat = 0; flat < a.size; flat++) {
            if (a.getDouble(flat) == 0) continue;
            NPArrayUtil.fillMultiIndex(flat, a.shape, st, idx);
            for (int d = 0; d < ndim; d++) counts[d]++;
        }
        NDArray[] out = new NDArray[Math.max(ndim, 1)];
        for (int d = 0; d < out.length; d++) out[d] = new NDArray(DType.INT64, new long[]{counts[d]});
        int[] fill = new int[Math.max(ndim, 1)];
        for (int flat = 0; flat < a.size; flat++) {
            if (a.getDouble(flat) == 0) continue;
            NPArrayUtil.fillMultiIndex(flat, a.shape, st, idx);
            for (int d = 0; d < ndim; d++) out[d].setLong(fill[d]++, idx[d]);
        }
        return out;
    }

    // ==================================================================
    // composite helpers used heavily by RL code
    // ==================================================================

    /**
     * Gather rows of a 2-D array by a list of row indices, returning a new array.
     * Equivalent to {@code a[indices, :]} in NumPy.
     */
    public static NDArray gatherRows(NDArray a, long[] rowIndices) {
        if (a.shape.length != 2) {
            throw new IllegalArgumentException("gatherRows expects a 2-D array, got ndim=" + a.shape.length);
        }
        NDArray out = new NDArray(a.dtype, new long[]{rowIndices.length, a.shape[1]});
        for (int r = 0; r < rowIndices.length; r++) {
            long ri = rowIndices[r];
            if (ri < 0) ri += a.shape[0];
            if (ri < 0 || ri >= a.shape[0]) {
                throw new IndexOutOfBoundsException("row index " + rowIndices[r] + " out of range");
            }
            for (int c = 0; c < a.shape[1]; c++) {
                int src = (int) (ri * a.shape[1] + c);
                int dst = (int) (r * a.shape[1] + c);
                if (NDArray.isFloatOrComplex(a.dtype)) out.setDouble(dst, a.getDouble(src));
                else out.setLong(dst, a.getLong(src));
            }
        }
        return out;
    }

    /**
     * Select a contiguous time slice {@code [t0, t1)} along axis 0, returning a
     * view-like copy. Handy for episode extraction from a trajectory buffer.
     */
    public static NDArray sliceTime(NDArray a, long t0, long t1) {
        if (a.shape.length == 0) throw new IllegalArgumentException("sliceTime needs at least 1 dimension");
        long n = a.shape[0];
        if (t0 < 0) t0 += n;
        if (t1 < 0) t1 += n;
        if (t0 < 0 || t1 > n || t0 > t1) {
            throw new IndexOutOfBoundsException("invalid time slice [" + t0 + ", " + t1 + ") for size " + n);
        }
        long[] newShape = a.shape.clone();
        newShape[0] = t1 - t0;
        NDArray out = new NDArray(a.dtype, newShape);
        long inner = 1;
        for (int d = 1; d < a.shape.length; d++) inner *= a.shape[d];
        for (long t = t0; t < t1; t++) {
            for (long i = 0; i < inner; i++) {
                int src = (int) (t * inner + i);
                int dst = (int) ((t - t0) * inner + i);
                if (NDArray.isFloatOrComplex(a.dtype)) out.setDouble(dst, a.getDouble(src));
                else out.setLong(dst, a.getLong(src));
            }
        }
        return out;
    }

    /** Convenience: indices of the {@code k} largest elements (descending). */
    public static long[] topKIndices(NDArray a, int k) {
        if (a == null) throw new IllegalArgumentException("a must not be null");
        int n = (int) a.size;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        final NDArray arr = a;
        Arrays.sort(order, (x, y) -> Double.compare(arr.getDouble(y), arr.getDouble(x)));
        int m = Math.min(k, n);
        long[] out = new long[m];
        for (int i = 0; i < m; i++) out[i] = order[i];
        return out;
    }
}
