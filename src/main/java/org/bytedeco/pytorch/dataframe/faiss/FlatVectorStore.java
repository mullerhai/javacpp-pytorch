package org.bytedeco.pytorch.dataframe.faiss;

/**
 * A {@link VectorStore} over a plain row-major {@code float[]} matrix.
 *
 * <p>Distances go through {@link DistanceKernel} (or the Project Panama SIMD
 * kernel when it is available), so the hot loops are the same ones the HNSW
 * index already uses.</p>
 *
 * <h2>Zero-copy views</h2>
 * <p>A store may expose a <b>window</b> into a larger matrix — a contiguous
 * range of rows, starting at a given offset. The clustered SVS index relies
 * on this: each cluster is a window into one big residual matrix. Copying
 * the window per query would copy the entire cluster on every single
 * query, which is exactly the kind of allocation that turns a fast index
 * into a slow one.</p>
 */
public final class FlatVectorStore implements VectorStore {

    private final float[] data;
    /** The offset of the first row of this view, in elements. */
    private final int offset;
    private final int n;
    private final int d;
    private final MetricType metric;

    public FlatVectorStore(float[] data, int n, int d, MetricType metric) {
        this(data, 0, n, d, metric);
    }

    /**
     * Creates a view over {@code n} rows starting at element {@code offset}.
     *
     * @param data   the backing matrix
     * @param offset the element offset of the first row
     * @param n      the number of rows in the view
     * @param d      the dimension
     * @param metric the distance metric
     */
    public FlatVectorStore(float[] data, int offset, int n, int d, MetricType metric) {
        if (d <= 0) throw new IllegalArgumentException("d must be > 0");
        if (offset < 0) throw new IllegalArgumentException("offset must be >= 0");
        if (n < 0) throw new IllegalArgumentException("n must be >= 0");
        this.data = data;
        this.offset = offset;
        this.n = n;
        this.d = d;
        this.metric = metric == null ? MetricType.METRIC_L2 : metric;
    }

    /**
     * Creates a zero-copy view over a contiguous row range of an existing store.
     *
     * @param base the backing store
     * @param from the first row of the view (relative to {@code base})
     * @param count the number of rows
     */
    public static FlatVectorStore view(FlatVectorStore base, int from, int count) {
        if (from < 0 || count < 0 || from + count > base.size())
            throw new IllegalArgumentException("view out of range");
        return new FlatVectorStore(base.data, base.offset + from * base.d, count, base.d, base.metric);
    }

    @Override
    public int size() { return n; }

    /** The vector dimension. */
    @Override
    public int dim() { return d; }

    /** The raw row-major storage. */
    public float[] data() { return data; }

    /** The element offset of the first row of this view. */
    public int offset() { return offset; }

    /** The distance metric. */
    public MetricType metric() { return metric; }

    @Override
    public float dist(int a, int b) {
        int ba = offset + a * d, bb = offset + b * d;
        if (metric == MetricType.METRIC_INNER_PRODUCT) {
            return VectorDistanceKernel.AVAILABLE
                    ? VectorDistanceKernel.ipRow(data, ba, data, bb, d)
                    : DistanceKernel.ipRow(data, ba, data, bb, d);
        }
        return VectorDistanceKernel.AVAILABLE
                ? VectorDistanceKernel.l2Row(data, ba, data, bb, d)
                : DistanceKernel.l2Row(data, ba, data, bb, d);
    }

    @Override
    public float distQ(float[] q, int a) {
        int ba = offset + a * d;
        if (metric == MetricType.METRIC_INNER_PRODUCT) {
            return VectorDistanceKernel.AVAILABLE
                    ? VectorDistanceKernel.ipRow(q, data, ba, d)
                    : DistanceKernel.ipRow(q, data, ba, d);
        }
        return VectorDistanceKernel.AVAILABLE
                ? VectorDistanceKernel.l2Row(q, data, ba, d)
                : DistanceKernel.l2Row(q, data, ba, d);
    }

    /** The distance between a raw vector and a stored one — used for residual math. */
    public float distRaw(float[] v, int a) {
        int ba = offset + a * d;
        if (metric == MetricType.METRIC_INNER_PRODUCT) {
            return DistanceKernel.ipRow(v, data, ba, d);
        }
        return DistanceKernel.l2Row(v, data, ba, d);
    }
}
