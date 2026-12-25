package org.bytedeco.pytorch.dataframe.faiss;

import java.util.Arrays;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveAction;

/**
 * The Vamana index — a DiskANN-style flat proximity graph exposed as a
 * FAISS-compatible {@link Index}.
 *
 * <pre>{@code
 * IndexVamana index = new IndexVamana(d, VamanaParams.defaults());
 * index.add(vecs);                       // builds the graph
 * index.vamana.searchBeam = 100;         // hot-updatable
 * SearchResult r = index.search(query, 10);
 * }</pre>
 *
 * <h2>Recall vs speed</h2>
 * <p>{@link #searchBeam} is the single knob that matters at query time. It is
 * the width of the beam that walks the graph. DiskANN's rule of thumb:
 * {@code L_search = max(4 * k, L_build)} for high recall, and
 * {@code L_search = k} for the fastest possible search that still returns
 * the right neighbourhood most of the time.</p>
 *
 * <h2>Why not just use HNSW?</h2>
 * <p>HNSW trades recall for a hierarchical shortcut, and its recall degrades
 * sharply when the data has many near-duplicate clusters — exactly the shape
 * of embedding data. Vamana's alpha-pruned flat graph keeps the graph
 * navigable through those clusters, so it holds up better at the same
 * latency.</p>
 */
public class IndexVamana extends Index {
    private static final long serialVersionUID = 1L;

    /** The public FAISS-style param object. */
    public final VamanaParams vamana;

    /** The built graph. */
    private transient VamanaGraph graph;

    /** The raw vectors (needed to re-rank and to rebuild the graph). */
    private float[] data;
    private int capacity;

    /** The query-time beam width — hot-updatable. */
    public int searchBeam = 128;

    /** Whether the results are re-scored against the raw vectors. */
    public boolean rerank = true;

    private final boolean lowerIsBetter;

    public IndexVamana(int d, VamanaParams params) {
        this(d, params, MetricType.METRIC_L2);
    }

    public IndexVamana(int d, VamanaParams params, MetricType metric) {
        super(d, metric);
        if (params == null) throw new IllegalArgumentException("params is null");
        this.vamana = params;
        this.lowerIsBetter = (metric == null ? MetricType.METRIC_L2 : metric).lowerIsBetter();
        this.data = new float[0];
        this.capacity = 0;
        this.is_trained = true;
    }

    @Override
    public String indexType() {
        return "Vamana";
    }

    /** The search beam width. */
    public int searchBeam() { return searchBeam; }

    public void setSearchBeam(int v) { this.searchBeam = Math.max(1, v); }

    /** The built graph (null before the first {@link #add}). */
    public VamanaGraph graph() { return graph; }

    @Override
    public synchronized void add(float[] x, int n) {
        if (n <= 0) return;
        checkDim(x, n);
        ensureCapacity((int) ntotal + n);
        System.arraycopy(x, 0, data, (int) ntotal * d, n * d);
        ntotal += n;
        // Rebuild the graph over the full dataset — Vamana's pruning pass is
        // global, so a partial rebuild would not be equivalent.
        buildGraph();
    }

    /**
     * Rebuilds the graph from the current contents.
     *
     * <p>Call this after mutating the vectors in place, or after raising
     * {@link VamanaParams#maxIterations}.</p>
     */
    public synchronized void buildGraph() {
        if (ntotal == 0) {
            graph = new VamanaGraph(0, vamana.R, vamana.L, vamana.alpha);
            return;
        }
        int n = (int) ntotal;
        // The store must expose exactly n vectors — the backing array is
        // padded to the capacity, and a padded store would make every
        // distance wrong.
        VectorStore store = new FlatVectorStore(
                Arrays.copyOf(data, n * d), n, d, metric_type);
        VamanaGraph g = new VamanaGraph(n, vamana.R, vamana.L, vamana.alpha);
        g.build(store, vamana);
        this.graph = g;
    }

    @Override
    public synchronized void reset() {
        ntotal = 0;
        graph = null;
    }

    @Override
    public void reconstruct(long key, float[] recons) {
        if (key < 0 || key >= ntotal)
            throw new IllegalArgumentException("reconstruct key out of range: " + key);
        System.arraycopy(data, (int) key * d, recons, 0, d);
    }

    @Override
    public SearchResult search(float[] xq, int nq, int k) {
        if (nq <= 0 || k <= 0) return emptyResult(nq, k);
        checkDim(xq, nq);
        if (ntotal == 0) return emptyResult(nq, k);
        if (graph == null) buildGraph();
        k = (int) Math.min(k, ntotal);

        float[][] D = new float[nq][k];
        long[][] I = new long[nq][k];

        int beam = Math.max(searchBeam, k);
        float[] bufD = new float[beam];
        long[] bufI = new long[beam];

        // The store must expose exactly ntotal vectors — the backing array is
        // padded to the capacity, and a padded store would corrupt every
        // distance computation.
        VectorStore store = new FlatVectorStore(
                Arrays.copyOf(data, (int) ntotal * d), (int) ntotal, d, metric_type);

        if (nq == 1) {
            searchOne(store, xq, 0, k, beam, bufD, bufI, D[0], I[0]);
            return new SearchResult(D, I);
        }

        // Parallel batch search — same shape as the SVS and HNSW indexes,
        // so the comparison between them is fair.
        int parallelism = Math.max(1, ForkJoinPool.commonPool().getParallelism());
        int chunk = Math.max(1, (nq + parallelism - 1) / parallelism);
        final int kk = k;
        final int bm = beam;
        RecursiveAction root = new RecursiveAction() {
            @Override protected void compute() {
                List<RecursiveAction> tasks = new ArrayList<>();
                for (int s = 0; s < nq; s += chunk) {
                    final int start = s;
                    final int end = Math.min(nq, s + chunk);
                    tasks.add(new RecursiveAction() {
                        @Override protected void compute() {
                            float[] bD = new float[bm];
                            long[] bI = new long[bm];
                            for (int q = start; q < end; q++) {
                                searchOne(store, xq, q, kk, bm, bD, bI, D[q], I[q]);
                            }
                        }
                    });
                }
                invokeAll(tasks);
            }
        };
        ForkJoinPool.commonPool().invoke(root);
        return new SearchResult(D, I);
    }

    private void searchOne(VectorStore store, float[] xq, int q, int k, int beam,
                           float[] bufD, long[] bufI, float[] outD, long[] outI) {
        float[] query = Arrays.copyOfRange(xq, q * d, q * d + d);
        int found = graph.search(store, query, beam, beam, bufD, bufI);
        int take = Math.min(k, found);
        // The graph returns the best `beam`; take the closest k.
        for (int j = 0; j < take; j++) {
            outD[j] = bufD[j];
            outI[j] = bufI[j];
        }
        for (int j = take; j < k; j++) {
            outD[j] = lowerIsBetter ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
            outI[j] = -1L;
        }
    }

    /**
     * Searches and re-scores the candidates against the raw vectors.
     *
     * <p>The graph may be built on a lossy representation; this restores
     * exactness at query time. When the graph is built on the raw vectors
     * (the default) this is a no-op cost-wise, but it still guards against
     * the pruning heuristic having dropped the true nearest neighbour —
     * it re-orders by the exact distance.</p>
     *
     * @param overFetch how many candidates to pull from the graph before
     *                  re-ranking (must be &gt;= k)
     */
    public SearchResult searchReranked(float[] xq, int nq, int k, int overFetch) {
        int fetch = Math.max(k, overFetch);
        if (fetch == k) return search(xq, nq, k);
        int savedBeam = searchBeam;
        searchBeam = Math.max(searchBeam, fetch);
        try {
            SearchResult raw = search(xq, nq, fetch);
            // Re-score each row against the raw vectors and keep the best k.
            float[][] D = new float[nq][k];
            long[][] I = new long[nq][k];
            for (int q = 0; q < nq; q++) {
                Integer[] order = new Integer[raw.k()];
                for (int j = 0; j < raw.k(); j++) order[j] = j;
                final int qq = q;
                final float[] qv = Arrays.copyOfRange(xq, q * d, q * d + d);
                Arrays.sort(order, (a, b) -> {
                    float da = exactDist(qv, raw.I[qq][a]);
                    float db = exactDist(qv, raw.I[qq][b]);
                    return lowerIsBetter ? Float.compare(da, db) : Float.compare(db, da);
                });
                for (int j = 0; j < k; j++) {
                    if (j >= order.length) break;
                    long id = raw.I[q][order[j]];
                    D[q][j] = id >= 0 ? exactDist(qv, id) : Float.POSITIVE_INFINITY;
                    I[q][j] = id;
                }
            }
            return new SearchResult(D, I);
        } finally {
            searchBeam = savedBeam;
        }
    }

    private float exactDist(float[] q, long id) {
        if (id < 0 || id >= ntotal) return Float.POSITIVE_INFINITY;
        int ba = (int) id * d;
        if (metric_type == MetricType.METRIC_INNER_PRODUCT) {
            return DistanceKernel.ipRow(q, data, ba, d);
        }
        return DistanceKernel.l2Row(q, data, ba, d);
    }

    @Override
    public RangeSearchResult range_search(float[] xq, int nq, float radius) {
        // Over-fetch from the graph, then filter by the exact distance.
        int kFetch = (int) Math.min(ntotal, Math.max(searchBeam * 2, 64));
        SearchResult sr = search(xq, nq, kFetch);
        long[] lims = new long[nq + 1];
        int[] counts = new int[nq];
        int total = 0;
        for (int q = 0; q < nq; q++) {
            int c = 0;
            for (int j = 0; j < sr.k(); j++) {
                if (sr.I[q][j] < 0) continue;
                boolean keep = lowerIsBetter ? sr.D[q][j] <= radius : sr.D[q][j] >= radius;
                if (keep) c++;
            }
            counts[q] = c;
            total += c;
            lims[q + 1] = total;
        }
        float[] D = new float[total];
        long[] I = new long[total];
        int p = 0;
        for (int q = 0; q < nq; q++) {
            for (int j = 0; j < sr.k(); j++) {
                if (sr.I[q][j] < 0) continue;
                boolean keep = lowerIsBetter ? sr.D[q][j] <= radius : sr.D[q][j] >= radius;
                if (!keep) continue;
                D[p] = sr.D[q][j];
                I[p] = sr.I[q][j];
                p++;
            }
        }
        return new RangeSearchResult(lims, D, I);
    }

    /** The raw vectors currently stored. */
    public float[] storage() {
        int n = (int) ntotal;
        if (n <= 0) return new float[0];
        return Arrays.copyOf(data, n * d);
    }

    private void ensureCapacity(int need) {
        if (need <= capacity) return;
        int nc = Math.max(Math.max(16, capacity * 2), need);
        data = Arrays.copyOf(data, nc * d);
        capacity = nc;
    }

    private SearchResult emptyResult(int nq, int k) {
        nq = Math.max(0, nq);
        k = Math.max(0, k);
        float[][] D = new float[nq][k];
        long[][] I = new long[nq][k];
        float fill = lowerIsBetter ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY;
        for (int q = 0; q < nq; q++) {
            Arrays.fill(D[q], fill);
            Arrays.fill(I[q], -1);
        }
        return new SearchResult(D, I);
    }
}
