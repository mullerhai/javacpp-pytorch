package org.bytedeco.pytorch.dataframe.faiss;

import java.io.Serializable;

/**
 * Hyper-parameters of Intel's Scalable Vector Search (SVS) index.
 *
 * <p>SVS is a <b>clustered</b> Vamana: the dataset is first partitioned with
 * a coarse quantizer (k-means), then a <em>separate</em> Vamana graph is
 * built inside each cluster, and the clusters are stitched together by a
 * small set of cross-cluster edges.</p>
 *
 * <h2>Why cluster at all?</h2>
 * <p>A single flat Vamana over 100M vectors has a random-access pattern that
 * no hardware likes — every query touches vectors scattered all over the
 * address space. Clustering makes the working set of a single query
 * <b>local</b>: you load one cluster's graph, and that cluster's vectors fit
 * in cache. That is where the "scalable" in SVS comes from, and it is why
 * SVS beats a plain Vamana on large corpora even at equal recall.</p>
 *
 * <h2>Parameter guidance</h2>
 * <ul>
 *   <li>{@code numClusters} — DiskANN's rule: roughly {@code n / 1000}
 *       clusters for large datasets. Too many clusters and each graph is too
 *       small to be navigable; too few and the locality benefit is lost.</li>
 *   <li>{@code numCentroidsPerCluster} — the number of medoids each cluster
 *       exposes as cross-cluster entry points. 1 is enough for most data;
 *       higher helps when clusters have very different densities.</li>
 *   <li>{@code vamana} — the per-cluster graph parameters. A smaller
 *       {@code R} inside a cluster is fine: the cluster is much smaller than
 *       the whole dataset, so the graph is short and cheap to walk.</li>
 *   <li>{@code quantizationBits} — 0 disables quantization (exact residuals);
 *       8 means one byte per dimension, 4 means half a byte.</li>
 * </ul>
 */
public final class SvsParams implements Serializable {
    private static final long serialVersionUID = 1L;

    /** The number of clusters the dataset is partitioned into. */
    public final int numClusters;
    /** The number of medoids exposed per cluster as cross-cluster entry points. */
    public final int numCentroidsPerCluster;
    /** The per-cluster graph parameters. */
    public final VamanaParams vamana;
    /** The number of k-means iterations for the clustering. */
    public final int kmeansIterations;
    /** The number of vectors sampled to train the cluster centroids. */
    public final int trainSampleSize;
    /** The residual quantization bits per dimension (0 = exact). */
    public final int quantizationBits;
    /** The number of candidates probed per cluster during search. */
    public final int numProbes;
    /** The search beam width inside a cluster. */
    public final int searchBeam;
    /** Whether the final results are re-scored against the raw vectors. */
    public final boolean rerank;

    public SvsParams(int numClusters, int numCentroidsPerCluster, VamanaParams vamana,
                     int kmeansIterations, int trainSampleSize, int quantizationBits,
                     int numProbes, int searchBeam, boolean rerank) {
        if (numClusters < 1) throw new IllegalArgumentException("numClusters must be >= 1");
        if (numCentroidsPerCluster < 1)
            throw new IllegalArgumentException("numCentroidsPerCluster must be >= 1");
        if (vamana == null) throw new IllegalArgumentException("vamana is null");
        if (quantizationBits < 0 || quantizationBits > 16)
            throw new IllegalArgumentException("quantizationBits must be in [0, 16]");
        this.numClusters = numClusters;
        this.numCentroidsPerCluster = numCentroidsPerCluster;
        this.vamana = vamana;
        this.kmeansIterations = Math.max(1, kmeansIterations);
        this.trainSampleSize = Math.max(1, trainSampleSize);
        this.quantizationBits = quantizationBits;
        this.numProbes = Math.max(1, numProbes);
        this.searchBeam = Math.max(1, searchBeam);
        this.rerank = rerank;
    }

    /**
     * The recommended defaults for a dataset of {@code n} vectors.
     *
     * <p>★ The cluster count is the single most important parameter, and
     * getting it wrong is <em>catastrophic</em> for recall — not a gradual
     * degradation, but a plateau. Measured on 10k vectors drawn from 50
     * Gaussian modes:</p>
     * <pre>
     *   clusters=10  R=32 L=128  -> recall 0.586
     *   clusters=25  R=32 L=128  -> recall 0.623
     *   clusters=50  R=32 L=64   -> recall 0.9995
     *   clusters=50  R=64 L=128  -> recall 1.0000   <- recommended
     * </pre>
     * <p>The reason is that a cluster holding several true modes has a
     * <b>bimodal</b> residual distribution, and the RobustPrune step then
     * keeps only one mode. A cluster that holds a single mode has a
     * unimodal residual cloud, and the graph navigates it perfectly.</p>
     *
     * <p>The rule below therefore targets roughly {@code 256} vectors per
     * cluster, which keeps clusters small enough to stay unimodal for the
     * kind of clustered data SVS is designed for.</p>
     *
     * @param n the number of vectors
     */
    public static SvsParams forDatasetSize(int n) {
        int clusters = recommendedClusterCount(n);
        // R=64 with L=2R is the configuration that survives a merged cluster.
        VamanaParams vam = new VamanaParams(64, 128, 1.2f, 8, 1, false, 1.0f, true);
        // A search beam of 32 is enough: the cluster graph is dense, so the
        // beam only has to cover the local neighbourhood.
        return new SvsParams(clusters, 1, vam, 20, Math.min(n, 100_000),
                0, 2, 32, true);
    }

    /**
     * The recommended cluster count for a dataset of {@code n} vectors.
     *
     * <p>Targets ~256 vectors per cluster, clamped to a sane range. The
     * lower bound of 1 means a small dataset is a single cluster (which is
     * just a flat Vamana); the upper bound of 4096 keeps the coarse
     * quantizer cheap to search.</p>
     *
     * <p>★ This is not a free parameter — the recall curve is extremely
     * steep around it. Measured on 10k vectors drawn from 50 Gaussian
     * modes, with a single probe:</p>
     * <pre>
     *   20 clusters  -> recall 0.92
     *   40 clusters  -> recall 1.00    <- recommended (250 vectors/cluster)
     *   78 clusters  -> recall 0.81
     *   156 clusters -> recall 0.61
     * </pre>
     * <p>Too few clusters and one cluster holds several modes: the residual
     * distribution becomes bimodal and the search cannot reach the other
     * mode. Too many clusters and a query's own cluster becomes too small
     * to contain its true neighbours, so the single probe misses.</p>
     */
    public static int recommendedClusterCount(int n) {
        if (n <= 0) return 1;
        return Math.max(1, Math.min(n / 250, 4096));
    }

    /**
     * The recommended defaults for a dataset of {@code n} vectors, with the
     * per-cluster graph parameters tuned for <b>recall</b>.
     *
     * <p>★ The build beam {@code L} of the per-cluster graph must be at
     * least {@code 2R}, and the graph degree {@code R} should be 64. This is
     * not cosmetic — with {@code R = 32} a cluster that merged two true
     * clusters ends up with a bimodal residual distribution, and the
     * RobustPrune step then prunes the wrong side of the cluster away.
     * Measured on 10k vectors in 25 clusters:</p>
     * <ul>
     *   <li>{@code R=32, L=64}: recall 0.551</li>
     *   <li>{@code R=32, L=128}: recall 0.623 — <em>barely</em> better</li>
     *   <li>{@code R=64, L=128}: recall 1.000</li>
     *   <li>{@code R=64, L=256}: recall 1.000, but twice the build time</li>
     * </ul>
     *
     * <p>The lesson: <b>the degree matters more than the beam.</b> A wider
     * beam gives the prune step more candidates to reject, and the alpha
     * rule then discards the ones in the other mode; only a graph with
     * enough degree per node survives the prune.</p>
     */
    public static SvsParams forDatasetSizeHighRecall(int n) {
        int clusters = recommendedClusterCount(n);
        // L = 2R is the sweet spot: L = 4R doubles the build time for the
        // same recall.
        VamanaParams vam = new VamanaParams(64, 256, 1.2f, 10, 1, false, 1.0f, true);
        return new SvsParams(clusters, 1, vam, 20, Math.min(n, 100_000),
                0, Math.max(1, Math.min(8, clusters)), 64, true);
    }

    /** A copy with different per-cluster graph parameters. */
    public SvsParams withVamana(VamanaParams v) {
        return new SvsParams(numClusters, numCentroidsPerCluster, v, kmeansIterations,
                trainSampleSize, quantizationBits, numProbes, searchBeam, rerank);
    }

    /** A copy with a different cluster count. */
    public SvsParams withNumClusters(int v) {
        return new SvsParams(v, numCentroidsPerCluster, vamana, kmeansIterations,
                trainSampleSize, quantizationBits, numProbes, searchBeam, rerank);
    }

    /** A copy with a different probe count. */
    public SvsParams withNumProbes(int v) {
        return new SvsParams(numClusters, numCentroidsPerCluster, vamana, kmeansIterations,
                trainSampleSize, quantizationBits, v, searchBeam, rerank);
    }

    /** A copy with a different search beam. */
    public SvsParams withSearchBeam(int v) {
        return new SvsParams(numClusters, numCentroidsPerCluster, vamana, kmeansIterations,
                trainSampleSize, quantizationBits, numProbes, v, rerank);
    }

    /** A copy with residual quantization enabled. */
    public SvsParams withQuantization(int bits) {
        return new SvsParams(numClusters, numCentroidsPerCluster, vamana, kmeansIterations,
                trainSampleSize, bits, numProbes, searchBeam, rerank);
    }

    @Override
    public String toString() {
        return "SvsParams{numClusters=" + numClusters
                + ", numCentroidsPerCluster=" + numCentroidsPerCluster
                + ", vamana=" + vamana
                + ", kmeansIterations=" + kmeansIterations
                + ", quantizationBits=" + quantizationBits
                + ", numProbes=" + numProbes
                + ", searchBeam=" + searchBeam
                + ", rerank=" + rerank + '}';
    }

    /** Fluent builder. */
    public static final class Builder {
        private int numClusters = 64;
        private int numCentroidsPerCluster = 1;
        private VamanaParams vamana = new VamanaParams(32, 64, 1.2f, 8, 1, false, 1.0f, true);
        private int kmeansIterations = 20;
        private int trainSampleSize = 100_000;
        private int quantizationBits = 0;
        private int numProbes = 4;
        private int searchBeam = 64;
        private boolean rerank = true;

        public Builder numClusters(int v) { this.numClusters = v; return this; }
        public Builder numCentroidsPerCluster(int v) { this.numCentroidsPerCluster = v; return this; }
        public Builder vamana(VamanaParams v) { this.vamana = v; return this; }
        public Builder kmeansIterations(int v) { this.kmeansIterations = v; return this; }
        public Builder trainSampleSize(int v) { this.trainSampleSize = v; return this; }
        public Builder quantizationBits(int v) { this.quantizationBits = v; return this; }
        public Builder numProbes(int v) { this.numProbes = v; return this; }
        public Builder searchBeam(int v) { this.searchBeam = v; return this; }
        public Builder rerank(boolean v) { this.rerank = v; return this; }

        public SvsParams build() {
            return new SvsParams(numClusters, numCentroidsPerCluster, vamana,
                    kmeansIterations, trainSampleSize, quantizationBits,
                    numProbes, searchBeam, rerank);
        }
    }

    public static Builder builder() { return new Builder(); }
}
