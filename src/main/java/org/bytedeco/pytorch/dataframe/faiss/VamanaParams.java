package org.bytedeco.pytorch.dataframe.faiss;

import java.io.Serializable;

/**
 * Hyper-parameters of the Vamana / DiskANN graph — mirrors DiskANN's
 * {@code parameters.h} and the Intel SVS defaults.
 *
 * <pre>{@code
 * VamanaParams p = new VamanaParams.Builder()
 *         .R(64)          // max graph degree
 *         .L(128)         // build-time beam width
 *         .alpha(1.2f)    // RobustPrune aggressiveness
 *         .maxIterations(12)
 *         .build();
 * }</pre>
 *
 * <h2>Why these defaults</h2>
 * <ul>
 *   <li>{@code R = 64} — DiskANN's default. The graph degree directly bounds
 *       the recall/latency trade-off; 32 is faster, 64+ buys recall on
 *       high-dimensional data.</li>
 *   <li>{@code L = 128} — the build beam. Roughly {@code 2R}, which is what
 *       the DiskANN paper uses; too small and the RobustPrune step has too
 *       few candidates to choose from.</li>
 *   <li>{@code alpha = 1.2} — the RobustPrune diversity exponent. Values
 *       below 1.0 make the graph greedier (higher recall, worse navigation);
 *       values above 1.2 prune aggressively and can disconnect the graph.</li>
 * </ul>
 */
public final class VamanaParams implements Serializable {
    private static final long serialVersionUID = 1L;

    /** Maximum graph degree (out-degree cap of every node). */
    public final int R;
    /** Build-time beam width (candidate list size). */
    public final int L;
    /** RobustPrune diversity exponent. */
    public final float alpha;
    /** Number of Vamana refinement passes over the whole graph. */
    public final int maxIterations;
    /** Number of random probes used to pick the graph entry point. */
    public final int numEntryPoints;
    /** When true, the build runs the RobustPrune pass on a random sample first. */
    public final boolean sampleDuringBuild;
    /** Fraction of the data used for the sampling pass, in [0, 1]. */
    public final float sampleRate;
    /** Whether to keep the raw vectors in memory (needed for re-ranking). */
    public final boolean keepVectors;

    public VamanaParams(int R, int L, float alpha, int maxIterations,
                        int numEntryPoints, boolean sampleDuringBuild,
                        float sampleRate, boolean keepVectors) {
        if (R < 2) throw new IllegalArgumentException("R must be >= 2");
        if (L < R) throw new IllegalArgumentException("L must be >= R");
        if (!(alpha > 0f)) throw new IllegalArgumentException("alpha must be > 0");
        if (maxIterations < 1) throw new IllegalArgumentException("maxIterations must be >= 1");
        this.R = R;
        this.L = L;
        this.alpha = alpha;
        this.maxIterations = maxIterations;
        this.numEntryPoints = Math.max(1, numEntryPoints);
        this.sampleDuringBuild = sampleDuringBuild;
        this.sampleRate = sampleRate <= 0f || sampleRate > 1f ? 1.0f : sampleRate;
        this.keepVectors = keepVectors;
    }

    /** The DiskANN defaults: R=64, L=128, alpha=1.2, 12 iterations. */
    public static VamanaParams defaults() {
        return new VamanaParams(64, 128, 1.2f, 12, 1, false, 1.0f, true);
    }

    /** A faster, lower-recall preset (R=32, L=64). */
    public static VamanaParams fast() {
        return new VamanaParams(32, 64, 1.2f, 8, 1, false, 1.0f, true);
    }

    /** A high-recall preset (R=128, L=256). */
    public static VamanaParams highRecall() {
        return new VamanaParams(128, 256, 1.1f, 16, 1, false, 1.0f, true);
    }

    /** A copy with a different degree cap. */
    public VamanaParams withR(int r) {
        return new VamanaParams(r, Math.max(L, r), alpha, maxIterations,
                numEntryPoints, sampleDuringBuild, sampleRate, keepVectors);
    }

    /** A copy with a different build beam. */
    public VamanaParams withL(int l) {
        return new VamanaParams(R, l, alpha, maxIterations,
                numEntryPoints, sampleDuringBuild, sampleRate, keepVectors);
    }

    /** A copy with a different RobustPrune exponent. */
    public VamanaParams withAlpha(float a) {
        return new VamanaParams(R, L, a, maxIterations,
                numEntryPoints, sampleDuringBuild, sampleRate, keepVectors);
    }

    @Override
    public String toString() {
        return "VamanaParams{R=" + R + ", L=" + L + ", alpha=" + alpha
                + ", maxIterations=" + maxIterations
                + ", numEntryPoints=" + numEntryPoints
                + ", sampleDuringBuild=" + sampleDuringBuild
                + ", sampleRate=" + sampleRate
                + ", keepVectors=" + keepVectors + '}';
    }

    /** Fluent builder. */
    public static final class Builder {
        private int R = 64;
        private int L = 128;
        private float alpha = 1.2f;
        private int maxIterations = 12;
        private int numEntryPoints = 1;
        private boolean sampleDuringBuild = false;
        private float sampleRate = 1.0f;
        private boolean keepVectors = true;

        public Builder R(int v) { this.R = v; return this; }
        public Builder L(int v) { this.L = v; return this; }
        public Builder alpha(float v) { this.alpha = v; return this; }
        public Builder maxIterations(int v) { this.maxIterations = v; return this; }
        public Builder numEntryPoints(int v) { this.numEntryPoints = v; return this; }
        public Builder sampleDuringBuild(boolean v) { this.sampleDuringBuild = v; return this; }
        public Builder sampleRate(float v) { this.sampleRate = v; return this; }
        public Builder keepVectors(boolean v) { this.keepVectors = v; return this; }

        public VamanaParams build() {
            return new VamanaParams(R, L, alpha, maxIterations, numEntryPoints,
                    sampleDuringBuild, sampleRate, keepVectors);
        }
    }

    public static Builder builder() { return new Builder(); }
}
