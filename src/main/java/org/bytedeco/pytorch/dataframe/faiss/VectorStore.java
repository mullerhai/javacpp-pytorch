package org.bytedeco.pytorch.dataframe.faiss;

/**
 * A read-only view over the vectors an index is built on.
 *
 * <p>Introduced so that the graph machinery ({@link VamanaGraph}) can be reused
 * by indexes that do <em>not</em> keep the raw vectors around — a clustered
 * index stores residuals, a quantized index stores codes. The graph only ever
 * asks "how far apart are these two?" and never assumes a layout.</p>
 */
public interface VectorStore {

    /** The number of stored vectors. */
    int size();

    /**
     * The dimension of the vectors.
     *
     * <p>Callers that hold a padded buffer must not derive the dimension
     * from the buffer length — they must ask the store.</p>
     */
    int dim();

    /**
     * The distance between two stored vectors.
     *
     * <p>Used while building the graph. Implementations may be approximate
     * (a quantized store reconstructs before measuring) — the graph tolerates
     * that, the final re-ranking does not.</p>
     */
    float dist(int a, int b);

    /**
     * The distance between an arbitrary query vector and a stored vector.
     *
     * <p>Used while searching. A quantized store typically answers this
     * asymmetrically (lookup tables against the query), which is both faster
     * and more accurate than the symmetric path.</p>
     */
    float distQ(float[] query, int a);
}
