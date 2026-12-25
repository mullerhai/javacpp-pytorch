package org.bytedeco.pytorch.dataframe.faiss;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * Project Panama SIMD implementation backing {@link VectorDistanceKernel}.
 *
 * <p><b>★ Load discipline ★</b></p>
 *
 * <p>This class has a hard compile-time dependency on {@code jdk.incubator.vector}
 * and therefore can only be <b>linked</b> when the incubator module is resolved
 * into the runtime module graph. It is therefore never referenced directly from
 * {@link VectorDistanceKernel}; instead it is instantiated reflectively by
 * {@link VectorDistanceKernel#PanamaBridge}.</p>
 *
 * <p>Consequences:</p>
 * <ul>
 *   <li>Consumers on the <b>classpath</b> (unnamed module) can use the
 *       {@code pytorch} jar without any {@code --add-modules} flag — the
 *       {@code jdk.incubator.vector} types simply are not loaded, and the
 *       scalar {@link DistanceKernel} path is used;</li>
 *   <li>Consumers that <b>do</b> resolve the incubator module (named module
 *       with {@code requires jdk.incubator.vector}, or a launch with
 *       {@code --add-modules jdk.incubator.vector}) transparently get the
 *       SIMD path.</li>
 * </ul>
 */
final class PanamaDistanceKernel {

    /** Preferred float lane width (e.g. 8 on AVX2-256, 4 on NEON-128). */
    final int laneCount;

    PanamaDistanceKernel() {
        this.laneCount = FloatVector.SPECIES_PREFERRED.length();
    }

    // ---- squared L2 between two dense float vectors ----

    float l2(float[] a, float[] b, int dim) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        FloatVector sa = FloatVector.zero(species);
        FloatVector sb = FloatVector.zero(species);
        FloatVector sq = FloatVector.zero(species);

        int upper = species.loopBound(dim);
        int i = 0;
        for (; i < upper; i += species.length()) {
            FloatVector va = FloatVector.fromArray(species, a, i);
            FloatVector vb = FloatVector.fromArray(species, b, i);
            FloatVector d = va.sub(vb);
            sq = sq.add(d.mul(d));
            sa = sa.add(va.mul(va));
            sb = sb.add(vb.mul(vb));
        }
        if (i < dim) {
            VectorMask<Float> m = species.indexInRange(i, dim);
            FloatVector va = FloatVector.fromArray(species, a, i, m);
            FloatVector vb = FloatVector.fromArray(species, b, i, m);
            FloatVector d = va.sub(vb);
            sq = sq.add(d.mul(d), m);
            sa = sa.add(va.mul(va), m);
            sb = sb.add(vb.mul(vb), m);
        }
        float dd = sq.reduceLanes(VectorOperators.ADD);
        // ||q-b||² = ||q||² + ||b||² − 2 q·b — but we want the real L2².
        // Use the direct sq reduction (more numerically stable).
        return Math.max(0f, dd);
    }

    /** Squared L2: query vs row-major matrix row. */
    float l2Row(float[] q, float[] matrix, int rowBase, int dim) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        FloatVector acc = FloatVector.zero(species);

        int upper = species.loopBound(dim);
        int i = 0;
        for (; i < upper; i += species.length()) {
            FloatVector vq = FloatVector.fromArray(species, q, i);
            FloatVector vm = FloatVector.fromArray(species, matrix, rowBase + i);
            FloatVector d = vq.sub(vm);
            acc = acc.add(d.mul(d));
        }
        if (i < dim) {
            VectorMask<Float> m = species.indexInRange(i, dim);
            FloatVector vq = FloatVector.fromArray(species, q, i, m);
            FloatVector vm = FloatVector.fromArray(species, matrix, rowBase + i, m);
            FloatVector d = vq.sub(vm);
            acc = acc.add(d.mul(d), m);
        }
        return Math.max(0f, acc.reduceLanes(VectorOperators.ADD));
    }

    /**
     * Squared L2 with query offset into packed query matrix.
     *
     * <p>Semantics: {@code matrix[qOff + i]} compared against
     * {@code matrix[rowBase + i]} for {@code i} in {@code [0, dim)}.</p>
     */
    float l2RowOff(float[] queries, int qOff, float[] matrix, int rowBase, int dim) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        FloatVector acc = FloatVector.zero(species);

        int upper = species.loopBound(dim);
        int i = 0;
        for (; i < upper; i += species.length()) {
            FloatVector vq = FloatVector.fromArray(species, queries, qOff + i);
            FloatVector vm = FloatVector.fromArray(species, matrix, rowBase + i);
            FloatVector d = vq.sub(vm);
            acc = acc.add(d.mul(d));
        }
        if (i < dim) {
            VectorMask<Float> m = species.indexInRange(i, dim);
            FloatVector vq = FloatVector.fromArray(species, queries, qOff + i, m);
            FloatVector vm = FloatVector.fromArray(species, matrix, rowBase + i, m);
            FloatVector d = vq.sub(vm);
            acc = acc.add(d.mul(d), m);
        }
        return Math.max(0f, acc.reduceLanes(VectorOperators.ADD));
    }

    /** Inner product between two dense float vectors with explicit offsets. */
    float ipRowOff(float[] a, int aOff, float[] b, int bOff, int dim) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        FloatVector acc = FloatVector.zero(species);
        int upper = species.loopBound(dim);
        int i = 0;
        for (; i < upper; i += species.length()) {
            FloatVector va = FloatVector.fromArray(species, a, aOff + i);
            FloatVector vb = FloatVector.fromArray(species, b, bOff + i);
            acc = acc.add(va.mul(vb));
        }
        if (i < dim) {
            VectorMask<Float> m = species.indexInRange(i, dim);
            FloatVector va = FloatVector.fromArray(species, a, aOff + i, m);
            FloatVector vb = FloatVector.fromArray(species, b, bOff + i, m);
            acc = acc.add(va.mul(vb), m);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** Inner product with query offset into packed query matrix. */
    float ipRow(float[] queries, int qOff, float[] matrix, int rowBase, int dim) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        FloatVector acc = FloatVector.zero(species);

        int upper = species.loopBound(dim);
        int i = 0;
        for (; i < upper; i += species.length()) {
            FloatVector vq = FloatVector.fromArray(species, queries, qOff + i);
            FloatVector vm = FloatVector.fromArray(species, matrix, rowBase + i);
            acc = acc.add(vq.mul(vm));
        }
        if (i < dim) {
            VectorMask<Float> m = species.indexInRange(i, dim);
            FloatVector vq = FloatVector.fromArray(species, queries, qOff + i, m);
            FloatVector vm = FloatVector.fromArray(species, matrix, rowBase + i, m);
            acc = acc.add(vq.mul(vm), m);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** Squared L2 norm of one vector. */
    float sqNorm(float[] v, int off, int dim) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        FloatVector acc = FloatVector.zero(species);

        int upper = species.loopBound(dim);
        int i = 0;
        for (; i < upper; i += species.length()) {
            FloatVector va = FloatVector.fromArray(species, v, off + i);
            acc = acc.add(va.mul(va));
        }
        if (i < dim) {
            VectorMask<Float> m = species.indexInRange(i, dim);
            FloatVector va = FloatVector.fromArray(species, v, off + i, m);
            acc = acc.add(va.mul(va), m);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** In-place L2 normalize rows of row-major matrix. */
    void normalizeL2(float[] x, int n, int d) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        for (int r = 0; r < n; r++) {
            int base = r * d;
            FloatVector acc = FloatVector.zero(species);
            int upper = species.loopBound(d);
            int i = 0;
            for (; i < upper; i += species.length()) {
                FloatVector va = FloatVector.fromArray(species, x, base + i);
                acc = acc.add(va.mul(va));
            }
            float sum = acc.reduceLanes(VectorOperators.ADD);
            if (i < d) {
                VectorMask<Float> m = species.indexInRange(i, d);
                FloatVector va = FloatVector.fromArray(species, x, base + i, m);
                acc = FloatVector.zero(species).add(va.mul(va), m);
                sum += acc.reduceLanes(VectorOperators.ADD);
            }
            if (sum > 0f) {
                float inv = (float) (1.0 / Math.sqrt(sum));
                int j = 0;
                for (; j < upper; j += species.length()) {
                    FloatVector va = FloatVector.fromArray(species, x, base + j);
                    va.mul(inv).intoArray(x, base + j);
                }
                if (j < d) {
                    VectorMask<Float> m = species.indexInRange(j, d);
                    FloatVector va = FloatVector.fromArray(species, x, base + j, m);
                    va.mul(inv, m).intoArray(x, base + j, m);
                }
            }
        }
    }

    /** Copy + L2 normalize rows. */
    void normalizeL2Copy(float[] src, float[] dst, int n, int d) {
        VectorSpecies<Float> species = FloatVector.SPECIES_PREFERRED;
        for (int r = 0; r < n; r++) {
            int base = r * d;
            FloatVector acc = FloatVector.zero(species);
            int upper = species.loopBound(d);
            int i = 0;
            for (; i < upper; i += species.length()) {
                FloatVector va = FloatVector.fromArray(species, src, base + i);
                acc = acc.add(va.mul(va));
            }
            float sum = acc.reduceLanes(VectorOperators.ADD);
            if (i < d) {
                VectorMask<Float> m = species.indexInRange(i, d);
                FloatVector va = FloatVector.fromArray(species, src, base + i, m);
                acc = FloatVector.zero(species).add(va.mul(va), m);
                sum += acc.reduceLanes(VectorOperators.ADD);
            }
            float inv = sum > 0f ? (float) (1.0 / Math.sqrt(sum)) : 1f;
            int j = 0;
            for (; j < upper; j += species.length()) {
                FloatVector va = FloatVector.fromArray(species, src, base + j);
                va.mul(inv).intoArray(dst, base + j);
            }
            if (j < d) {
                VectorMask<Float> m = species.indexInRange(j, d);
                FloatVector va = FloatVector.fromArray(species, src, base + j, m);
                va.mul(inv, m).intoArray(dst, base + j, m);
            }
        }
    }
}
