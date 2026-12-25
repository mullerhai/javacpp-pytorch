import org.bytedeco.pytorch.dataframe.faiss.*;

import java.util.Arrays;
import java.util.Random;

/**
 * Stress benchmark for the vector indexes: HNSW, flat Vamana and Intel SVS.
 *
 * <p>Measures build time, search latency and recall against the exact
 * ground truth, with a warm-up and repeated runs so the numbers are
 * stable enough to compare indexes.</p>
 *
 * <pre>{@code
 * java --add-modules jdk.incubator.vector \
 *      -cp target/classes:$(cat cp.txt) samples.BenchmarkVectorIndexes 100000 200 10
 * }</pre>
 *
 * <p>The dataset is a mixture of Gaussian modes, which is the shape SVS is
 * designed for: the mode structure gives the coarse quantizer something to
 * partition on, and the query's true neighbours live in one mode.</p>
 */
public class BenchmarkVectorIndexes {

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 100_000;
        int nq = args.length > 1 ? Integer.parseInt(args[1]) : 200;
        int k = args.length > 2 ? Integer.parseInt(args[2]) : 10;
        int d = args.length > 3 ? Integer.parseInt(args[3]) : 128;
        int reps = 9;

        System.out.println("cores = " + Runtime.getRuntime().availableProcessors());
        System.out.println("common pool parallelism = "
                + java.util.concurrent.ForkJoinPool.commonPool().getParallelism());
        System.out.println("SIMD kernel available = " + VectorDistanceKernel.AVAILABLE
                + " (" + VectorDistanceKernel.LANE_COUNT + " lanes)");
        System.out.println();

        // ---- dataset: Gaussian modes ----
        Random rnd = new Random(42);
        int nModes = 50;
        float[] vecs = new float[n * d];
        float[][] centers = new float[nModes][];
        for (int c = 0; c < nModes; c++) {
            centers[c] = new float[d];
            for (int j = 0; j < d; j++) centers[c][j] = (float) rnd.nextGaussian();
        }
        for (int i = 0; i < n; i++) {
            float[] c = centers[rnd.nextInt(nModes)];
            for (int j = 0; j < d; j++) {
                vecs[i * d + j] = c[j] + (float) rnd.nextGaussian() * 0.4f;
            }
        }
        // Queries: a perturbed copy of a random vector.
        float[] queries = new float[nq * d];
        for (int i = 0; i < nq; i++) {
            int src = rnd.nextInt(n);
            System.arraycopy(vecs, src * d, queries, i * d, d);
            for (int j = 0; j < d; j++) {
                queries[i * d + j] += (float) rnd.nextGaussian() * 0.02f;
            }
        }

        // ---- exact ground truth (top-k per query) ----
        int[][] truth = new int[nq][];
        for (int q = 0; q < nq; q++) {
            float[] bd = new float[k];
            Arrays.fill(bd, Float.POSITIVE_INFINITY);
            int[] bi = new int[k];
            Arrays.fill(bi, -1);
            for (int i = 0; i < n; i++) {
                float dv = dist(queries, q * d, vecs, i * d, d);
                if (dv >= bd[k - 1]) continue;
                int p = k - 1;
                while (p > 0 && bd[p - 1] > dv) {
                    bd[p] = bd[p - 1];
                    bi[p] = bi[p - 1];
                    p--;
                }
                bd[p] = dv;
                bi[p] = i;
            }
            truth[q] = bi;
        }
        System.out.printf("n=%d  d=%d  nq=%d  k=%d  reps=%d%n%n", n, d, nq, k, reps);

        // ---- build the indexes up front, then measure them interleaved ----
        IndexHNSWFlat hnsw = new IndexHNSWFlat(d, 32);
        hnsw.hnsw.efSearch = 64;
        long t = System.nanoTime();
        hnsw.add(vecs, n);
        double hnswBuild = ms(t);

        IndexVamana vamana = new IndexVamana(d, VamanaParams.defaults());
        vamana.setSearchBeam(128);
        t = System.nanoTime();
        vamana.add(vecs, n);
        double vamanaBuild = ms(t);

        // The recommended SVS configuration for this dataset size.
        SvsParams svsParams = SvsParams.forDatasetSize(n)
                .withNumProbes(1)
                .withSearchBeam(16);
        IndexSVS svs = new IndexSVS(d, svsParams);
        t = System.nanoTime();
        svs.add(vecs, n);
        double svsBuild = ms(t);

        // ---- warm up ----
        for (int i = 0; i < 5; i++) {
            hnsw.search(queries, nq, k);
            vamana.search(queries, nq, k);
            svs.search(queries, nq, k);
        }

        // ---- measure, interleaved so that CPU state affects all equally ----
        double[] ht = new double[reps], vt = new double[reps], st = new double[reps];
        double hr = 0, vr = 0, sr = 0;
        for (int r = 0; r < reps; r++) {
            long a = System.nanoTime();
            hr = recall(hnsw.search(queries, nq, k), truth, k);
            ht[r] = ms(a);

            long b = System.nanoTime();
            vr = recall(vamana.search(queries, nq, k), truth, k);
            vt[r] = ms(b);

            long c = System.nanoTime();
            sr = recall(svs.search(queries, nq, k), truth, k);
            st[r] = ms(c);
        }
        Arrays.sort(ht);
        Arrays.sort(vt);
        Arrays.sort(st);

        System.out.printf("%-28s %10s %10s %10s %9s %11s%n",
                "index", "build(ms)", "p50(ms)", "p99(ms)", "recall", "QPS");
        System.out.println("-".repeat(84));
        report("HNSW(M=32,ef=64)", hnswBuild, ht, reps, hr, nq);
        report("Vamana(beam=128)", vamanaBuild, vt, reps, vr, nq);
        report("SVS(c=" + svsParams.numClusters + ",p=" + svsParams.numProbes
                + ",beam=" + svsParams.searchBeam + ")", svsBuild, st, reps, sr, nq);

        System.out.println();
        if (st[reps / 2] < ht[reps / 2]) {
            System.out.printf("SVS is %.2fx faster than HNSW (p50), recall %.4f vs %.4f%n",
                    ht[reps / 2] / st[reps / 2], sr, hr);
        } else {
            System.out.printf("HNSW is %.2fx faster than SVS (p50), recall %.4f vs %.4f%n",
                    st[reps / 2] / ht[reps / 2], sr, hr);
        }
    }

    private static void report(String label, double build, double[] t, int reps,
                               double rec, int nq) {
        System.out.printf("%-28s %10.0f %10.3f %10.3f %9.4f %11.0f%n",
                label, build, t[reps / 2], t[reps - 1], rec, nq / (t[reps / 2] / 1000.0));
    }

    private static double ms(long nanoStart) {
        return (System.nanoTime() - nanoStart) / 1e6;
    }

    private static double recall(SearchResult r, int[][] truth, int k) {
        int hit = 0;
        for (int q = 0; q < r.nq(); q++) {
            for (int j = 0; j < k; j++) {
                long id = r.I[q][j];
                if (id < 0) continue;
                for (int t : truth[q]) {
                    if (t == id) { hit++; break; }
                }
            }
        }
        return (double) hit / (r.nq() * k);
    }

    private static float dist(float[] a, int ab, float[] b, int bb, int d) {
        float s = 0;
        for (int j = 0; j < d; j++) {
            float x = a[ab + j] - b[bb + j];
            s += x * x;
        }
        return s;
    }
}