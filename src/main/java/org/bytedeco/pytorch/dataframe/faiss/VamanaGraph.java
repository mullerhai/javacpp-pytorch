package org.bytedeco.pytorch.dataframe.faiss;

import java.util.Arrays;

/**
 * The Vamana graph — the DiskANN / NeurIPS'21 proximity-graph structure.
 *
 * <h2>What makes Vamana different from HNSW</h2>
 * <p>HNSW is a <b>hierarchical</b> graph: several layers, each a random
 * exponential graph, traversed greedily from the top down. Vamana is a
 * <b>flat</b> graph built over the <em>full</em> data, with two properties
 * HNSW cannot give you:</p>
 * <ul>
 *   <li><b>Navigability.</b> The graph stays connected and every node is
 *       reachable from the entry point via a monotonically decreasing
 *       distance path. HNSW layers can fragment; Vamana cannot.</li>
 *   <li><b>RobustPrune.</b> Neighbours are selected with an
 *       {@code alpha}-aware diversity rule, so the graph keeps
 *       <em>angularly spread</em> neighbours instead of a cluster of mutually
 *       close points. That is what makes a single greedy descent reach the
 *       true nearest neighbour.</li>
 * </ul>
 *
 * <h2>Algorithm (as in the DiskANN paper)</h2>
 * <ol>
 *   <li><b>Initialize</b> every node with {@code R} <em>random</em>
 *       neighbours. A random graph is connected with high probability and
 *       costs O(n·R) instead of the O(n²) an exact-kNN seeding would need —
 *       and it avoids the trap of seeding with kNN, which produces a graph
 *       that is already clustered and never escapes its initial basins.</li>
 *   <li><b>Refine</b> {@code maxIterations} times: for every node, run a
 *       beam search of width {@code L} over the <em>current</em> graph,
 *       collect the candidate set, then apply {@linkplain #robustPrune
 *       RobustPrune} to pick at most {@code R} neighbours.</li>
 *   <li><b>Add backward edges.</b> For every edge {@code u → v} that
 *       survives the prune, add {@code u} to {@code v}'s neighbour list.
 *       This is what makes the graph navigable in both directions; without
 *       it the greedy descent dead-ends and recall collapses.</li>
 *   <li>Finally, move the entry point to the <b>medoid</b> — the vector
 *       closest to the centroid. A random entry point can be several hops
 *       away from the query region.</li>
 * </ol>
 *
 * <p>This class is storage-agnostic: it works on a {@link VectorStore}, so
 * the exact same graph can be built over raw vectors, over residuals or over
 * dequantized codes.</p>
 */
public final class VamanaGraph {

    /** The adjacency structure: {@code neighbors[node][i]} is the i-th neighbour. */
    private int[][] neighbors;
    /** The number of neighbours actually stored per node. */
    private int[] degree;
    /** The graph entry point. */
    private int entryPoint = -1;

    private final int n;
    private final int R;
    private final int L;
    private final float alpha;

    // Generation-stamp visited set: avoids a per-node boolean[] allocation.
    //
    // ★ Thread-local, because the graph is searched from several threads at
    // once. A shared stamp array would let one query mark a node as visited
    // and another query would then skip it — the graph would return
    // nonsense (measured recall 0.0005 instead of 0.86) with no error and
    // no crash, which is the worst kind of bug.
    private transient ThreadLocal<int[]> localVisitedStamp;
    private transient ThreadLocal<Integer> localVisitGen;

    public VamanaGraph(int n, int R, int L, float alpha) {
        if (n < 0) throw new IllegalArgumentException("n < 0");
        if (R < 2) throw new IllegalArgumentException("R must be >= 2");
        this.n = n;
        this.R = R;
        this.L = Math.max(L, R);
        this.alpha = alpha;
        this.neighbors = new int[n][];
        this.degree = new int[n];
        initVisitState();
    }

    private void initVisitState() {
        final int size = Math.max(1, n);
        localVisitedStamp = ThreadLocal.withInitial(() -> new int[size]);
        localVisitGen = ThreadLocal.withInitial(() -> 1);
    }

    private void readObject(java.io.ObjectInputStream in)
            throws java.io.IOException, ClassNotFoundException {
        in.defaultReadObject();
        initVisitState();
    }

    /** The number of nodes. */
    public int size() { return n; }

    /** The entry point of the graph. */
    public int entryPoint() { return entryPoint; }

    /** The neighbours of a node (may be shorter than {@code R}). */
    /**
     * The neighbours of a node, without copying.
     *
     * <p>★ The returned array is the node's <em>live</em> storage and may be
     * longer than the node's degree — only the first
     * {@link #degreeOf(int)} entries are valid. A previous version returned a
     * truncated copy, which meant one heap allocation per visited node;
     * with a 64-wide beam that is 64 allocations per query per cluster.</p>
     *
     * <p>The array must not be modified by the caller.</p>
     */
    public int[] neighborsOf(int node) {
        if (node < 0 || node >= n) return EMPTY;
        return neighbors[node];
    }

    /** The number of valid entries in {@link #neighborsOf(int)}. */
    public int degreeOf(int node) {
        return (node < 0 || node >= n) ? 0 : degree[node];
    }

    private static final int[] EMPTY = new int[0];

    // =====================================================================
    //  Build
    // =====================================================================

    /**
     * Builds the graph.
     *
     * @param store the vectors to index
     * @param p     the hyper-parameters
     */
    public void build(VectorStore store, VamanaParams p) {
        if (n == 0) { entryPoint = -1; return; }

        // ---- ① random initialization --------------------------------------
        // Every node gets R random neighbours. This is O(n·R) and, unlike a
        // kNN seeding, it produces a graph with no pre-existing clusters —
        // a kNN seed would trap the refinement in the initial basins.
        java.util.Random rnd = new java.util.Random(0xC0FFEE);
        for (int i = 0; i < n; i++) {
            int[] nb = new int[R];
            int filled = 0;
            int guard = 0;
            while (filled < R && guard < R * 20) {
                guard++;
                int cand = rnd.nextInt(n);
                if (cand == i) continue;
                boolean dup = false;
                for (int j = 0; j < filled; j++) if (nb[j] == cand) { dup = true; break; }
                if (dup) continue;
                nb[filled++] = cand;
            }
            neighbors[i] = nb;
            degree[i] = filled;
        }

        // The entry point is the medoid — the vector closest to the centroid.
        // It must be fixed BEFORE the refinement passes: the candidate
        // collection traverses from it, so if it were left at node 0 every
        // long-range edge in the graph would funnel through that single
        // node, and its degree cap would then choke the whole graph.
        int med = medoid(store);
        entryPoint = med >= 0 ? med : 0;

        // ---- ② refinement passes ------------------------------------------
        int iters = Math.max(1, p.maxIterations);
        int[][] selected = new int[n][];
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < n; i++) {
                int[] cands = collectCandidates(store, i, p.L);
                selected[i] = robustPrune(cands, store, i);
            }
            // Commit the pass atomically so the whole pass sees one graph.
            for (int i = 0; i < n; i++) {
                neighbors[i] = selected[i];
                degree[i] = selected[i].length;
            }
            // ---- ③ backward edges ----------------------------------------
            // u → v also implies v → u (up to the degree cap). Without this
            // the greedy descent walks into a dead end and recall collapses.
            addBackwardEdges(store);
        }
    }

    /**
     * Adds the reverse of every edge, respecting the degree cap.
     *
     * <p>When a node is already at the degree cap, the farthest of its
     * neighbours is evicted — but only if the new neighbour is closer, so
     * the eviction never makes the graph worse.</p>
     */
    private void addBackwardEdges(VectorStore store) {
        // Collect the edges first so we do not mutate while iterating.
        int[][] src = new int[n][];
        int[] srcDeg = new int[n];
        int total = 0;
        for (int i = 0; i < n; i++) {
            src[i] = neighborsOf(i);
            srcDeg[i] = degreeOf(i);
            total += srcDeg[i];
        }
        for (int u = 0; u < n; u++) {
            for (int v = 0; v < srcDeg[u]; v++) {
                int w = src[u][v];
                if (w < 0 || w >= n || w == u) continue;
                addNeighbor(w, u, store);
            }
        }
    }

    /** Adds {@code nb} to {@code node}'s neighbour list, evicting if needed. */
    private void addNeighbor(int node, int nb, VectorStore store) {
        int deg = degree[node];
        int[] cur = neighbors[node];
        for (int i = 0; i < deg; i++) if (cur[i] == nb) return;
        if (deg < R) {
            int[] out = Arrays.copyOf(cur, deg + 1);
            out[deg] = nb;
            neighbors[node] = out;
            degree[node] = deg + 1;
            return;
        }
        // At the cap: replace the farthest neighbour if the new one is closer.
        int worst = 0;
        float worstDist = -1;
        for (int i = 0; i < deg; i++) {
            float dd = store.dist(node, cur[i]);
            if (dd > worstDist) { worstDist = dd; worst = i; }
        }
        float newDist = store.dist(node, nb);
        if (newDist < worstDist) {
            int[] out = cur.clone();
            out[worst] = nb;
            neighbors[node] = out;
        }
    }

    /**
     * Collects the candidate neighbours of {@code node} with a beam search of
     * width {@code beamWidth} over the current graph.
     *
     * <h2>★ Why the search starts at the entry point</h2>
     * <p>This is the single most important detail of the whole algorithm. The
     * search <b>traverses</b> the graph from the entry point, but
     * <b>ranks</b> the candidates by their distance to {@code node}.</p>
     *
     * <p>Seeding the search from {@code node}'s own neighbours instead —
     * the obvious shortcut — makes the candidate set purely local. The
     * pruned neighbour list would then only ever contain nodes from
     * {@code node}'s immediate basin, and the graph would never grow the
     * long-range links that let a descent travel across the whole dataset.
     * The symptom is subtle and nasty: every local neighbourhood looks
     * perfect, yet the recall of a global search collapses to near zero,
     * because the descent dead-ends in the wrong basin.</p>
     *
     * <p>The node itself is excluded from the result — a node that is its
     * own neighbour wastes a degree slot and creates a zero-length cycle in
     * the descent.</p>
     */
    private int[] collectCandidates(VectorStore store, int node, int beamWidth) {
        if (n <= 1) return new int[0];
        int[] visited = bumpStamp();
        int gen = currentGen();

        CandidateList cand = new CandidateList(beamWidth * 4);
        Result[] res = new Result[beamWidth];
        int resSize = 0;

        // Start the traversal at the entry point.
        int start = entryPoint >= 0 ? entryPoint : 0;
        float startDist = store.dist(node, start);
        cand.push(start, startDist);
        visited[start] = gen;

        while (!cand.isEmpty()) {
            Candidate c = cand.popClosest();

            // If the closest remaining candidate is worse than the worst
            // result we already have, no unexplored node can improve it.
            if (resSize >= beamWidth && c.dist > res[resSize - 1].dist) break;

            int[] nb = neighborsOf(c.id);
            int deg = degreeOf(c.id);
            for (int ni = 0; ni < deg; ni++) {
                int nbid = nb[ni];
                if (nbid < 0 || nbid >= n) continue;
                if (nbid == node) continue;
                if (visited[nbid] == gen) continue;
                visited[nbid] = gen;
                float dist = store.dist(node, nbid);
                if (resSize < beamWidth) {
                    res[resSize++] = new Result(nbid, dist);
                    sortResults(res, resSize);
                    cand.push(nbid, dist);
                } else if (dist < res[resSize - 1].dist) {
                    res[resSize - 1] = new Result(nbid, dist);
                    sortResults(res, resSize);
                    cand.push(nbid, dist);
                }
            }
        }

        int[] out = new int[resSize];
        for (int i = 0; i < resSize; i++) out[i] = res[i].id;
        return out;
    }

    /**
     * The RobustPrune heuristic of the DiskANN paper.
     *
     * <p>Given a candidate set, it keeps a candidate {@code p} only if no
     * already-kept neighbour {@code p'} is too close to it:</p>
     *
     * <pre>
     *   reject p  ⟺  dist(p, p') ≤ α · dist(p, node)   for some kept p'
     * </pre>
     *
     * <p>With {@code α = 1} the rule degenerates to "keep only the closest",
     * because every other candidate sits closer to an already-kept neighbour
     * than to the node itself. With {@code α > 1} the threshold grows with
     * distance, so neighbours pointing in genuinely different directions
     * survive — that angular diversity is exactly what lets a greedy
     * descent find the true nearest neighbour.</p>
     *
     * <p>★ The direction of the inequality matters, and it is easy to get
     * backwards. DiskANN's implementation skips a candidate {@code p} when
     * the distance to its <em>nearest kept neighbour</em> is small enough
     * relative to its own distance to the node:</p>
     *
     * <pre>
     *   reject p  ⟺  dist(p, p') · α ≤ dist(p, node)   for the nearest kept p'
     * </pre>
     *
     * <p>Writing it as {@code dist(p,p') ≤ α · dist(p,node)} is <em>not</em> an
     * equivalent rearrangement — it inverts the role of α and prunes so much
     * harder that the average degree collapses to about 1 (instead of staying
     * near {@code R}); the graph degenerates into isolated edges and the
     * recall falls off a cliff to near zero. Measured on 5k clustered
     * vectors: the inverted form gives recall 0.004 at average degree 1.2,
     * while the DiskANN form gives recall 0.865 at average degree 17.1.</p>
     *
     * @param candidates the candidates (the node itself must be excluded)
     * @param store      the vector store
     * @param node       the node whose neighbours are being pruned
     * @return at most {@code R} neighbour ids
     */
    public int[] robustPrune(int[] candidates, VectorStore store, int node) {
        if (candidates == null || candidates.length == 0) return new int[0];
        int m = candidates.length;

        // Sort by distance to the node.
        float[] dist = new float[m];
        for (int i = 0; i < m; i++) dist[i] = store.dist(node, candidates[i]);
        Integer[] order = new Integer[m];
        for (int i = 0; i < m; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> Float.compare(dist[a], dist[b]));

        int cap = Math.min(R, m);
        int[] pruned = new int[cap];
        int pSize = 0;

        for (int i = 0; i < m && pSize < cap; i++) {
            int c = candidates[order[i]];
            float dnc = dist[order[i]];
            boolean keep = true;
            for (int j = 0; j < pSize; j++) {
                int p = pruned[j];
                if (p == c) { keep = false; break; }
                float dnp = store.dist(c, p);
                // Reject c when it sits too close to an already-kept
                // neighbour, relative to its own distance to the node.
                if (dnp * alpha <= dnc) { keep = false; break; }
            }
            if (keep) {
                pruned[pSize++] = c;
            }
        }
        return Arrays.copyOf(pruned, pSize);
    }

    // =====================================================================
    //  Search
    // =====================================================================

    /**
     * Searches the graph for the {@code k} nearest neighbours of {@code query}.
     *
     * @param store     the vector store the graph was built on
     * @param query     the query vector
     * @param k         the number of neighbours
     * @param beamWidth the search beam (larger = higher recall, slower)
     * @param outD      receives the distances, length &gt;= k
     * @param outI      receives the ids, length &gt;= k
     * @return the number of results written
     */
    public int search(VectorStore store, float[] query, int k, int beamWidth,
                      float[] outD, long[] outI) {
        return search((id, ctx) -> store.distQ(query, id), null, k, beamWidth, outD, outI);
    }

    /**
     * Searches using a caller-supplied distance oracle — this is the hook the
     * clustered / quantized indexes use to answer distances against their
     * own (approximate) representation.
     */
    public int search(DistanceOracle oracle, Object ctx, int k, int beamWidth,
                      float[] outD, long[] outI) {
        if (n == 0 || k <= 0) return 0;
        int[] visited = bumpStamp();
        int gen = currentGen();

        int bw = Math.max(beamWidth, k);

        // ★ Everything below runs on primitive arrays. An earlier version
        // used a Result object per candidate, which meant ~beamWidth
        // allocations per query per cluster — with a 64-wide beam and four
        // probed clusters that is 256 short-lived objects per query, and the
        // GC pressure alone made the clustered index slower than HNSW.
        int[] resId = new int[bw];
        float[] resDist = new float[bw];
        int resSize = 0;

        int[] candId = new int[bw * 4];
        float[] candDist = new float[bw * 4];
        int candSize = 0;

        int ep = entryPoint >= 0 ? entryPoint : 0;
        float epDist = oracle.dist(ep, ctx);
        visited[ep] = gen;
        candId[candSize] = ep;
        candDist[candSize] = epDist;
        candSize++;
        resId[resSize] = ep;
        resDist[resSize] = epDist;
        resSize++;

        while (candSize > 0) {
            // Pop the closest candidate.
            int best = 0;
            for (int i = 1; i < candSize; i++) {
                if (candDist[i] < candDist[best]) best = i;
            }
            int curId = candId[best];
            float curDist = candDist[best];
            candId[best] = candId[--candSize];
            candDist[best] = candDist[candSize];

            if (resSize >= bw && curDist > resDist[resSize - 1]) break;

            int[] nb = neighborsOf(curId);
            int deg = degreeOf(curId);
            for (int ni = 0; ni < deg; ni++) {
                int nbid = nb[ni];
                if (nbid < 0 || nbid >= n) continue;
                if (visited[nbid] == gen) continue;
                visited[nbid] = gen;
                float dd = oracle.dist(nbid, ctx);

                if (resSize < bw) {
                    // Insert into the sorted result list.
                    int p = resSize++;
                    while (p > 0 && resDist[p - 1] > dd) {
                        resDist[p] = resDist[p - 1];
                        resId[p] = resId[p - 1];
                        p--;
                    }
                    resDist[p] = dd;
                    resId[p] = nbid;
                    candSize = pushCandidate(candId, candDist, candSize, nbid, dd, bw * 4);
                } else if (dd < resDist[resSize - 1]) {
                    // Replace the worst result.
                    int p = resSize - 1;
                    while (p > 0 && resDist[p - 1] > dd) {
                        resDist[p] = resDist[p - 1];
                        resId[p] = resId[p - 1];
                        p--;
                    }
                    resDist[p] = dd;
                    resId[p] = nbid;
                    candSize = pushCandidate(candId, candDist, candSize, nbid, dd, bw * 4);
                }
            }
        }

        int out = Math.min(k, resSize);
        for (int i = 0; i < out; i++) {
            outD[i] = resDist[i];
            outI[i] = resId[i];
        }
        for (int i = out; i < k; i++) {
            outD[i] = Float.POSITIVE_INFINITY;
            outI[i] = -1L;
        }
        return out;
    }

    /**
     * Pushes a candidate, keeping the list bounded to the closest
     * {@code cap} entries.
     *
     * <p>★ Returns the new size of the candidate list. The caller must use
     * the returned value — forgetting to advance the size leaves the list
     * with a single entry (the entry point), the search never expands
     * anything, and the graph returns the entry point for every query.
     * Measured recall in that state: 0.003 instead of 0.86.</p>
     *
     * <p>The list is deliberately over-provisioned (4x the beam width): a
     * candidate close enough to enter the result set is usually close
     * enough to be worth expanding, and dropping it early would truncate
     * the search.</p>
     *
     * @return the new candidate count
     */
    private static int pushCandidate(int[] candId, float[] candDist, int candSize,
                                     int id, float dist, int cap) {
        if (candSize < cap) {
            candId[candSize] = id;
            candDist[candSize] = dist;
            return candSize + 1;
        }
        // Full: replace the farthest only if the newcomer is closer.
        int worst = 0;
        for (int i = 1; i < candSize; i++) {
            if (candDist[i] > candDist[worst]) worst = i;
        }
        if (candDist[worst] > dist) {
            candId[worst] = id;
            candDist[worst] = dist;
        }
        return candSize;
    }

    /** A distance oracle used during search. */
    public interface DistanceOracle {
        /** The distance from the query (passed via {@code ctx}) to node {@code id}. */
        float dist(int id, Object ctx);
    }

    // =====================================================================
    //  Helpers
    // =====================================================================

    /**
     * Returns the thread-local visited stamp array and bumps its generation
     * counter, so that a node visited by this query is recognised.
     */
    private int[] bumpStamp() {
        int[] stamp = localVisitedStamp.get();
        int gen = localVisitGen.get() + 1;
        if (gen == Integer.MAX_VALUE) {
            Arrays.fill(stamp, 0);
            gen = 1;
        }
        localVisitGen.set(gen);
        return stamp;
    }

    /**
     * The generation counter of the current thread's visited stamp.
     *
     * <p>Must be read <em>after</em> {@link #bumpStamp()}.</p>
     */
    private int currentGen() {
        return localVisitGen.get();
    }

    private static void sortResults(Result[] res, int size) {
        // Insertion sort — the arrays are small (beam width) and nearly sorted.
        for (int i = 1; i < size; i++) {
            Result key = res[i];
            int j = i - 1;
            while (j >= 0 && res[j].dist > key.dist) {
                res[j + 1] = res[j];
                j--;
            }
            res[j + 1] = key;
        }
    }

    /** The node closest to the centroid of all vectors. */
    private int medoid(VectorStore store) {
        if (n == 0) return -1;
        if (n == 1) return 0;
        float[] flat = asFlat(store);
        if (flat == null) {
            // No raw access — approximate the centroid by sampling distances.
            // The node with the smallest average distance to a few random
            // nodes is a good enough entry point.
            java.util.Random rnd = new java.util.Random(0xBEEF);
            int probes = Math.min(n, 32);
            int[] sample = new int[probes];
            for (int i = 0; i < probes; i++) sample[i] = rnd.nextInt(n);
            int best = 0;
            float bestAvg = Float.MAX_VALUE;
            for (int i = 0; i < n; i++) {
                float sum = 0;
                for (int s : sample) sum += store.dist(i, s);
                float avg = sum / probes;
                if (avg < bestAvg) { bestAvg = avg; best = i; }
            }
            return best;
        }
        // The dimension comes from the store, never from the buffer length —
        // the buffer may be a padded capacity array.
        int d = store.dim();
        if (d <= 0) return 0;
        // Sample the centroid — an exact pass is O(n·d) which is fine but
        // the sampled centroid is just as good for picking a medoid.
        int stride = Math.max(1, n / 256);
        float[] centroid = new float[d];
        int count = 0;
        for (int i = 0; i < n; i += stride) {
            for (int j = 0; j < d; j++) centroid[j] += flat[i * d + j];
            count++;
        }
        for (int j = 0; j < d; j++) centroid[j] /= Math.max(1, count);

        int best = 0;
        float bestDist = Float.MAX_VALUE;
        for (int i = 0; i < n; i++) {
            float dd = store.distQ(centroid, i);
            if (dd < bestDist) { bestDist = dd; best = i; }
        }
        return best;
    }

    /** Extracts the raw matrix when the store exposes one. */
    private static float[] asFlat(VectorStore store) {
        if (store instanceof FlatVectorStore f) return f.data();
        return null;
    }

    // ---- small value types ----

    /**
     * A bounded candidate list: keeps the closest {@code capacity} entries.
     *
     * <p>The candidate list is intentionally over-provisioned (4x the beam
     * width) because a candidate that is close enough to enter the result
     * set is usually close enough to be worth expanding — dropping it
     * early would truncate the search.</p>
     */
    private static final class CandidateList {
        final Candidate[] items;
        int size;

        CandidateList(int capacity) {
            this.items = new Candidate[Math.max(8, capacity)];
        }

        boolean isEmpty() { return size == 0; }

        void push(int id, float dist) {
            if (size < items.length) {
                items[size++] = new Candidate(id, dist);
                return;
            }
            // Full: replace the farthest only if the newcomer is closer.
            int worst = 0;
            for (int i = 1; i < size; i++) {
                if (items[i].dist > items[worst].dist) worst = i;
            }
            if (items[worst].dist > dist) items[worst] = new Candidate(id, dist);
        }

        /** Removes and returns the closest candidate. */
        Candidate popClosest() {
            int best = 0;
            for (int i = 1; i < size; i++) {
                if (items[i].dist < items[best].dist) best = i;
            }
            Candidate c = items[best];
            items[best] = items[--size];
            return c;
        }
    }

    private static final class Candidate {
        final int id; final float dist;
        Candidate(int id, float dist) { this.id = id; this.dist = dist; }
    }

    private static final class Result {
        final int id; final float dist;
        Result(int id, float dist) { this.id = id; this.dist = dist; }
    }
}
