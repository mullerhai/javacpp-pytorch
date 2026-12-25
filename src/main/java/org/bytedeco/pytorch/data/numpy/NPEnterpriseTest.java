package org.bytedeco.pytorch.data.numpy;

/**
 * Enterprise-grade self-test suite for the enhanced {@code data.numpy} module.
 *
 * <p>Run with:</p>
 * <pre>
 *   mvn -q exec:java -Dexec.mainClass=org.bytedeco.pytorch.data.numpy.NPEnterpriseTest
 * </pre>
 *
 * <p>The suite covers every newly added module and validates behaviour against
 * the reference semantics of NumPy 2.x, with an emphasis on the
 * embodied-AI and reinforcement-learning use cases.</p>
 */
public final class NPEnterpriseTest {
    private NPEnterpriseTest() {}

    private static int passed = 0;
    private static int failed = 0;
    private static String section = "";

    public static void main(String[] args) {
        System.out.println("======================================================================");
        System.out.println("  NumPy Enterprise Test Suite  (NumPy 2.x semantics)");
        System.out.println("======================================================================");

        testDTypePromotion();
        testIndexing();
        testEinsum();
        testInPlaceOps();
        testStats();
        testRandomGen();
        testNumeric();
        testRL();
        testGeometry();

        System.out.println();
        System.out.println("======================================================================");
        System.out.printf("  Result: %d passed, %d failed%n", passed, failed);
        System.out.println("======================================================================");
        if (failed > 0) {
            System.exit(1);
        }
    }

    // ==================================================================
    // harness
    // ==================================================================

    private static void section(String name) {
        section = name;
        System.out.println();
        System.out.println("-- " + name + " " + "-".repeat(Math.max(0, 62 - name.length())));
    }

    private static void check(String name, boolean cond) {
        if (cond) { passed++; System.out.println("  [PASS] " + name); }
        else { failed++; System.out.println("  [FAIL] " + name + "   (" + section + ")"); }
    }

    private static void checkClose(String name, double actual, double expected, double tol) {
        boolean ok = Math.abs(actual - expected) <= tol;
        if (ok) { passed++; System.out.println("  [PASS] " + name); }
        else {
            failed++;
            System.out.printf("  [FAIL] %s  actual=%.10g expected=%.10g (%s)%n", name, actual, expected, section);
        }
    }

    private static void checkArrayClose(String name, double[] actual, double[] expected, double tol) {
        if (actual.length != expected.length) {
            failed++;
            System.out.printf("  [FAIL] %s  size %d != %d (%s)%n", name, actual.length, expected.length, section);
            return;
        }
        double maxErr = 0;
        for (int i = 0; i < expected.length; i++) {
            maxErr = Math.max(maxErr, Math.abs(actual[i] - expected[i]));
        }
        if (maxErr <= tol) { passed++; System.out.println("  [PASS] " + name); }
        else {
            failed++;
            System.out.printf("  [FAIL] %s  maxErr=%.10g (%s)%n", name, maxErr, section);
        }
    }

    private static void checkArrayClose(String name, NDArray actual, double[] expected, double tol) {
        if (actual.size != expected.length) {
            failed++;
            System.out.printf("  [FAIL] %s  size %d != %d (%s)%n", name, actual.size, expected.length, section);
            return;
        }
        double maxErr = 0;
        for (int i = 0; i < expected.length; i++) {
            maxErr = Math.max(maxErr, Math.abs(actual.getDouble(i) - expected[i]));
        }
        if (maxErr <= tol) { passed++; System.out.println("  [PASS] " + name); }
        else {
            failed++;
            System.out.printf("  [FAIL] %s  maxErr=%.10g (%s)%n", name, maxErr, section);
        }
    }

    // ==================================================================
    // 1. dtype promotion (NEP 50)
    // ==================================================================

    private static void testDTypePromotion() {
        section("DType promotion (NEP 50)");

        check("int32 + float32 -> float32",
                NPDType.resultType(DType.INT32, DType.FLOAT32) == DType.FLOAT32);
        check("int64 + float32 -> float64",
                NPDType.resultType(DType.INT64, DType.FLOAT32) == DType.FLOAT64);
        check("int32 + int64 -> int64",
                NPDType.resultType(DType.INT32, DType.INT64) == DType.INT64);
        check("float32 + float64 -> float64",
                NPDType.resultType(DType.FLOAT32, DType.FLOAT64) == DType.FLOAT64);
        check("float64 + complex64 -> complex128",
                NPDType.resultType(DType.FLOAT64, DType.COMPLEX64) == DType.COMPLEX128);
        check("bool + int8 -> int8",
                NPDType.resultType(DType.BOOL, DType.INT8) == DType.INT8);
        check("float16 + int64 -> float64",
                NPDType.resultType(DType.FLOAT16, DType.INT64) == DType.FLOAT64);

        check("canCast(int32, float64) == true", NPDType.canCast(DType.INT32, DType.FLOAT64));
        check("canCast(complex128, float64) == false", !NPDType.canCast(DType.COMPLEX128, DType.FLOAT64));

        // NumPy 2.x weak scalar promotion: a Python float does not upcast float32.
        check("resultTypeScalar(float32, python float) == float32",
                NPDType.resultTypeScalar(DType.FLOAT32, true, false, false) == DType.FLOAT32);
        check("resultTypeScalar(float64, python float) == float64",
                NPDType.resultTypeScalar(DType.FLOAT64, true, false, false) == DType.FLOAT64);
        check("resultTypeScalar(int8, python int) == int16",
                NPDType.resultTypeScalar(DType.INT8, false, true, false) == DType.INT16);
        check("resultTypeScalar(float32, python bool) == float32",
                NPDType.resultTypeScalar(DType.FLOAT32, false, false, true) == DType.FLOAT32);

        check("NP.result_type exported", NP.result_type(DType.INT64, DType.FLOAT32) == DType.FLOAT64);
    }

    // ==================================================================
    // 2. advanced indexing
    // ==================================================================

    private static void testIndexing() {
        section("Advanced indexing");

        NDArray a = NP.arange(0, 12, 1.0).reshape(3, 4);

        // np.take along axis 0
        NDArray idx = NP.array(new long[]{2, 0});
        NDArray t = NPIndexing.take(a, idx, 0);
        check("take axis0 shape", t.shape[0] == 2 && t.shape[1] == 4);
        checkArrayClose("take axis0 values", t, new double[]{8, 9, 10, 11, 0, 1, 2, 3}, 1e-12);

        // negative indices
        NDArray tneg = NPIndexing.take(a, NP.array(new long[]{-1}), 0);
        checkArrayClose("take with negative index", tneg, new double[]{8, 9, 10, 11}, 1e-12);

        // take along axis 1
        NDArray t1 = NPIndexing.take(a, NP.array(new long[]{1, 3}), 1);
        checkArrayClose("take axis1 values", t1, new double[]{1, 3, 5, 7, 9, 11}, 1e-12);

        // put
        NDArray b = a.copy();
        NPIndexing.put(b, NP.array(new long[]{0}), NP.array(new double[]{99, 99, 99, 99}), 0);
        checkArrayClose("put overwrites row 0", b, new double[]{99, 99, 99, 99, 4, 5, 6, 7, 8, 9, 10, 11}, 1e-12);

        // take_along_axis: gather columns
        NDArray c = NP.arange(0, 12, 1.0).reshape(3, 4);
        NDArray gather = NP.array(new long[]{3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0}).reshape(3, 4);
        NDArray ga = NPIndexing.takeAlongAxis(c, gather, 1);
        checkArrayClose("take_along_axis axis1", ga, new double[]{3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8}, 1e-12);

        // put_along_axis
        NDArray d = c.copy();
        NDArray zeros = NP.zeros(3, 4);
        NPIndexing.putAlongAxis(d, gather, zeros, 1);
        checkArrayClose("put_along_axis zeroes", d, new double[]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 1e-12);

        // boolean mask
        NDArray mask = NP.array(new long[]{1, 0, 1});
        NDArray m = NPIndexing.booleanMask(a, mask);
        checkArrayClose("boolean mask selects rows 0 and 2", m, new double[]{0, 1, 2, 3, 8, 9, 10, 11}, 1e-12);

        // argwhere
        NDArray nz = NP.array(new double[]{0, 1, 0, 2});
        NDArray aw = NPIndexing.argwhere(nz);
        check("argwhere shape [2,1]", aw.shape[0] == 2 && aw.shape[1] == 1);
        check("argwhere values", aw.getLong(0) == 1 && aw.getLong(1) == 3);

        // nonzero
        NDArray nn = NPIndexing.nonzero1d(nz);
        checkArrayClose("nonzero1d values", nn, new double[]{1, 3}, 1e-12);

        // nonzero multi-dim
        NDArray[] nzm = NPIndexing.nonzeroMulti(NP.array(new double[]{1, 0, 2, 0}).reshape(2, 2));
        check("nonzeroMulti returns 2 arrays", nzm.length == 2);
        checkArrayClose("nonzeroMulti dim0", nzm[0], new double[]{0, 1}, 1e-12);
        checkArrayClose("nonzeroMulti dim1", nzm[1], new double[]{0, 0}, 1e-12);

        // top-K
        long[] top = NPIndexing.topKIndices(NP.array(new double[]{1, 5, 3, 2}), 2);
        check("topKIndices picks the two largest", top[0] == 1 && top[1] == 2);

        // out-of-bounds must throw
        boolean threw = false;
        try { NPIndexing.take(a, NP.array(new long[]{99}), 0); }
        catch (IndexOutOfBoundsException e) { threw = true; }
        check("take out-of-bounds throws", threw);
    }

    // ==================================================================
    // 3. einsum
    // ==================================================================

    private static void testEinsum() {
        section("einsum");

        NDArray a = NP.arange(0, 6, 1.0).reshape(2, 3);
        NDArray b = NP.arange(0, 12, 1.0).reshape(3, 4);

        // matrix product: [[0,1,2],[3,4,5]] @ [[0..3],[4..7],[8..11]]
        NDArray c = NPEinsum.einsum("ij,jk->ik", a, b);
        check("matmul shape", c.shape[0] == 2 && c.shape[1] == 4);
        checkArrayClose("matmul values", c, new double[]{20, 23, 26, 29, 56, 68, 80, 92}, 1e-12);

        // implicit form
        NDArray c2 = NPEinsum.einsum("ij,jk", a, b);
        checkArrayClose("implicit einsum equals explicit", c2.asDoubleArray(), c.asDoubleArray(), 1e-12);

        // transpose
        NDArray tr = NPEinsum.einsum("ij->ji", a);
        checkArrayClose("transpose values", tr, new double[]{0, 3, 1, 4, 2, 5}, 1e-12);

        // trace
        NDArray m = NP.array(new double[]{1, 2, 3, 4}).reshape(2, 2);
        NDArray t = NPEinsum.einsum("ii->", m);
        checkClose("trace value", t.getDouble(0), 5.0, 1e-12);

        // diagonal
        NDArray dg = NPEinsum.einsum("ii->i", m);
        checkArrayClose("diagonal values", dg, new double[]{1, 4}, 1e-12);

        // three-operand contraction
        NDArray x = NP.arange(0, 4, 1.0).reshape(2, 2);
        NDArray y = NP.arange(0, 4, 1.0).reshape(2, 2);
        NDArray z = NP.arange(0, 4, 1.0).reshape(2, 2);
        NDArray xyz = NPEinsum.einsum("ij,jk,kl->il", x, y, z);
        double[] expect = new double[4];
        // Compute with a reference implementation.
        double[][] xx = {{0, 1}, {2, 3}}, yy = {{0, 1}, {2, 3}}, zz = {{0, 1}, {2, 3}};
        for (int i = 0; i < 2; i++) {
            for (int l = 0; l < 2; l++) {
                double s = 0;
                for (int j = 0; j < 2; j++) {
                    for (int k = 0; k < 2; k++) {
                        s += xx[i][j] * yy[j][k] * zz[k][l];
                    }
                }
                expect[i * 2 + l] = s;
            }
        }
        checkArrayClose("three-operand contraction", xyz, expect, 1e-12);

        // attention-style batched contraction: "bij,bkj->bik"
        NDArray q = NP.arange(0, 8, 1.0).reshape(1, 2, 4);
        NDArray k = NP.arange(0, 8, 1.0).reshape(1, 2, 4);
        NDArray att = NPEinsum.einsum("bij,bkj->bik", q, k);
        check("batched einsum shape", att.shape[0] == 1 && att.shape[1] == 2 && att.shape[2] == 2);

        // outer product: "i,j->ij"
        NDArray u = NP.array(new double[]{1, 2, 3});
        NDArray v = NP.array(new double[]{4, 5});
        NDArray outer = NPEinsum.einsum("i,j->ij", u, v);
        checkArrayClose("outer product", outer, new double[]{4, 5, 8, 10, 12, 15}, 1e-12);

        // inner product: "i,i->"
        NDArray inner = NPEinsum.einsum("i,i->", u, u);
        checkClose("inner product", inner.getDouble(0), 14.0, 1e-12);

        // implicit output ordering is alphabetical
        NDArray imp = NPEinsum.einsum("ba,ac", NP.arange(0, 6, 1.0).reshape(2, 3),
                NP.arange(0, 6, 1.0).reshape(3, 2));
        check("implicit output shape", imp.shape[0] == 2 && imp.shape[1] == 2);

        // invalid expression must throw
        boolean threw = false;
        try { NPEinsum.parse("ij->qk"); } catch (IllegalArgumentException e) { threw = true; }
        check("invalid einsum expression throws", threw);
    }

    // ==================================================================
    // 4. in-place operations
    // ==================================================================

    private static void testInPlaceOps() {
        section("In-place operations");

        NDArray a = NP.array(new double[]{1, 2, 3});
        NPOps.add_(a, 1.0);
        checkArrayClose("add_ scalar", a, new double[]{2, 3, 4}, 1e-12);

        NPOps.multiply_(a, 2.0);
        checkArrayClose("multiply_ scalar", a, new double[]{4, 6, 8}, 1e-12);

        NDArray b = NP.array(new double[]{1, 1, 1});
        NPOps.subtract_(a, b);
        checkArrayClose("subtract_ array", a, new double[]{3, 5, 7}, 1e-12);

        // broadcasting into the receiver
        NDArray c = NP.ones(2, 3);
        NPOps.add_(c, NP.array(new double[]{1, 2, 3}));
        checkArrayClose("add_ with broadcasting", c, new double[]{2, 3, 4, 2, 3, 4}, 1e-12);

        // clip_
        NDArray d = NP.array(new double[]{-5, 0, 5, 10});
        NPOps.clip_(d, 0, 5);
        checkArrayClose("clip_", d, new double[]{0, 0, 5, 5}, 1e-12);

        // sort_ along the last axis
        NDArray sortedArr = NP.array(new double[]{3, 1, 2, 9, 8, 7}).reshape(2, 3);
        NPOps.sort_(sortedArr, 1);
        checkArrayClose("sort_ axis=1", sortedArr, new double[]{1, 2, 3, 7, 8, 9}, 1e-12);

        // cumsum_
        NDArray f = NP.array(new double[]{1, 2, 3, 4});
        NPOps.cumsum_(f);
        checkArrayClose("cumsum_", f, new double[]{1, 3, 6, 10}, 1e-12);

        // fill_
        NDArray g = NP.zeros(3);
        NPOps.fill_(g, 7);
        checkArrayClose("fill_", g, new double[]{7, 7, 7}, 1e-12);

        // putmask_
        NDArray h = NP.array(new double[]{1, 2, 3, 4});
        NPOps.putmask_(h, NP.array(new boolean[]{false, true, false, false}), NP.array(new double[]{9, 9, 9, 9}));
        checkArrayClose("putmask_", h, new double[]{1, 9, 3, 4}, 1e-12);

        // in-place comparison
        NDArray i = NP.array(new double[]{1, 2, 3});
        NPOps.greater_(i, 1.5);
        checkArrayClose("greater_", i, new double[]{0, 1, 1}, 1e-12);

        // out= parameter
        NDArray out = NP.zeros(2, 2);
        NPOps.add(NP.ones(2, 2), NP.ones(2, 2), out);
        checkArrayClose("add with out=", out, new double[]{2, 2, 2, 2}, 1e-12);

        // a non-broadcastable shape must be rejected
        boolean threw = false;
        try { NPOps.add_(NP.ones(2, 3), NP.ones(4, 5)); }
        catch (IllegalArgumentException ex) { threw = true; }
        check("non-broadcastable in-place op throws", threw);
    }

    // ==================================================================
    // 5. statistics
    // ==================================================================

    private static void testStats() {
        section("Statistics / quantiles");

        NDArray a = NP.array(new double[]{1, 2, 3, 4, 5});
        checkClose("median of 1..5", NPStats.median(a), 3.0, 1e-12);
        checkClose("quantile 0.25 (linear interp)", NPStats.quantile(a, 0.25).getDouble(0), 2.0, 1e-12);
        checkClose("quantile 0.5", NPStats.quantile(a, 0.5).getDouble(0), 3.0, 1e-12);
        checkClose("percentile 50", NPStats.percentile(a, 50).getDouble(0), 3.0, 1e-12);
        checkClose("percentile 0", NPStats.percentile(a, 0).getDouble(0), 1.0, 1e-12);
        checkClose("percentile 100", NPStats.percentile(a, 100).getDouble(0), 5.0, 1e-12);

        // NumPy's linear interpolation between order statistics
        NDArray b = NP.array(new double[]{1, 2, 3, 4});
        checkClose("quantile 0.5 on even count = 2.5",
                NPStats.quantile(b, 0.5).getDouble(0), 2.5, 1e-12);
        checkClose("quantile 0.3 on even count", NPStats.quantile(b, 0.3).getDouble(0), 1.9, 1e-12);

        // multiple quantiles at once
        NDArray qs = NPStats.quantile(a, new double[]{0.0, 0.5, 1.0});
        check("quantile array size", qs.size == 3);
        checkArrayClose("quantile array values", qs, new double[]{1, 3, 5}, 1e-12);

        // NaN-aware
        NDArray n = NP.array(new double[]{1, Double.NaN, 3, 4});
        checkClose("nanmedian ignores NaN", NPStats.nanmedian(n), 3.0, 1e-12);
        checkClose("nanmean ignores NaN", NPStats.nanmean(n), 8.0 / 3, 1e-12);
        checkClose("nansum ignores NaN", NPStats.nansum(n), 8.0, 1e-12);
        checkClose("nanmin ignores NaN", NPStats.nanmin(n), 1.0, 1e-12);
        checkClose("nanmax ignores NaN", NPStats.nanmax(n), 4.0, 1e-12);
        checkClose("nanstd ignores NaN", NPStats.nanstd(n), Math.sqrt(14.0 / 9.0), 1e-12);
        check("nanquantile ignores NaN", Math.abs(NPStats.nanquantile(n, 0.5).getDouble(0) - 3.0) < 1e-12);

        // advantage normalisation (PPO)
        NDArray adv = NP.array(new double[]{-2, -1, 0, 1, 2});
        NPStats.normalizeAdvantages(adv, 1e-8);
        checkClose("normalised advantage mean ~ 0", NPReduce.mean(adv), 0.0, 1e-8);
        checkClose("normalised advantage std ~ 1", NPReduce.std(adv), 1.0, 1e-6);

        // reward clipping by percentile
        NDArray rew = NP.array(new double[]{-100, 0, 1, 2, 3, 100});
        NPStats.clipRewardsByPercentile(rew, 10, 90);
        check("clipRewardsByPercentile bounds the extremes",
                rew.getDouble(0) > -100 && rew.getDouble(5) < 100);

        // ewma
        checkClose("ewma of a constant series", NPStats.ewma(NP.array(new double[]{2, 2, 2}), 0.5), 2.0, 1e-12);
    }

    // ==================================================================
    // 6. random generators
    // ==================================================================

    private static void testRandomGen() {
        section("Random generators (PCG64)");

        // Reproducibility
        NPRandomGen.Generator g1 = NPRandomGen.defaultRng(42);
        NPRandomGen.Generator g2 = NPRandomGen.defaultRng(42);
        boolean same = true;
        for (int i = 0; i < 100; i++) {
            if (g1.nextLong() != g2.nextLong()) { same = false; break; }
        }
        check("same seed reproduces the same stream", same);

        // Different seeds diverge
        NPRandomGen.Generator g3 = NPRandomGen.defaultRng(43);
        NPRandomGen.Generator g4 = NPRandomGen.defaultRng(42);
        boolean differ = false;
        for (int i = 0; i < 10; i++) {
            if (g3.nextLong() != g4.nextLong()) { differ = true; break; }
        }
        check("different seeds produce different streams", differ);

        // Uniformity of doubles in [0, 1)
        NPRandomGen.Generator g = NPRandomGen.defaultRng(7);
        boolean inRange = true;
        double sum = 0;
        int n = 20000;
        for (int i = 0; i < n; i++) {
            double v = g.nextDouble();
            if (v < 0 || v >= 1) inRange = false;
            sum += v;
        }
        check("nextDouble in [0,1)", inRange);
        checkClose("nextDouble mean ~ 0.5", sum / n, 0.5, 0.02);

        // Standard normal moments
        NPRandomGen.Generator gn = NPRandomGen.defaultRng(11);
        double s = 0, s2 = 0;
        int m = 50000;
        for (int i = 0; i < m; i++) {
            double v = gn.nextGaussian();
            s += v; s2 += v * v;
        }
        checkClose("nextGaussian mean ~ 0", s / m, 0.0, 0.02);
        checkClose("nextGaussian std ~ 1", Math.sqrt(s2 / m), 1.0, 0.02);

        // nextInt bounds
        NPRandomGen.Generator gi = NPRandomGen.defaultRng(3);
        boolean inIntRange = true;
        for (int i = 0; i < 10000; i++) {
            int v = gi.nextInt(10);
            if (v < 0 || v >= 10) inIntRange = false;
        }
        check("nextInt in [0, bound)", inIntRange);

        // Spawned children are independent
        NPRandomGen.Generator parent = NPRandomGen.defaultRng(99);
        NPRandomGen.Generator[] children = parent.spawn(4);
        boolean childDiff = children[0].nextLong() != children[1].nextLong();
        check("spawned children produce different streams", childDiff);

        // Advance / jump-ahead
        NPRandomGen.Generator ga = NPRandomGen.defaultRng(5);
        long first = ga.nextLong();
        ga.advance(10);
        NPRandomGen.Generator gb = NPRandomGen.defaultRng(5);
        gb.nextLong();
        gb.advance(10);
        check("advance skips a deterministic number of draws", ga.nextLong() == gb.nextLong());

        // Categorical sampling respects the weights
        NPRandomGen.Generator gc = NPRandomGen.defaultRng(1);
        double[] w = {0.0, 1.0};
        boolean alwaysSecond = true;
        for (int i = 0; i < 100; i++) {
            if (gc.categorical(w) != 1) { alwaysSecond = false; break; }
        }
        check("categorical with zero weight never picks that index", alwaysSecond);

        // Gumbel-max sampling follows the softmax distribution
        NPRandomGen.Generator gg = NPRandomGen.defaultRng(2);
        double[] logits = {0.0, 0.0};
        int[] counts = new int[2];
        for (int i = 0; i < 20000; i++) counts[gg.gumbelMaxSample(logits)]++;
        checkClose("gumbel-max sampling is ~uniform over equal logits",
                counts[0] / 20000.0, 0.5, 0.02);

        // Array sampling shapes
        check("Generator.random shape", NPRandomGen.defaultRng(1).random(3, 4).shape[0] == 3);
        check("Generator.standardNormal shape", NPRandomGen.defaultRng(1).standardNormal(2, 2).shape[1] == 2);
    }

    // ==================================================================
    // 7. numeric utilities
    // ==================================================================

    private static void testNumeric() {
        section("Numeric utilities");

        // errstate
        NPNumeric.ErrState prev = NPNumeric.seterr(NPNumeric.ErrAction.IGNORE);
        check("seterr returns the previous state", prev != null);
        check("geterr reflects the change", NPNumeric.geterr().divide == NPNumeric.ErrAction.IGNORE);
        try (NPNumeric.ErrStateScope scope = NPNumeric.errstate(NPNumeric.ErrAction.RAISE)) {
            check("errstate scope applies", NPNumeric.geterr().divide == NPNumeric.ErrAction.RAISE);
        }
        check("errstate scope restores the previous state",
                NPNumeric.geterr().divide == NPNumeric.ErrAction.IGNORE);
        NPNumeric.seterr(NPNumeric.ErrAction.WARN);

        // pad constant
        NDArray a = NP.array(new double[]{1, 2, 3});
        NDArray p = NPNumeric.pad(a, new int[][]{{1, 1}}, NPNumeric.PadMode.CONSTANT, 0);
        check("pad constant shape", p.size == 5);
        checkArrayClose("pad constant values", p, new double[]{0, 1, 2, 3, 0}, 1e-12);

        // pad edge
        NDArray pe = NPNumeric.pad(a, new int[][]{{2, 2}}, NPNumeric.PadMode.EDGE, 0);
        checkArrayClose("pad edge values", pe, new double[]{1, 1, 1, 2, 3, 3, 3}, 1e-12);

        // pad reflect
        NDArray pr = NPNumeric.pad(a, new int[][]{{2, 2}}, NPNumeric.PadMode.REFLECT, 0);
        checkArrayClose("pad reflect values", pr, new double[]{3, 2, 1, 2, 3, 2, 1}, 1e-12);

        // tril / triu
        NDArray m = NP.array(new double[]{1, 2, 3, 4, 5, 6}).reshape(2, 3);
        checkArrayClose("tril", NPNumeric.tril(m), new double[]{1, 0, 0, 4, 5, 0}, 1e-12);
        checkArrayClose("triu", NPNumeric.triu(m), new double[]{1, 2, 3, 0, 5, 6}, 1e-12);
        checkArrayClose("tril k=1", NPNumeric.tril(m, 1), new double[]{1, 2, 0, 4, 5, 6}, 1e-12);

        // causal mask
        NDArray mask = NPNumeric.causalMask(3, 0);
        checkArrayClose("causal mask", mask, new double[]{1, 0, 0, 1, 1, 0, 1, 1, 1}, 1e-12);

        // logSoftmax / softmax stability
        NDArray big = NP.array(new double[]{1000, 1001, 1002});
        NDArray lp = NPNumeric.logSoftmax(big);
        check("logSoftmax is finite for huge logits",
                Double.isFinite(lp.getDouble(0)) && Double.isFinite(lp.getDouble(2)));
        checkClose("logSoftmax sums to 1 after exp", Math.exp(lp.getDouble(0))
                + Math.exp(lp.getDouble(1)) + Math.exp(lp.getDouble(2)), 1.0, 1e-12);

        NDArray sm = NPNumeric.softmax(big);
        checkClose("softmax sums to 1", NPReduce.sum(sm), 1.0, 1e-12);

        // logsumexp
        checkClose("logSumExp", NPNumeric.logSumExp(NP.array(new double[]{0, 0})), Math.log(2), 1e-12);

        // KL divergence
        NDArray lp1 = NPNumeric.logSoftmax(NP.array(new double[]{1, 2, 3}));
        checkClose("KL(p||p) == 0", NPNumeric.klDivergence(lp1, lp1), 0.0, 1e-12);

        // GAE
        NDArray rewards = NP.array(new double[]{1, 1, 1});
        NDArray values = NP.array(new double[]{0.5, 0.5, 0.5});
        NDArray dones = NP.array(new double[]{0, 0, 0});
        NDArray adv = NPNumeric.gae(rewards, values, dones, 0.99, 0.95);
        // delta_2 = 1 + 0.99*0.5 - 0.5 = 0.995
        // delta_1 = 1 + 0.99*0.5 - 0.5 + 0.99*0.95*0.995
        double exp2 = 0.995;
        double exp1 = 0.995 + 0.99 * 0.95 * 0.995;
        double exp0 = 0.995 + 0.99 * 0.95 * exp1;
        checkArrayClose("GAE values", adv, new double[]{exp0, exp1, exp2}, 1e-12);

        // Discounted returns
        NDArray ret = NPNumeric.discountedReturns(NP.array(new double[]{1, 2, 3}), 0.5);
        checkArrayClose("discounted returns", ret, new double[]{1 + 1 + 0.75, 2 + 1.5, 3}, 1e-12);

        // PPO clipped loss: at ratio == 1 the loss is exactly -mean(adv)
        NDArray ratio = NP.ones(4);
        NDArray padv = NP.array(new double[]{1, 2, 3, 4});
        checkClose("PPO loss at ratio 1", NPNumeric.ppoClippedLoss(ratio, padv, 0.2), -2.5, 1e-12);

        // Adam converges on a quadratic
        NDArray prm = NP.array(new double[]{0, 0, 0, 0});
        NDArray grd = new NDArray(DType.FLOAT64, new long[]{4});
        NDArray adamM = new NDArray(DType.FLOAT64, new long[]{4});
        NDArray adamV = new NDArray(DType.FLOAT64, new long[]{4});
        for (int t = 1; t <= 300; t++) {
            for (int i = 0; i < 4; i++) {
                grd.setDouble(i, prm.getDouble(i) - 2.0);   // gradient of (x-2)^2
            }
            NPNumeric.adamStep(prm, grd, adamM, adamV, t, 0.1, 0.9, 0.999, 1e-8);
        }
        checkClose("Adam converges to the optimum", prm.getDouble(0), 2.0, 0.05);

        // Clip grad norm
        NDArray grads = NP.array(new double[]{3, 4});   // norm 5
        double norm = NPNumeric.clipGradNorm(grads, 1.0);
        checkClose("clipGradNorm reports the pre-clip norm", norm, 5.0, 1e-9);
        checkClose("clipGradNorm rescales to maxNorm", Math.sqrt(
                grads.getDouble(0) * grads.getDouble(0) + grads.getDouble(1) * grads.getDouble(1)), 1.0, 1e-6);
    }

    // ==================================================================
    // 8. reinforcement learning
    // ==================================================================

    private static void testRL() {
        section("Reinforcement learning");

        // Rollout buffer with GAE
        NPRL.RolloutBuffer rb = new NPRL.RolloutBuffer(4, 2, 3, 2).setDiscount(0.99, 0.95);
        for (int t = 0; t < 4; t++) {
            NDArray obs = NP.ones(2, 3);
            NDArray act = NP.zeros(2, 2);
            NDArray rew = NP.array(new double[]{1.0, 1.0});
            NDArray term = NP.array(new double[]{0, 0});
            NDArray trunc = NP.array(new double[]{0, 0});
            NDArray val = NP.zeros(2);
            NDArray logp = NP.zeros(2);
            rb.add(obs, act, rew, term, trunc, val, logp);
        }
        check("rollout buffer is full", rb.isFull());
        check("rollout buffer size", rb.size() == 8);
        rb.computeReturns(NP.zeros(2));
        NDArray adv = rb.flatAdvantages();
        check("flat advantages size", adv.size == 8);
        check("advantage decreases towards the end of the horizon", adv.getDouble(0) > adv.getDouble(3));

        // Episode boundaries
        NDArray term = NP.array(new double[]{0, 1, 0, 0, 1});
        NDArray trunc = NP.array(new double[]{0, 0, 0, 1, 0});
        int[] bounds = NPRL.episodeBoundaries(term, trunc);
        check("episode boundaries count", bounds.length == 3);
        check("episode boundary values", bounds[0] == 1 && bounds[1] == 3 && bounds[2] == 4);

        // Trajectory returns with termination reset
        NDArray rewards = NP.array(new double[]{1, 1, 1, 1});
        NDArray terms = NP.array(new double[]{0, 1, 0, 0});
        NDArray returns = NPRL.trajectoryReturns(rewards, terms, 1.0);
        checkArrayClose("trajectory returns reset at termination", returns,
                new double[]{2, 1, 2, 1}, 1e-12);

        // Replay buffer
        NPRL.ReplayBuffer buf = new NPRL.ReplayBuffer(4, 2, 1);
        for (int i = 0; i < 6; i++) {
            buf.add(NP.array(new double[]{i, i}), NP.array(new double[]{i}), i,
                    NP.array(new double[]{i + 1, i + 1}), i == 5, false);
        }
        check("replay buffer caps at capacity", buf.size() == 4);
        check("replay buffer isFull", buf.isFull());

        NPRandomGen.Generator rng = NPRandomGen.defaultRng(0);
        long[] idx = buf.sampleIndices(3, rng);
        check("sample indices in range", idx[0] >= 0 && idx[0] < 4);
        NDArray batchObs = buf.batchObservations(idx);
        check("batch observations shape", batchObs.shape[0] == 3 && batchObs.shape[1] == 2);

        // Prioritized replay buffer
        NPRL.PrioritizedReplayBuffer per = new NPRL.PrioritizedReplayBuffer(8, 2, 1, 0.6, 0.4, 1e-6);
        for (int i = 0; i < 8; i++) {
            per.add(NP.array(new double[]{i, i}), NP.array(new double[]{i}), i,
                    NP.array(new double[]{i + 1, i + 1}), false, false);
        }
        check("PER buffer is full", per.isFull());
        check("PER total priority > 0", per.totalPriority() > 0);
        long[] pidx = per.sampleProportional(4, rng);
        check("PER sampled indices in range", pidx[0] >= 0 && pidx[0] < 8);
        NDArray weights = per.computeWeights(pidx, 0.0);
        check("PER weights are positive", weights.getDouble(0) > 0);
        check("PER max weight is 1", Math.abs(Math.max(weights.getDouble(0), weights.getDouble(1)) - 1.0) < 1e-6
                || weights.size == 1);
        per.updatePriorities(pidx, NP.array(new double[]{10, 1, 1, 1}));
        check("PER priority increases after a large TD error", per.maxPriority() >= 10.0);

        // masked mean
        NDArray values = NP.array(new double[]{1, 2, 3, 4});
        NDArray mask = NP.array(new long[]{1, 0, 1, 0});
        checkClose("masked mean", NPRL.maskedMean(values, mask), 2.0, 1e-12);

        // masked KL
        NDArray oldLp = NP.array(new double[]{-0.7, -0.7});
        NDArray newLp = NP.array(new double[]{-0.7, -0.7});
        checkClose("masked KL of identical policies", NPRL.maskedMeanKL(oldLp, newLp, NP.ones(2)), 0.0, 1e-12);

        // exponential advantage weighting
        NDArray ad = NP.array(new double[]{0, 1, 2});
        NDArray w = NPRL.exponentialAdvantageWeighting(ad, 1.0);
        checkClose("exponential weighting max is 1", w.getDouble(2), 1.0, 1e-12);
        check("exponential weighting is monotone", w.getDouble(0) < w.getDouble(1));

        // categorical entropy
        checkClose("uniform categorical entropy = ln(4)",
                NPRL.categoricalEntropy(NP.array(new double[]{0.25, 0.25, 0.25, 0.25})), Math.log(4), 1e-12);
        checkClose("degenerate categorical entropy = 0",
                NPRL.categoricalEntropy(NP.array(new double[]{1, 0, 0})), 0.0, 1e-12);
    }

    // ==================================================================
    // 9. geometry / kinematics
    // ==================================================================

    private static void testGeometry() {
        section("Geometry / kinematics");

        // Rotation matrices
        NDArray rz = NPGeometry.rotZ(Math.PI / 2);
        check("rotZ is a valid rotation", NPGeometry.isValidRotation(rz, 1e-10));
        NDArray v = NP.array(new double[]{1, 0, 0});
        NDArray rv = NPLinalg.matmul(rz, v);
        checkArrayClose("rotZ rotates x to y", rv, new double[]{0, 1, 0}, 1e-10);

        // Axis-angle round trip
        NDArray axis = NP.array(new double[]{0, 0, 1});
        NDArray r = NPGeometry.axisAngleToRotation(axis, 0.7);
        NDArray aa = NPGeometry.rotationToAxisAngle(r);
        checkClose("axis-angle round trip", aa.getDouble(2), 0.7, 1e-9);

        // Euler round trip
        NDArray re = NPGeometry.eulerToRotation(0.3, -0.4, 1.1);
        NDArray e = NPGeometry.rotationToEuler(re);
        checkClose("euler roll round trip", e.getDouble(0), 0.3, 1e-9);
        checkClose("euler pitch round trip", e.getDouble(1), -0.4, 1e-9);
        checkClose("euler yaw round trip", e.getDouble(2), 1.1, 1e-9);

        // Quaternion round trip
        NDArray q = NPGeometry.axisAngleToQuaternion(axis, 0.7);
        check("quaternion is normalised", Math.abs(
                Math.sqrt(q.getDouble(0) * q.getDouble(0) + q.getDouble(1) * q.getDouble(1)
                        + q.getDouble(2) * q.getDouble(2) + q.getDouble(3) * q.getDouble(3)) - 1) < 1e-12);
        NDArray rq = NPGeometry.quaternionToRotation(q);
        checkArrayClose("quaternion -> rotation matches axis-angle", rq.asDoubleArray(), r.asDoubleArray(), 1e-10);
        NDArray q2 = NPGeometry.rotationToQuaternion(r);
        checkClose("quaternion round trip w", q2.getDouble(0), q.getDouble(0), 1e-10);

        // SLERP endpoints and midpoint
        NDArray q0 = NPGeometry.identityQuaternion();
        NDArray q1 = NPGeometry.axisAngleToQuaternion(axis, Math.PI / 2);
        checkArrayClose("slerp at t=0", NPGeometry.slerp(q0, q1, 0).asDoubleArray(), q0.asDoubleArray(), 1e-10);
        checkArrayClose("slerp at t=1", NPGeometry.slerp(q0, q1, 1).asDoubleArray(), q1.asDoubleArray(), 1e-10);
        NDArray qm = NPGeometry.slerp(q0, q1, 0.5);
        checkClose("slerp midpoint angle", Math.abs(NPGeometry.quaternionToAxisAngle(qm).getDouble(2) - Math.PI / 4), 0, 1e-9);

        // Homogeneous transforms
        NDArray T = NPGeometry.makeTransform(NPGeometry.rotZ(Math.PI / 2), NP.array(new double[]{1, 2, 3}));
        NDArray p = NP.array(new double[]{1, 0, 0});
        NDArray tp = NPGeometry.transformPoints(p.reshape(1, 3), T);
        checkArrayClose("transform point", tp, new double[]{1, 3, 3}, 1e-10);

        // Transform inverse
        NDArray Ti = NPGeometry.invertTransform(T);
        NDArray back = NPGeometry.transformPoints(tp, Ti);
        checkArrayClose("transform inverse round trip", back, new double[]{1, 0, 0}, 1e-10);

        // Composition
        NDArray T2 = NPGeometry.makeTransform(NPGeometry.identityRotation(), NP.array(new double[]{1, 0, 0}));
        NDArray Tc = NPGeometry.composeTransforms(T, T2);
        NDArray tpc = NPGeometry.transformPoints(p.reshape(1, 3), Tc);
        checkArrayClose("transform composition", tpc, new double[]{2, 3, 3}, 1e-10);

        // Batched transforms
        NDArray batchT = NP.zeros(2, 4, 4);
        for (int b = 0; b < 2; b++) {
            NDArray one = NPGeometry.makeTransform(NPGeometry.identityRotation(),
                    NP.array(new double[]{b, 0, 0}));
            for (int i = 0; i < 16; i++) batchT.setDouble(b * 16 + i, one.getDouble(i));
        }
        NDArray pts = NP.zeros(1, 3);
        NDArray bp = NPGeometry.transformPointsBatched(pts, batchT);
        check("batched transform shape", bp.shape[0] == 2 && bp.shape[1] == 1);
        checkArrayClose("batched transform values", bp, new double[]{0, 0, 0, 1, 0, 0}, 1e-10);

        // Bounding box / centroid
        NDArray cloud = NP.array(new double[]{0, 0, 0, 2, 4, 6});
        NDArray bbox = NPGeometry.boundingBox(cloud);
        checkArrayClose("bounding box", bbox, new double[]{0, 0, 0, 2, 4, 6}, 1e-12);
        NDArray cen = NPGeometry.centroid(cloud);
        checkArrayClose("centroid", cen, new double[]{1, 2, 3}, 1e-12);

        // Voxel downsampling
        NDArray dense = NP.array(new double[]{0, 0, 0, 0.1, 0.1, 0.1, 5, 5, 5});
        NDArray vox = NPGeometry.voxelDownsample(dense, 1.0);
        check("voxel downsample reduces the point count", vox.shape[0] == 2);
        checkArrayClose("voxel centroid", vox, new double[]{0.05, 0.05, 0.05, 5, 5, 5}, 1e-9);

        // Pairwise distance
        NDArray pa = NP.array(new double[]{0, 0});
        NDArray pb = NP.array(new double[]{3, 4});
        NDArray dist = NPGeometry.pairwiseDistance(pa, pb);
        checkClose("pairwise distance", dist.getDouble(0), 5.0, 1e-12);

        // Moving average
        NDArray traj = NP.array(new double[]{1, 2, 3, 4, 5});
        NDArray sm = NPGeometry.movingAverage(traj, 3);
        checkArrayClose("moving average", sm, new double[]{1.5, 2, 3, 4, 4.5}, 1e-12);

        // Polynomial smoothing preserves a linear signal
        NDArray lin = NP.arange(0, 10, 1.0);
        NDArray ps = NPGeometry.polynomialSmooth(lin, 5, 1);
        checkClose("polynomial smooth keeps a linear trajectory", ps.getDouble(5), 5.0, 1e-6);

        // Arc-length resampling
        NDArray path = NP.array(new double[]{0, 0, 1, 0, 2, 0, 3, 0});
        NDArray rs = NPGeometry.resampleByArcLength(path, 3);
        check("resample shape", rs.shape[0] == 3 && rs.shape[1] == 2);
        checkClose("resample endpoints", rs.getDouble(0), 0.0, 1e-9);
        checkClose("resample last point", rs.getDouble(4), 3.0, 1e-9);

        // Pose interpolation
        NDArray T0 = NPGeometry.makeTransform(NPGeometry.identityRotation(), NP.array(new double[]{0, 0, 0}));
        NDArray T1 = NPGeometry.makeTransform(NPGeometry.rotZ(Math.PI), NP.array(new double[]{2, 0, 0}));
        NDArray Ti2 = NPGeometry.interpolatePose(T0, T1, 0.5);
        checkClose("pose interpolation midpoint position", NPGeometry.translationOf(Ti2).getDouble(0), 1.0, 1e-9);

        // Relative transform
        NDArray rel = NPGeometry.relativeTransform(T0, T1);
        checkArrayClose("relative transform translation", NPGeometry.translationOf(rel),
                new double[]{2, 0, 0}, 1e-9);
    }
}
