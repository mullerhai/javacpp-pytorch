/*
 * Lightweight test harness for the abtest module. No JUnit dependency —
 * we want this to compile cleanly in the javacpp-mini environment without
 * pulling in additional jars.
 *
 * Run with:
 *   java -ea -cp <classpath> org.bytedeco.pytorch.deploy.abtest.AbTestSelfTest
 */
package org.bytedeco.pytorch.deploy.abtest;
import org.bytedeco.pytorch.jit.*;

import java.time.Instant;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Self-test for the abtest module. Each {@code test*} method asserts on
 * one piece of behaviour and prints the result. Failures throw
 * {@link AssertionError} so {@code -ea} mode propagates.
 */
public final class AbTestSelfTest {

    private static final AtomicInteger PASS = new AtomicInteger();
    private static final AtomicInteger FAIL = new AtomicInteger();

    public static void main(String[] args) {
        testBucketAssignerSticky();
        testBucketAssignerTrafficWindow();
        testLayeredExperimentManagerResolve();
        testTargetingRule();
        testDiversionContext();
        testForceAssignmentRegistry();
        testFeatureFlagEvaluation();
        testFeatureFlagRollout();
        testMetricRegistry();
        testOnlineMetricsCollector();
        testStatisticalTestWelch();
        testStatisticalTestSrm();
        testSequentialTest();
        testLayerMutexConflicts();
        testSrmMonitor();
        testRampScheduler();
        testAbTestClient();
        testExperimentStore();

        System.out.println(String.format(Locale.ROOT,
                "\n=== abtest self-test: %d passed, %d failed ===",
                PASS.get(), FAIL.get()));
        if (FAIL.get() > 0) {
            System.exit(1);
        }
    }

    // ---- tests --------------------------------------------------------------

    private static void testBucketAssignerSticky() {
        Experiment exp = Experiment.builder("e1", "L1")
                .trafficPercent(100.0)
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0).build())
                .status(ExperimentStatus.RUNNING)
                .build();
        // Find a unit that matches the experiment.
        String matchedUnit = null;
        BucketAssigner.Assignment first = null;
        for (int i = 0; i < 100 && first == null; i++) {
            BucketAssigner.Assignment a = BucketAssigner.assign(exp, "u" + i);
            if (a != null) { first = a; matchedUnit = "u" + i; }
        }
        assertNotNull(first, "at least one unit matches");
        // Same unit must always map to same variant.
        BucketAssigner.Assignment a1 = BucketAssigner.assign(exp, matchedUnit);
        assertEquals(a1.variantId(), first.variantId(), "bucketAssignerSticky");
    }

    private static void testBucketAssignerTrafficWindow() {
        Experiment exp = Experiment.builder("e1", "L1")
                .trafficPercent(10.0) // 10% bucket
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0).build())
                .status(ExperimentStatus.RUNNING)
                .build();
        int matched = 0;
        int total = 1000;
        for (int i = 0; i < total; i++) {
            if (BucketAssigner.assign(exp, "u" + i) != null) matched++;
        }
        double ratio = matched * 100.0 / total;
        assertTrue(Math.abs(ratio - 10.0) < 3.0,
                "trafficWindow=" + ratio + "%");
    }

    private static void testLayeredExperimentManagerResolve() {
        LayeredExperimentManager mgr = new LayeredExperimentManager();
        mgr.createLayer("L1", "main", DiversionUnit.USER_ID);
        Experiment e1 = Experiment.builder("e1", "L1")
                .trafficPercent(100.0)
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0).build())
                .status(ExperimentStatus.RUNNING)
                .build();
        mgr.register(e1);
        List<BucketAssigner.Assignment> a = mgr.resolve("u1");
        assertTrue(!a.isEmpty(), "resolve returns at least one assignment");
        // Sticky: same unit gets same result.
        assertEquals(a.get(0).variantId(),
                mgr.resolve("u1").get(0).variantId(),
                "sticky resolve");
    }

    private static void testTargetingRule() {
        TargetingRule.Rule rule = TargetingRule.and(
                TargetingRule.country("US", "CA"),
                TargetingRule.appVersionAtLeast("1.2.0"),
                TargetingRule.platform("android", "ios"));
        DiversionContext ctx = DiversionContext.builder("u1")
                .country("US")
                .appVersion("1.5.0")
                .platform("android")
                .build();
        assertTrue(rule.matches(ctx), "us android 1.5.0 matches");
        DiversionContext ctx2 = DiversionContext.builder("u2")
                .country("CN")
                .appVersion("1.5.0")
                .platform("android")
                .build();
        assertTrue(!rule.matches(ctx2), "CN does not match");
    }

    private static void testDiversionContext() {
        DiversionContext ctx = DiversionContext.builder("u")
                .attribute("k", "v")
                .cohortFlag("beta_users", true)
                .build();
        assertEquals(ctx.attribute("k", "x"), "v", "attribute read");
        assertTrue(ctx.hasCohort("beta_users"), "cohort flag true");
        assertTrue(!ctx.hasCohort("other"), "cohort flag false");
    }

    private static void testForceAssignmentRegistry() {
        ForceAssignmentRegistry reg = new ForceAssignmentRegistry();
        Instant now = Instant.now();
        reg.add(ForceAssignmentRegistry.ForceRule.builder("qa1")
                .scope(ForceAssignmentRegistry.ForceRule.Scope.UNIT)
                .experimentId("rec")
                .variantId("t")
                .unitId("qa-user")
                .priority(100)
                .validFrom(now.minusSeconds(60))
                .validUntil(now.plusSeconds(3600))
                .build());
        DiversionContext ctx = DiversionContext.builder("qa-user").timestamp(now).build();
        ForceAssignmentRegistry.ForceRule hit = reg.match("rec", ctx);
        assertNotNull(hit, "force rule matches");
        assertEquals("qa1", hit.id, "force rule id");
    }

    private static void testFeatureFlagEvaluation() {
        FeatureFlag f = FeatureFlag.builder("new_rec")
                .type(FeatureFlag.Type.BOOLEAN)
                .defaultValue(FeatureFlag.Value.ofBoolean(false))
                .addRule(FeatureFlag.Rule.builder("r1")
                        .when(TargetingRule.country("US"))
                        .value(FeatureFlag.Value.ofBoolean(true))
                        .build())
                .build();
        DiversionContext us = DiversionContext.builder("u").country("US").build();
        DiversionContext cn = DiversionContext.builder("u").country("CN").build();
        assertTrue(f.boolValue(us, false), "us on");
        assertTrue(!f.boolValue(cn, false), "cn off");
    }

    private static void testFeatureFlagRollout() {
        FeatureFlag f = FeatureFlag.builder("ramp")
                .type(FeatureFlag.Type.BOOLEAN)
                .defaultValue(FeatureFlag.Value.ofBoolean(false))
                .addRule(FeatureFlag.Rule.builder("r1")
                        .value(FeatureFlag.Value.ofBoolean(true))
                        .rolloutPercent(50.0)
                        .salt("ramp_v1")
                        .build())
                .build();
        int on = 0;
        int total = 2000;
        for (int i = 0; i < total; i++) {
            DiversionContext ctx = DiversionContext.builder("u" + i).build();
            if (f.boolValue(ctx, false)) on++;
        }
        double ratio = on * 100.0 / total;
        assertTrue(Math.abs(ratio - 50.0) < 5.0,
                "rollout 50% gave " + ratio + "%");
    }

    private static void testMetricRegistry() {
        MetricRegistry r = new MetricRegistry();
        r.register(MetricDefinition.builder("ctr")
                .aggregation(MetricDefinition.Aggregation.RATIO)
                .direction(MetricDefinition.Direction.HIGHER_IS_BETTER)
                .primary()
                .build());
        assertNotNull(r.get("ctr"), "ctr exists");
        assertTrue(r.primaryMetrics().size() == 1, "1 primary");
    }

    private static void testOnlineMetricsCollector() {
        OnlineMetricsCollector c = new OnlineMetricsCollector();
        for (int i = 0; i < 100; i++) c.observe("exp1", "c", "m", 1.0 + i * 0.01);
        for (int i = 0; i < 100; i++) c.observe("exp1", "t", "m", 1.2 + i * 0.01);
        OnlineMetricsCollector.StatsSnapshot cs = c.stats("exp1", "c", "m");
        OnlineMetricsCollector.StatsSnapshot ts = c.stats("exp1", "t", "m");
        assertTrue(ts.mean > cs.mean, "treatment mean > control mean");
    }

    private static void testStatisticalTestWelch() {
        double[] c = new double[200];
        double[] t = new double[200];
        java.util.Random r = new java.util.Random(42);
        for (int i = 0; i < 200; i++) {
            c[i] = r.nextGaussian() * 0.1 + 1.0;
            t[i] = r.nextGaussian() * 0.1 + 1.05;
        }
        StatisticalTest.MeanTestResult res = StatisticalTest.welchTTest(c, t, 0.05);
        assertTrue(res.pValue < 0.05, "welch detects ~5% lift, p=" + res.pValue);
    }

    private static void testStatisticalTestSrm() {
        long[] observed = {5010, 4990}; // close to 50/50
        StatisticalTest.SrmResult res = StatisticalTest.srmEqualWeight(observed, 0.001);
        assertTrue(!res.srmDetected, "balanced ~ srm not detected");
        long[] imbalanced = {7000, 3000};
        StatisticalTest.SrmResult res2 = StatisticalTest.srmEqualWeight(imbalanced, 0.001);
        assertTrue(res2.srmDetected, "imbalanced srm detected");
    }

    private static void testSequentialTest() {
        // mSPRT always-valid p-value should be < 1 and > 0 for any non-trivial effect.
        double p1 = SequentialTest.mSPRTAlwaysValidPValue(1.0, 0.1, 100, 1.10, 0.1, 100);
        assertTrue(p1 > 0.0 && p1 < 1.0, "mSPRT p=" + p1);
        // Larger effect -> smaller p-value.
        double p2 = SequentialTest.mSPRTAlwaysValidPValue(1.0, 0.1, 100, 1.30, 0.1, 100);
        assertTrue(p2 < p1, "mSPRT shrinks with effect size (p1=" + p1 + " p2=" + p2 + ")");
        // OBrien-Fleming spending at half info fraction is a small fraction of alpha
        double obf = SequentialTest.obrienFlemingSpending(0.5, 0.05);
        assertTrue(obf > 0.0 && obf < 0.05, "obrien-fleming spent=" + obf);
        // Sanity check: at full information the spending should equal alpha.
        double obfFull = SequentialTest.obrienFlemingSpending(1.0, 0.05);
        assertTrue(Math.abs(obfFull - 0.05) < 1e-9, "obrien-fleming at full info == alpha");
    }

    private static void testLayerMutexConflicts() {
        Variant aTreat = Variant.builder("x").parameter("k", "v1").trafficWeight(1.0).build();
        Variant bTreat = Variant.builder("y").parameter("k", "v2").trafficWeight(1.0).build();
        Variant ctrl = Variant.builder("c").control(true).trafficWeight(1.0).build();
        Experiment a = Experiment.builder("a", "L1")
                .addVariant(aTreat)
                .addVariant(ctrl)
                .build();
        Experiment b = Experiment.builder("b", "L2")
                .addVariant(bTreat)
                .addVariant(ctrl)
                .build();
        List<LayerMutex.Conflict> conflicts = LayerMutex.detectParameterConflicts(java.util.Arrays.asList(a, b));
        assertTrue(!conflicts.isEmpty(), "conflict detected on parameter k");
    }

    private static void testSrmMonitor() {
        OnlineMetricsCollector c = new OnlineMetricsCollector();
        Experiment exp = Experiment.builder("exp", "L1")
                .trafficPercent(100.0)
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0).build())
                .status(ExperimentStatus.RUNNING)
                .build();
        for (int i = 0; i < 1000; i++) c.recordExposure("exp", "c");
        for (int i = 0; i < 1000; i++) c.recordExposure("exp", "t");
        SrmMonitor monitor = new SrmMonitor(c, 0.001);
        SrmMonitor.Diagnosis d = monitor.diagnose(exp);
        assertEquals(SrmMonitor.Recommendation.CONTINUE, d.recommendation, "healthy srm continues");
    }

    private static void testRampScheduler() {
        RampScheduler.Schedule s = RampScheduler.standardCanary("exp", Instant.now());
        assertTrue(s.steps.size() == 6, "6-stage canary");
        RampScheduler.RampTracker t = new RampScheduler.RampTracker(s);
        assertEquals(0, t.currentState().stageIndex, "starts at stage 0");
    }

    private static void testAbTestClient() {
        LayeredExperimentManager em = new LayeredExperimentManager();
        em.createLayer("L1", "main", DiversionUnit.USER_ID);
        Experiment e = Experiment.builder("rec", "L1")
                .trafficPercent(100.0)
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0)
                        .parameter("algo", "v2")
                        .build())
                .status(ExperimentStatus.RUNNING)
                .build();
        em.register(e);
        AbTestClient client = AbTestClient.builder().experimentManager(em).build();
        DiversionContext ctx = DiversionContext.builder("user-1").build();
        AbTestClient.AssignmentResult ar = client.resolve("rec", ctx);
        assertTrue(ar.matched, "matched");
    }

    private static void testExperimentStore() {
        ExperimentStore store = new ExperimentStore.InMemoryExperimentStore();
        Experiment e = Experiment.builder("rec", "L1")
                .addVariant(Variant.builder("c").control(true).trafficWeight(1.0).build())
                .addVariant(Variant.builder("t").trafficWeight(1.0).build())
                .status(ExperimentStatus.RUNNING)
                .build();
        store.save(e, "alice");
        assertTrue(store.get("rec").isPresent(), "saved");
        store.delete("rec", "alice");
        assertTrue(store.get("rec").isEmpty(), "deleted");
        assertTrue(store.recentChanges(10).size() == 2, "2 change log entries");
    }

    // ---- assertion helpers ---------------------------------------------------

    private static void assertTrue(boolean cond, String msg) {
        if (cond) { PASS.incrementAndGet(); }
        else {
            FAIL.incrementAndGet();
            System.err.println("FAIL: " + msg);
        }
    }

    private static void assertEquals(Object expected, Object actual, String msg) {
        if (expected == null ? actual == null : expected.equals(actual)) {
            PASS.incrementAndGet();
        } else {
            FAIL.incrementAndGet();
            System.err.println("FAIL: " + msg + " expected=" + expected + " actual=" + actual);
        }
    }

    private static void assertNotNull(Object o, String msg) {
        if (o != null) PASS.incrementAndGet();
        else {
            FAIL.incrementAndGet();
            System.err.println("FAIL: " + msg + " was null");
        }
    }
}