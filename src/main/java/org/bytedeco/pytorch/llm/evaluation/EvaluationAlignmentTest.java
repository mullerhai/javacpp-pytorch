/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * or as provided in the accompanying LICENSE.txt file that accompanied this code.
 * If you did not receive a copy of the License, see the LICENSE.txt file.
 */
package org.bytedeco.pytorch.llm.evaluation;

import org.bytedeco.pytorch.llm.rlhf.verifier.Verifier;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifiers;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Alignment tests for the M7 evaluation stack: pass@k, the capability
 * benchmark, and the regression guardrail.
 */
public final class EvaluationAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        testPassAtK();
        testBenchmark();
        testGuardrail();
        testRewardDivergence();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "EVALUATION = OK" : "EVALUATION = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================
    // pass@k
    // =====================================================================

    private static void testPassAtK() {
        // n=5, c=1, k=1: 1 - C(4,1)/C(5,1) = 1 - 4/5 = 0.2
        check("pass@1 equals c/n", 0.2, PassAtK.estimate(5, 1, 1), 1e-12);
        // n=5, c=2, k=1: 1 - C(3,1)/C(5,1) = 1 - 3/5 = 0.4
        check("pass@1 with two correct", 0.4, PassAtK.estimate(5, 2, 1), 1e-12);
        // n=5, c=0 -> 0
        check("no correct means zero", 0.0, PassAtK.estimate(5, 0, 1), 1e-12);
        // n=5, c=5 -> 1
        check("all correct means one", 1.0, PassAtK.estimate(5, 5, 1), 1e-12);
        // n=5, c=1, k=5: n-c = 4 < k = 5 -> 1
        check("n-c below k means one", 1.0, PassAtK.estimate(5, 1, 5), 1e-12);
        // n=10, c=1, k=2: 1 - C(9,2)/C(10,2) = 1 - 36/45 = 0.2
        check("pass@2 with one correct", 0.2, PassAtK.estimate(10, 1, 2), 1e-12);
        // n=10, c=5, k=2: 1 - C(5,2)/C(10,2) = 1 - 10/45 = 0.7777...
        check("pass@2 with five correct", 35.0 / 45.0, PassAtK.estimate(10, 5, 2), 1e-12);
        // pass@k must be monotone non-decreasing in k.
        double prev = -1.0;
        boolean monotone = true;
        for (int k = 1; k <= 10; k++) {
            double v = PassAtK.estimate(10, 3, k);
            if (v < prev - 1e-12) monotone = false;
            prev = v;
        }
        check("pass@k is monotone in k", true, monotone);
        // The estimator must be strictly greater than c/n for k > 1 when
        // c is between 0 and n — this is the bias it corrects.
        check("pass@k exceeds the naive c/n", true,
                PassAtK.estimate(10, 1, 5) > 1.0 / 10.0);

        List<int[]> counts = Arrays.asList(new int[]{10, 1}, new int[]{10, 3}, new int[]{10, 10});
        Map<Integer, Double> curve = PassAtK.curve(counts, new int[]{1, 2, 5});
        check("the curve has three points", 3, curve.size());
        check("the curve is monotone", true, curve.get(1) <= curve.get(2) + 1e-12
                && curve.get(2) <= curve.get(5) + 1e-12);
        check("the standard error is positive", true, PassAtK.standardError(counts, 1) > 0.0);
    }

    // =====================================================================
    // Benchmark
    // =====================================================================

    private static void testBenchmark() {
        Verifier exact = new Verifiers.ExactMatchVerifier();
        CapabilityBenchmark b = new CapabilityBenchmark().samplesPerProblem(1);
        b.add(new CapabilityBenchmark.Capability("math", exact)
                .add("#### 1").add("#### 2").add("#### 3"));
        b.add(new CapabilityBenchmark.Capability("code", exact)
                .add("#### a").add("#### b"));

        // The sampler always answers correctly.
        CapabilityBenchmark.Report good = b.run((p, n) -> List.of(p));
        check("the math capability is reported", true, good.get("math") != null);
        check("the macro average is computed", true, good.macroAverage() >= 0.0);
        check("the worst capability is reported", true, good.worstCapability() >= 0.0);
        check("the benchmark lists both capabilities", 2, good.results().size());

        // An empty benchmark is handled.
        CapabilityBenchmark empty = new CapabilityBenchmark();
        CapabilityBenchmark.Report er = empty.run((p, n) -> List.of());
        check("an empty benchmark has a zero macro", 0.0, er.macroAverage(), 1e-12);
    }

    // =====================================================================
    // Guardrail
    // =====================================================================

    private static void testGuardrail() {
        Verifier exact = new Verifiers.ExactMatchVerifier();
        CapabilityBenchmark b = new CapabilityBenchmark();
        b.add(new CapabilityBenchmark.Capability("math", exact)
                .add("#### 1").add("#### 2").add("#### 3").add("#### 4"));
        b.add(new CapabilityBenchmark.Capability("code", exact)
                .add("#### a").add("#### b").add("#### c").add("#### d"));

        // The baseline: everything correct.
        CapabilityBenchmark.Report baseline = b.run((p, n) -> List.of(p));
        check("the baseline is perfect", 1.0, baseline.macroAverage(), 1e-12);

        RegressionGuardrail g = new RegressionGuardrail(
                new RegressionGuardrail.Config().capabilityTolerance(0.02));

        // An identical candidate passes.
        RegressionGuardrail.Verdict ok = g.check(baseline, baseline, 0.0, 0.0);
        check("an identical candidate passes", true, ok.passed());
        check("an identical candidate has no findings", 0, ok.findings().size());

        // A candidate that loses one of four problems drops 25% — a
        // regression.
        CapabilityBenchmark.Report worse = b.run((p, n) -> List.of(p.equals("#### 4") ? "#### 9" : p));
        RegressionGuardrail.Verdict bad = g.check(baseline, worse, 0.0, 0.0);
        check("a dropped capability fails the gate", false, bad.passed());
        check("the regression is reported", true,
                !bad.findings().isEmpty()
                && bad.findings().get(0).kind() == RegressionGuardrail.Violation.CAPABILITY_REGRESSION);
        check("the macro delta is negative", true, bad.macroDelta() < 0.0);

        // A hack rate above the budget fails.
        RegressionGuardrail.Verdict hacked = g.check(baseline, baseline, 0.5, 0.0);
        check("an excessive hack rate fails", false, hacked.passed());
        check("the hack rate is reported", true,
                hacked.findings().stream().anyMatch(f -> f.kind() == RegressionGuardrail.Violation.HACK_RATE_EXCEEDED));

        // The regression list is exposed by the benchmark comparison.
        CapabilityBenchmark.Regression cmp = worse.vs(baseline, 0.02);
        check("the comparison finds the regression", true, !cmp.regressions().isEmpty());
        check("the comparison is not acceptable", false, cmp.acceptable());
    }

    private static void testRewardDivergence() {
        Verifier exact = new Verifiers.ExactMatchVerifier();
        CapabilityBenchmark b = new CapabilityBenchmark();
        b.add(new CapabilityBenchmark.Capability("math", exact)
                .add("#### 1").add("#### 2").add("#### 3").add("#### 4"));

        CapabilityBenchmark.Report baseline = b.run((p, n) -> List.of(p));
        // The capability is flat, but the reward is climbing hard.
        CapabilityBenchmark.Report flat = b.run((p, n) -> List.of(p));

        RegressionGuardrail g = new RegressionGuardrail();
        RegressionGuardrail.Verdict v = g.check(baseline, flat, 0.0, 0.50);
        check("a flat capability with a climbing reward is flagged", false, v.passed());
        check("the divergence is reported", true,
                v.findings().stream().anyMatch(f -> f.kind() == RegressionGuardrail.Violation.REWARD_DIVERGENCE));

        // A reward that grows together with the capability is fine.
        CapabilityBenchmark.Report better = b.run((p, n) -> List.of(p));
        RegressionGuardrail.Verdict fine = g.check(baseline, better, 0.0, 0.0);
        check("a flat reward with a flat capability is fine", true, fine.passed());
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static void check(String name, Object expected, Object actual) {
        check(name, expected, actual, 0.0);
    }

    private static void check(String name, Object expected, Object actual, double tol) {
        checks++;
        boolean ok;
        String detail;
        if (expected instanceof Double && actual instanceof Double) {
            double e = (Double) expected, a = (Double) actual;
            ok = Math.abs(e - a) <= tol + 1e-12;
            detail = String.format("expected=%.8f actual=%.8f diff=%.3e", e, a, Math.abs(e - a));
        } else if (expected instanceof Number && actual instanceof Number) {
            long e = ((Number) expected).longValue(), a = ((Number) actual).longValue();
            ok = e == a;
            detail = "expected=" + e + " actual=" + a;
        } else {
            ok = expected == null ? actual == null : expected.equals(actual);
            detail = "expected=" + expected + " actual=" + actual;
        }
        if (ok) {
            System.out.println("  " + name + "  " + detail + " OK");
        } else {
            failures++;
            System.out.println("  " + name + "  " + detail + " FAILED");
        }
    }
}
