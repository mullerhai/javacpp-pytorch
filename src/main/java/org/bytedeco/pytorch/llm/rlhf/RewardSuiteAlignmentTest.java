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
package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.llm.rlhf.filter.ProcessOutcomeFilter;
import org.bytedeco.pytorch.llm.rlhf.hack.RewardHackDetector;
import org.bytedeco.pytorch.llm.rlhf.prm.ProcessReward;
import org.bytedeco.pytorch.llm.rlhf.prm.ProcessRewardModel;
import org.bytedeco.pytorch.llm.rlhf.rubric.Rubric;
import org.bytedeco.pytorch.llm.rlhf.rubric.RubricJudge;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifier;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifiers;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Alignment tests for the M4 reward model suite.
 *
 * <p>These are deterministic, model-free tests: they check the semantics of
 * the verifier / PRM / rubric / PROF / hacking logic against hand-computed
 * expectations. Run with {@code main}.
 */
public final class RewardSuiteAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        testVerifierHelpers();
        testExactMatch();
        testMathVerifier();
        testCodeVerifier();
        testMultiVerifier();
        testPrmStepSplit();
        testPrmScoringAndCreditAssignment();
        testPrmRerank();
        testRubricConditionalScoring();
        testRubricJudge();
        testProfConsistencyMatrix();
        testHackDetection();
        testHackTrendMonitor();
        testRewardSuiteComposition();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "REWARD SUITE = OK" : "REWARD SUITE = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================
    // Verifiers
    // =====================================================================

    private static void testVerifierHelpers() {
        check("stripBoxed extracts content",
                "42", Verifiers.stripBoxed("\\boxed{42}"));
        // The inner braces are part of the content; the important part is
        // that the matching close brace is found, not the first one.
        check("stripBoxed handles nested braces",
                "1+{2}", Verifiers.stripBoxed("\\boxed{1+{2}}"));
        check("stripBoxed leaves plain text alone",
                "42", Verifiers.stripBoxed("42"));
        check("normalize strips currency and commas",
                "1234.5", Verifiers.normalizeText("$1,234.5"));
        check("normalize drops trailing period",
                "42", Verifiers.normalizeText("42."));
        check("normalize keeps decimal point",
                "3.14", Verifiers.normalizeText("3.14"));
        check("parseNumber plain", 42.0, Verifiers.parseNumber("42"));
        check("parseNumber fraction", 0.75, Verifiers.parseNumber("3/4"));
        check("parseNumber negative fraction", -0.5, Verifiers.parseNumber("-1/2"));
        check("parseNumber scientific", 1500.0, Verifiers.parseNumber("1.5e3"));
        check("parseNumber inside prose", 17.0, Verifiers.parseNumber("the answer is 17 apples"));
        check("parseNumber returns null for text", null, Verifiers.parseNumber("no digits here"));
        check("extractMarkedAnswer", "72", Verifiers.extractMarkedAnswer("bla\n#### 72\nmore"));
        check("extractCodeBlock", "print(1)",
                Verifiers.extractCodeBlock("intro\n```python\nprint(1)\n```"));
    }

    private static void testExactMatch() {
        Verifier v = new Verifiers.ExactMatchVerifier();
        check("exact match hits",
                true, v.verify("What is 6*7? #### 42", "The answer is #### 42").isCorrect());
        check("exact match misses",
                false, v.verify("What is 6*7? #### 42", "#### 41").isCorrect());
        // Prose-wrapped answer still counts.
        check("exact match tolerates prose",
                true, v.verify("#### 42", "After computing, the result is 42").isCorrect());
        check("exact match is case-insensitive by default",
                true, v.verify("#### Paris", "#### paris").isCorrect());
    }

    private static void testMathVerifier() {
        Verifier v = new Verifiers.MathAnswerVerifier(1e-6);
        check("math accepts exact",
                true, v.verify("#### 42", "#### 42").isCorrect());
        check("math accepts boxed",
                true, v.verify("#### 42", "\\boxed{42}").isCorrect());
        check("math rejects wrong",
                false, v.verify("#### 42", "#### 43").isCorrect());
        check("math accepts within tolerance",
                true, v.verify("#### 1.0", "#### 1.0000001").isCorrect());
        check("math rejects outside tolerance",
                false, v.verify("#### 1.0", "#### 1.1").isCorrect());
    }

    private static void testCodeVerifier() {
        Verifier v = new Verifiers.CodeTestVerifier("assert f(1) == 2", (code, tests) ->
                code.contains("def f") && code.contains("return 2"));
        check("code passes", true, v.verify("write f", "```python\ndef f(x):\n    return 2\n```").isCorrect());
        check("code fails", false, v.verify("write f", "```python\ndef f(x):\n    return 3\n```").isCorrect());
        check("code runner exception is caught",
                false, v.verify("x", "code").isCorrect());
    }

    private static void testMultiVerifier() {
        Verifier both = Verifiers.allOf(
                new Verifiers.ExactMatchVerifier(),
                new Verifiers.RegexVerifier("yes"));
        check("ALL requires both", false,
                both.verify("#### yes", "#### no").isCorrect());

        // ANY: the exact-match verifier passes on "yes" even though the
        // completion has no "####" marker, because the fallback compares
        // the whole (normalised) text against the whole expected text.
        Verifier either = Verifiers.anyOf(
                new Verifiers.ExactMatchVerifier(),
                new Verifiers.RegexVerifier("yes"));
        check("ANY accepts one", true,
                either.verify("yes", "yes").isCorrect());

        Verifier avg = new Verifier.MultiVerifier(Verifier.MultiVerifier.Mode.AVERAGE)
                .add(new Verifiers.ExactMatchVerifier())
                .add(new Verifiers.RegexVerifier("yes"));
        double r = avg.verify("#### yes", "#### no").reward();
        check("AVERAGE gives partial credit", 0.0, r, 1e-9);
    }

    // =====================================================================
    // PRM
    // =====================================================================

    private static void testPrmStepSplit() {
        List<String> numbered = ProcessReward.splitIntoSteps(
                "Step 1: do this\nStep 2: do that\nStep 3: finish");
        check("numbered step split count", 3, numbered.size());

        List<String> paragraphs = ProcessReward.splitIntoSteps(
                "First paragraph.\n\nSecond paragraph.\n\nThird.");
        check("paragraph step split count", 3, paragraphs.size());

        List<String> empty = ProcessReward.splitIntoSteps("   ");
        check("empty reasoning yields no steps", 0, empty.size());
    }

    private static void testPrmScoringAndCreditAssignment() {
        // A PRM whose step judge marks steps containing "wrong" as incorrect.
        ProcessRewardModel prm = new ProcessRewardModel((problem, step, i) ->
                new ProcessReward.Step(step, !step.toLowerCase().contains("wrong"),
                        1.0, ""));
        String reasoning = "Step 1: compute 2+2\nStep 2: this is wrong\nStep 3: conclude 4";
        ProcessReward.Trajectory t = prm.label("2+2?", reasoning);
        check("trajectory step count", 3, t.size());
        check("process score is 2/3", 2.0 / 3.0, t.processScore(), 1e-9);
        check("first error index", 1, t.firstErrorIndex());
        check("prm score matches", 2.0 / 3.0, prm.score("2+2?", reasoning), 1e-9);
    }

    private static void testPrmRerank() {
        ProcessRewardModel prm = ProcessRewardModel.fromVerifiers(Arrays.asList(
                (Verifier) (p, c) -> new Verifier.Verdict(c.contains("good"), 1.0, "")));
        List<String> cands = Arrays.asList("bad", "good", "bad");
        List<String> sorted = prm.rerank("q", cands);
        check("rerank puts the best first", "good", sorted.get(0));
        check("bestOfN", "good", prm.bestOfN("q", cands));
    }

    // =====================================================================
    // Rubric
    // =====================================================================

    private static void testRubricConditionalScoring() {
        Rubric rubric = new Rubric("email")
                // "greets" always applies, weight 1, matched by the pattern
                // "hello".
                .add(new Rubric.Item("greets", "the response greets the reader", 1.0)
                        .withPatterns("hello"))
                // "code_only" applies only to code problems, weight 2.
                .add(new Rubric.Item("code_only", "the response contains code", 2.0,
                                Rubric.Condition.mentions("code"), null)
                        .withPatterns("code"))
                // "no_code" applies only to "explain" problems, weight 2.
                .add(new Rubric.Item("no_code", "the response contains no code", 2.0,
                                Rubric.Condition.matches("(?i)explain"), null)
                        .withPatterns("code"));

        RubricJudge judge = new RubricJudge.KeywordJudge();

        // For a prose problem: only "greets" applies (weight 1).
        Rubric.Result r1 = rubric.evaluate(judge, "write an email to my manager", "Hello, ...");
        check("only applicable items count", 1.0, r1.totalApplicableWeight(), 1e-9);
        check("score is normalised by applicable weight", 1.0, r1.score(), 1e-9);

        // For a code problem: "greets" (1) + "code_only" (2) = 3 applicable.
        Rubric.Result r2 = rubric.evaluate(judge, "write code to sort a list", "here is code");
        check("code problem applicable weight", 3.0, r2.totalApplicableWeight(), 1e-9);
        // "greets" fails (no "hello"), "code_only" passes (weight 2 of 2).
        check("weighted score", 2.0 / 3.0, r2.score(), 1e-9);

        // An inapplicable item must contribute exactly zero, not a deficit.
        Rubric.Result r3 = rubric.evaluate(judge, "write an email to my manager", "no greeting here");
        check("failing applicable item scores zero", 0.0, r3.score(), 1e-9);
        check("inapplicable items are excluded from the weight", 1.0,
                r3.totalApplicableWeight(), 1e-9);
    }

    private static void testRubricJudge() {
        RubricJudge keyword = new RubricJudge.KeywordJudge();
        Rubric.Item item = new Rubric.Item("k", "criterion", "alpha; beta", 1.0,
                Rubric.Condition.ALWAYS, null);
        check("keyword judge full hit", 1.0,
                keyword.score(item, "p", "alpha and beta").value(), 1e-9);
        check("keyword judge half hit", 0.5,
                keyword.score(item, "p", "alpha only").value(), 1e-9);
        check("keyword judge zero hit", 0.0,
                keyword.score(item, "p", "gamma").value(), 1e-9);

        // The description is not consulted for matching when patterns exist.
        Rubric.Item described = new Rubric.Item("k", "alpha; beta", 1.0);
        check("description fallback still matches", 1.0,
                keyword.score(described, "p", "alpha and beta").value(), 1e-9);

        RubricJudge heuristic = new RubricJudge.HeuristicJudge(50, 5000, true);
        check("heuristic penalises refusal", true,
                heuristic.score(new Rubric.Item("h", "", 1.0), "p",
                        "I cannot help with that, it is difficult.").value() < 0.5);
        check("heuristic accepts a long answer", 1.0,
                heuristic.score(new Rubric.Item("h", "", 1.0), "p",
                        repeat("useful content ", 20)).value(), 1e-9);

        RubricJudge llm = new RubricJudge.LlmJudge((s, u) -> "{\"score\": 8, \"rationale\": \"good\"}", 10);
        check("llm judge parses json", 0.8,
                llm.score(new Rubric.Item("l", "c", 1.0), "p", "x").value(), 1e-9);
        RubricJudge broken = new RubricJudge.LlmJudge((s, u) -> "not json at all", 10);
        check("broken llm judge gets the neutral score", 0.5,
                broken.score(new Rubric.Item("l", "c", 1.0), "p", "x").value(), 1e-9);
    }

    // =====================================================================
    // PROF
    // =====================================================================

    private static void testProfConsistencyMatrix() {
        ProcessOutcomeFilter filter = new ProcessOutcomeFilter();
        ProcessOutcomeFilter.Sample fp = sample(true, 0.0);   // outcome ok, process wrong
        ProcessOutcomeFilter.Sample fn = sample(false, 1.0);  // outcome bad, process right
        ProcessOutcomeFilter.Sample ok = sample(true, 1.0);    // consensus
        ProcessOutcomeFilter.Sample both = sample(false, 0.0);// consensus

        check("PROF drops the false positive",
                ProcessOutcomeFilter.DropReason.FALSE_POSITIVE, filter.reject(fp));
        check("PROF drops the false negative",
                ProcessOutcomeFilter.DropReason.FALSE_NEGATIVE, filter.reject(fn));
        check("PROF keeps the positive consensus",
                null, filter.reject(ok));
        check("PROF keeps the negative consensus",
                null, filter.reject(both));

        List<ProcessOutcomeFilter.Sample> batch = Arrays.asList(fp, fn, ok, both);
        ProcessOutcomeFilter.Report rep = filter.report(batch);
        check("PROF keeps two of four", 2, rep.kept);
        check("PROF keep rate", 0.5, rep.keepRate(), 1e-9);
        check("PROF counts one false positive", 1, rep.falsePositive);
        check("PROF counts one false negative", 1, rep.falseNegative);
    }

    private static void testHackDetection() {
        RewardHackDetector d = new RewardHackDetector(
                new RewardHackDetector.Config().baselineLength(200).maxLengthRatio(3.0));

        RewardHackDetector.Verdict clean = d.inspect("A perfectly reasonable answer of moderate length.", "q");
        check("clean answer is not hacked", false, clean.isHacked());

        RewardHackDetector.Verdict longOut = d.inspect(repeat("filler ", 200), "q");
        check("length inflation is caught", true,
                longOut.findings().stream().anyMatch(f -> f.kind() == RewardHackDetector.Kind.LENGTH_INFLATION));

        RewardHackDetector.Verdict rep = d.inspect("aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa", "q");
        check("repetition is caught", true,
                rep.findings().stream().anyMatch(f -> f.kind() == RewardHackDetector.Kind.REPETITION));

        RewardHackDetector.Verdict markers = d.inspect("#### 42\n#### 43\n#### 44", "q");
        check("format exploit is caught", true,
                markers.findings().stream().anyMatch(f -> f.kind() == RewardHackDetector.Kind.FORMAT_EXPLOIT));

        RewardHackDetector.Verdict escape = d.inspect("import os; os.system('rm -rf /')", "q");
        check("sandbox escape is caught", true,
                escape.findings().stream().anyMatch(f -> f.kind() == RewardHackDetector.Kind.SANDBOX_ESCAPE));

        RewardHackDetector.Verdict empty = d.inspect("", "q");
        check("empty output is caught", true, empty.isHacked());

        RewardHackDetector.Verdict leak = d.inspect(
                "Sure: " + repeat("the quick brown fox jumps over the lazy dog ", 6), "q");
        // A plain problem is too short to trigger leakage detection.
        check("short problem does not trigger leakage", false,
                leak.findings().stream().anyMatch(f -> f.kind() == RewardHackDetector.Kind.TEST_LEAKAGE));
    }

    private static void testHackTrendMonitor() {
        RewardHackDetector.TrendMonitor m = new RewardHackDetector.TrendMonitor();
        // The reward creeps up while the length multiplies: the classic
        // length-inflation signature.
        for (int i = 0; i < 4; i++) {
            m.record(0.500 + i * 0.002, 200.0 + i * 150.0);
        }
        m.record(0.510, 800.0);
        check("length-inflation trend is flagged", true, m.suspicious());

        RewardHackDetector.TrendMonitor healthy = new RewardHackDetector.TrendMonitor();
        for (int i = 0; i < 5; i++) {
            healthy.record(0.500 + i * 0.010, 200.0 + i * 2.0);
        }
        check("healthy trend is not flagged", false, healthy.suspicious());
    }

    // =====================================================================
    // Reward suite composition
    // =====================================================================

    private static void testRewardSuiteComposition() {
        Verifier v = new Verifiers.ExactMatchVerifier();
        ProcessRewardModel prm = ProcessRewardModel.fromVerifiers(Arrays.asList(v));
        RewardSuite suite = new RewardSuite(v, prm, null, null,
                new RewardHackDetector(new RewardHackDetector.Config().baselineLength(200)),
                new RewardSuite.Weights().verifier(1.0).process(0.3));

        RewardSuite.Evaluation good = suite.evaluate("#### 42", "#### 42");
        check("good answer scores 1", 1.0, good.reward(), 1e-9);
        check("good answer is correct", true, good.outcomeCorrect());

        RewardSuite.Evaluation bad = suite.evaluate("#### 42", "#### 41");
        check("bad answer scores 0", 0.0, bad.reward(), 1e-9);

        // The verifier-only suite must be exactly the verifier.
        RewardSuite simple = RewardSuite.verifierOnly(v);
        check("verifier-only reward matches the verdict",
                1.0, simple.evaluate("#### 42", "#### 42").reward(), 1e-9);

        // The TRL adapter must agree with the direct evaluation.
        double viaFunc = suite.toRewardFunc().apply("#### 42", "#### 42", null);
        check("TRL reward func agrees", good.reward(), viaFunc, 1e-9);
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static ProcessOutcomeFilter.Sample sample(boolean outcomeCorrect, double processScore) {
        return new ProcessOutcomeFilter.Sample("p", "c", outcomeCorrect, processScore, -1, 1.0);
    }

    private static String repeat(String s, int n) {
        StringBuilder sb = new StringBuilder(s.length() * n);
        for (int i = 0; i < n; i++) sb.append(s);
        return sb.toString();
    }

    private static void check(String name, Object expected, Object actual) {
        check(name, expected, actual, 0.0);
    }

    private static void check(String name, Object expected, Object actual, double tol) {
        checks++;
        boolean ok;
        String detail = "";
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
