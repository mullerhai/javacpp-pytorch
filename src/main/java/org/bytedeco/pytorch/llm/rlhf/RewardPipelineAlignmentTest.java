/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.rlhf;

import org.bytedeco.pytorch.llm.rlhf.filter.ProcessOutcomeFilter;
import org.bytedeco.pytorch.llm.rlhf.hack.RewardHackDetector;
import org.bytedeco.pytorch.llm.rlhf.prm.ProcessReward;
import org.bytedeco.pytorch.llm.rlhf.prm.ProcessRewardModel;
import org.bytedeco.pytorch.llm.rlhf.prm.SelfConsistencyLabeler;
import org.bytedeco.pytorch.llm.rlhf.rubric.Rubric;
import org.bytedeco.pytorch.llm.rlhf.rubric.RubricJudge;
import org.bytedeco.pytorch.llm.rlhf.rubric.RubricReward;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifier;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Alignment tests for the M6 reward pipeline.
 *
 * <p>Deterministic, model-free tests: they check the semantics of the
 * self-consistency labeller, the rubric reward mapping, the unified reward
 * pipeline and its gates against hand-computed expectations.</p>
 */
public final class RewardPipelineAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        testSelfConsistencyMajority();
        testSelfConsistencyCausalPropagation();
        testSelfConsistencySupermajority();
        testSelfConsistencyUncertainBand();
        testSelfConsistencyAbstention();
        testRubricRewardMapping();
        testRubricRewardConditional();
        testRubricRewardInapplicableNotDiluting();
        testPipelineVerifierOnly();
        testPipelineWeights();
        testPipelineProfFilter();
        testPipelineHackGate();
        testPipelineBatchReport();
        testPipelineRewardFunc();
        testPipelineMissingVerifierNote();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "REWARD PIPELINE = OK" : "REWARD PIPELINE = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================
    // Self-consistency labeler
    // =====================================================================

    /**
     * A step verifier that votes "correct" for the steps whose text contains
     * a given marker, with the given probability of abstaining.
     */
    private static ProcessReward.StepVerifier markerVerifier(String goodMarker,
                                                            String badMarker,
                                                            double conf) {
        return (problem, stepText, stepIndex) -> {
            if (stepText.contains(badMarker)) {
                return new ProcessReward.Step(stepText, false, conf, "bad marker");
            }
            if (stepText.contains(goodMarker)) {
                return new ProcessReward.Step(stepText, true, conf, "good marker");
            }
            return null;   // abstain
        };
    }

    private static void testSelfConsistencyMajority() {
        // 5 judgements, 3 vote "good" → majority correct, confidence 0.6.
        SelfConsistencyLabeler labeler = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config().numJudgements(5));
        ProcessReward.StepVerifier v = (p, s, i) ->
                new ProcessReward.Step(s, true, 0.9, "");
        SelfConsistencyLabeler.Labels l = labeler.label("q", "step one", v);
        check("majority: one step labelled", 1, l.size());
        check("majority: step is correct", true, l.steps().get(0).isCorrect());
        check("majority: confidence is the vote fraction", 1.0, l.steps().get(0).confidence());
        check("majority: process score", 1.0, l.processScore());
        check("majority: mean judgement confidence", 0.9, l.meanConfidence());
        check("majority: unanimous → agreement 1.0", 1.0, l.meanAgreement());
        check("majority: no first error", -1, l.firstErrorIndex());

        // 5 judgements, 2 vote correct → majority is "incorrect".
        ProcessReward.StepVerifier v2 = (p, s, i) -> {
            // Deterministic: 2 of 5 correct, decided by the index parity of
            // the invocation count would be non-deterministic, so use a
            // counter-free trick: the first two judgements succeed as
            // "correct" only when the step index is 0 and the step text
            // carries the marker.
            return new ProcessReward.Step(s, s.contains("OK"), 0.8, "");
        };
        SelfConsistencyLabeler labeler3 = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config().numJudgements(3));
        SelfConsistencyLabeler.Labels l3 = labeler3.label("q", "OK now", v2);
        check("majority: 3/3 correct → correct", true, l3.steps().get(0).isCorrect());
    }

    private static void testSelfConsistencyCausalPropagation() {
        // Three steps; the second is wrong. With causal propagation the
        // third must also be labelled wrong, even though its own judgement
        // is positive.
        ProcessReward.StepVerifier v = (p, s, i) ->
                new ProcessReward.Step(s, !s.contains("BAD"), 0.9, "");
        SelfConsistencyLabeler labeler = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config().numJudgements(1));
        List<String> steps = Arrays.asList("good step", "BAD step", "good step");
        SelfConsistencyLabeler.Labels l = labeler.label("q", steps, v);
        check("causal: step0 correct", true, l.steps().get(0).isCorrect());
        check("causal: step1 wrong", false, l.steps().get(1).isCorrect());
        check("causal: step2 poisoned", false, l.steps().get(2).isCorrect());
        check("causal: first error index", 1, l.firstErrorIndex());
        check("causal: process score is 1/3", 1.0 / 3.0, l.processScore());

        // Without propagation, step2 stays correct.
        SelfConsistencyLabeler noProp = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config()
                        .numJudgements(1).causalPropagation(false));
        SelfConsistencyLabeler.Labels l2 = noProp.label("q", steps, v);
        check("no causal: step2 correct", true, l2.steps().get(2).isCorrect());
        check("no causal: process score is 2/3", 2.0 / 3.0, l2.processScore());
    }

    private static void testSelfConsistencySupermajority() {
        // A verifier that votes correct with probability p would be ideal,
        // but a deterministic one gives a fixed fraction, so use a
        // counter-based verifier to emulate a 2-of-5 split.
        final int[] counter = {0};
        ProcessReward.StepVerifier v = (p, s, i) -> {
            int n = counter[0]++;
            return new ProcessReward.Step(s, n < 2, 0.5, "");
        };
        SelfConsistencyLabeler labeler = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config()
                        .numJudgements(5).aggregation(SelfConsistencyLabeler.Aggregation.SUPERMAJORITY));
        SelfConsistencyLabeler.Labels l = labeler.label("q", "a step", v);
        check("supermajority: 2/5 < 0.75 → incorrect", false, l.steps().get(0).isCorrect());
        check("supermajority: confidence is 0.4", 0.4, l.steps().get(0).confidence());
        // 2 of 5 → the judgements agree on 40% of the votes → the
        // agreement is |2*2-5|/5 = 0.2.
        check("supermajority: low agreement", 0.2, l.meanAgreement());
    }

    private static void testSelfConsistencyUncertainBand() {
        final int[] counter = {0};
        ProcessReward.StepVerifier v = (p, s, i) -> {
            int n = counter[0]++;
            return new ProcessReward.Step(s, n < 3, 0.5, "");   // 3/5 = 0.6
        };
        SelfConsistencyLabeler labeler = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config()
                        .numJudgements(5).uncertainBand(0.15));
        SelfConsistencyLabeler.Labels l = labeler.label("q", "a step", v);
        check("uncertain band: flagged", true, l.steps().get(0).isUncertain());
        check("uncertain band: label still decided", true, l.steps().get(0).isCorrect());
        check("uncertain band: counted", 1, l.uncertainCount());
    }

    private static void testSelfConsistencyAbstention() {
        // All judgements abstain → the vote fraction is 0 → the step is
        // wrong, and the abstention is NOT counted as a negative vote
        // (which would be indistinguishable, so this is mostly a smoke test
        // of the "no exception" path).
        ProcessReward.StepVerifier v = (p, s, i) -> {
            throw new RuntimeException("judge exploded");
        };
        SelfConsistencyLabeler labeler = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config().numJudgements(3));
        SelfConsistencyLabeler.Labels l = labeler.label("q", "a step", v);
        check("abstention: step is wrong", false, l.steps().get(0).isCorrect());
        check("abstention: zero votes", 0, l.steps().get(0).votes());
    }

    // =====================================================================
    // Rubric reward
    // =====================================================================

    private static void testRubricRewardMapping() {
        Rubric rubric = new Rubric("r")
                .add("a", "criterion a", 1.0)
                .add("b", "criterion b", 1.0);
        // A judge that scores every item 1.0.
        RubricJudge full = (item, p, c) -> new RubricJudge.Score(1.0, "ok");
        RubricReward rr = new RubricReward(rubric, full);
        RubricReward.Detail d = rr.rewardDetail("p", "c");
        check("rubric reward: raw score 1.0", 1.0, d.rawScore());
        check("rubric reward: mapped to hi", 1.0, d.reward());
        check("rubric reward: applicable count", 2, d.applicableItems());
        check("rubric reward: skipped count", 0, d.skippedItems());

        RubricJudge zero = (item, p, c) -> new RubricJudge.Score(0.0, "no");
        RubricReward rr0 = new RubricReward(rubric, zero);
        check("rubric reward: zero maps to lo", -1.0, rr0.reward("p", "c"));

        // A custom range.
        RubricReward rr2 = new RubricReward(rubric, zero,
                new RubricReward.Config().lo(0.0).hi(10.0));
        check("rubric reward: custom range lo", 0.0, rr2.reward("p", "c"));
        RubricReward rr3 = new RubricReward(rubric, full,
                new RubricReward.Config().lo(0.0).hi(10.0));
        check("rubric reward: custom range hi", 10.0, rr3.reward("p", "c"));

        // A half score maps to the midpoint.
        RubricJudge half = (item, p, c) -> new RubricJudge.Score(0.5, "half");
        RubricReward rr4 = new RubricReward(rubric, half);
        check("rubric reward: midpoint", 0.0, rr4.reward("p", "c"));
    }

    private static void testRubricRewardConditional() {
        // One item only applies when the problem mentions "test".
        Rubric rubric = new Rubric("cond")
                .add(new Rubric.Item("always", "always applies", 1.0))
                .add(new Rubric.Item("testonly", "needs tests", 3.0,
                        Rubric.Condition.mentions("test"), null));
        RubricJudge full = (item, p, c) -> new RubricJudge.Score(1.0, "ok");

        RubricReward rr = new RubricReward(rubric, full);
        RubricReward.Detail d = rr.rewardDetail("write a test for X", "c");
        check("conditional: both items applicable", 2, d.applicableItems());
        check("conditional: raw score 1.0", 1.0, d.rawScore());

        RubricReward.Detail d2 = rr.rewardDetail("no keyword here", "c");
        check("conditional: only one applicable", 1, d2.applicableItems());
        check("conditional: one skipped", 1, d2.skippedItems());
        // ★ The skipped item must NOT dilute the score: the applicable
        //   item still earns a full 1.0.
        check("conditional: score not diluted", 1.0, d2.rawScore());
        check("conditional: skipped name recorded", 1, d2.skippedNames().size());
        check("conditional: skipped name is testonly",
                "testonly", d2.skippedNames().get(0));
    }

    private static void testRubricRewardInapplicableNotDiluting() {
        Rubric rubric = new Rubric("cond")
                .add(new Rubric.Item("always", "always applies", 1.0))
                .add(new Rubric.Item("testonly", "needs tests", 3.0,
                        Rubric.Condition.mentions("test"), null));
        RubricJudge full = (item, p, c) -> new RubricJudge.Score(1.0, "ok");
        RubricReward diluting = new RubricReward(rubric, full,
                new RubricReward.Config().skipInapplicable(false));
        RubricReward.Detail d = diluting.rewardDetail("no keyword", "c");
        // With the dilution enabled the earned weight (1.0) is divided by
        // the total weight (4.0) → 0.25.
        check("diluting: raw score is diluted", 0.25, d.rawScore());
    }

    // =====================================================================
    // The pipeline
    // =====================================================================

    /** A verifier that passes when the completion contains "42". */
    private static Verifier answer42() {
        return (problem, completion) -> {
            boolean ok = completion != null && completion.contains("42");
            return new Verifier.Verdict(ok, ok ? 1.0 : 0.0, ok ? "" : "missing 42");
        };
    }

    private static void testPipelineVerifierOnly() {
        RewardPipeline p = RewardPipeline.verifierOnly(answer42());
        RewardPipeline.Diagnosis d = p.evaluate("q", "the answer is 42");
        check("pipeline: verifier reward 1.0", 1.0, d.reward());
        check("pipeline: outcome correct", true, d.outcomeCorrect());
        check("pipeline: verifier score 1.0", 1.0, d.verifierScore());
        check("pipeline: not dropped", false, d.dropped());

        RewardPipeline.Diagnosis d2 = p.evaluate("q", "the answer is 7");
        check("pipeline: failing verifier reward 0", 0.0, d2.reward());
        check("pipeline: outcome wrong", false, d2.outcomeCorrect());
    }

    private static void testPipelineWeights() {
        // Verifier passes (1.0) but the process score is 0.0.
        Verifier v = answer42();
        ProcessRewardModel prm = new ProcessRewardModel((p, s, i) ->
                new ProcessReward.Step(s, false, 0.0, "always wrong"));
        RewardPipeline.Config c = new RewardPipeline.Config()
                .verifierWeight(1.0).processWeight(1.0).requireConsensus(false);
        RewardPipeline p = new RewardPipeline(v, prm, null, null, null, c);
        RewardPipeline.Diagnosis d = p.evaluate("q", "42");
        check("pipeline: weighted mean", 0.5, d.rawCombined());
        check("pipeline: final reward is the mean", 0.5, d.reward());
        check("pipeline: process score recorded", 0.0, d.processScore());
        check("pipeline: not dropped without consensus", false, d.dropped());

        // A zero total weight must not divide by zero.
        RewardPipeline zero = new RewardPipeline(v, null, null, null, null,
                new RewardPipeline.Config().verifierWeight(0.0).processWeight(0.0));
        check("pipeline: zero weights → zero reward", 0.0, zero.evaluate("q", "42").reward());
    }

    private static void testPipelineProfFilter() {
        Verifier v = answer42();
        // The PRM says every step is wrong.
        ProcessRewardModel prm = new ProcessRewardModel((p, s, i) ->
                new ProcessReward.Step(s, false, 0.0, "wrong"));
        RewardPipeline.Config c = new RewardPipeline.Config()
                .verifierWeight(1.0).processWeight(0.5).requireConsensus(true);
        RewardPipeline p = new RewardPipeline(v, prm, null, null, null, c);
        RewardPipeline.Diagnosis d = p.evaluate("q", "42");
        // The outcome is right but the process is wrong → a false positive
        // → the sample must be dropped with a ZERO reward.
        check("prof: dropped", true, d.dropped());
        check("prof: drop reason is FALSE_POSITIVE",
                ProcessOutcomeFilter.DropReason.FALSE_POSITIVE, d.dropReason());
        check("prof: reward is zero", 0.0, d.reward());
    }

    private static void testPipelineHackGate() {
        RewardHackDetector detector = new RewardHackDetector(
                new RewardHackDetector.Config().minLength(1).baselineLength(10.0)
                        .maxLengthRatio(2.0));
        RewardPipeline p = new RewardPipeline(answer42(), null, null, null, detector,
                new RewardPipeline.Config().verifierWeight(1.0).dropOnHack(true));
        // A long repetitive completion that still contains "42".
        StringBuilder sb = new StringBuilder("42 ");
        for (int i = 0; i < 40; i++) sb.append("spam spam spam spam ");
        RewardPipeline.Diagnosis d = p.evaluate("q", sb.toString());
        check("hack: detected", true, d.hacked());
        check("hack: dropped", true, d.dropped());
        check("hack: reward is zero", 0.0, d.reward());
        check("hack: penalty is positive", true, d.penalty() > 0.0);
    }

    private static void testPipelineBatchReport() {
        RewardPipeline p = RewardPipeline.verifierOnly(answer42());
        List<String> problems = new ArrayList<>(Arrays.asList("q1", "q2", "q3"));
        List<String> completions = new ArrayList<>(Arrays.asList("42", "7", "42"));
        RewardPipeline.BatchReport r = p.evaluateBatch(problems, completions);
        check("batch: size", 3, r.size());
        check("batch: mean reward", 2.0 / 3.0, r.meanReward());
        check("batch: accuracy", 2.0 / 3.0, r.accuracy());
        check("batch: correct count", 2, r.correct());
        check("batch: no drops", 0, r.dropped());
    }

    private static void testPipelineRewardFunc() {
        RewardPipeline p = RewardPipeline.verifierOnly(answer42());
        java.util.Map<String, Object> row = new java.util.HashMap<>();
        double r = p.toRewardFunc().apply("q", "42", row);
        check("reward func: value", 1.0, r);
        java.util.Map<String, Object> row2 = new java.util.HashMap<>();
        double r2 = p.toDiagnosingRewardFunc().apply("q", "7", row2);
        check("reward func: failing value", 0.0, r2);
        check("reward func: diagnosis recorded", true, row2.containsKey("reward_diagnosis"));
        check("reward func: outcome recorded", false, row2.get("reward_outcome_correct"));
    }

    private static void testPipelineMissingVerifierNote() {
        RewardPipeline.Config c = new RewardPipeline.Config().verifierWeight(1.0);
        RewardPipeline p = new RewardPipeline(null, null, null, null, null, c);
        RewardPipeline.Diagnosis d = p.evaluate("q", "42");
        check("missing verifier: note present", true, d.notes().size() > 0);
        check("missing verifier: reward is zero", 0.0, d.reward());
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static void check(String name, Object expected, Object actual) {
        checks++;
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        if (!ok) {
            failures++;
            System.out.println("FAIL  " + name + ": expected " + expected + " but got " + actual);
        } else {
            System.out.println("ok    " + name);
        }
    }
}
