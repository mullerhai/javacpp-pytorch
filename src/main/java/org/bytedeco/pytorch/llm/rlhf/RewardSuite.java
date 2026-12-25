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
import org.bytedeco.pytorch.llm.rlhf.prm.ProcessRewardModel;
import org.bytedeco.pytorch.llm.rlhf.rubric.Rubric;
import org.bytedeco.pytorch.llm.rlhf.rubric.RubricJudge;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifier;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The unified reward suite: composes the whole reward hierarchy into one
 * scoring entry point.
 *
 * <p>The hierarchy, and the reason for its order:</p>
 *
 * <ol>
 *   <li><b>Verifier</b> (RLVR) — deterministic, cheap, unhackable. The
 *       default and the highest-ROI path. <b>Use this first.</b></li>
 *   <li><b>Process reward model</b> — adds step-level credit assignment
 *       and enables inference-time reranking and PROF filtering. Its
 *       strongest documented use is as a <i>selector</i>, not as a direct
 *       reward target.</li>
 *   <li><b>Rubric</b> — the only tier that generalises to open-ended
 *       tasks, where no ground truth exists.</li>
 *   <li><b>Reward hacking detector</b> — a gate applied to all of the
 *       above, because any learned reward can be gamed.</li>
 * </ol>
 *
 * <p>The composition weights are configurable and the final score is a
 * convex combination, so each tier contributes a bounded amount and a
 * miscalibrated tier cannot dominate the gradient.</p>
 */
public final class RewardSuite {

    /**
     * The weights of the reward components.
     */
    public static final class Weights {
        private double verifier = 1.0;
        private double process = 0.0;
        private double rubric = 0.0;
        private double penaltyScale = 1.0;

        /** The weight of the verifier (RLVR) component. */
        public Weights verifier(double v) { this.verifier = v; return this; }

        /** The weight of the process-score component. */
        public Weights process(double v) { this.process = v; return this; }

        /** The weight of the rubric component. */
        public Weights rubric(double v) { this.rubric = v; return this; }

        /** How strongly a hacking penalty reduces the final score. */
        public Weights penaltyScale(double v) { this.penaltyScale = v; return this; }

        public double verifier() { return verifier; }
        public double process() { return process; }
        public double rubric() { return rubric; }
        public double penaltyScale() { return penaltyScale; }

        double total() { return verifier + process + rubric; }
    }

    /**
     * The full breakdown of one evaluation.
     */
    public static final class Evaluation {
        private final double reward;
        private final double verifierScore;
        private final double processScore;
        private final double rubricScore;
        private final double penalty;
        private final boolean outcomeCorrect;
        private final boolean hacked;
        private final int firstErrorIndex;
        private final List<String> notes = new ArrayList<>();

        Evaluation(double reward, double verifierScore, double processScore, double rubricScore,
                  double penalty, boolean outcomeCorrect, boolean hacked, int firstErrorIndex) {
            this.reward = reward;
            this.verifierScore = verifierScore;
            this.processScore = processScore;
            this.rubricScore = rubricScore;
            this.penalty = penalty;
            this.outcomeCorrect = outcomeCorrect;
            this.hacked = hacked;
            this.firstErrorIndex = firstErrorIndex;
        }

        /** The final scalar reward, in [0, 1] after normalisation. */
        public double reward() { return reward; }

        public double verifierScore() { return verifierScore; }
        public double processScore() { return processScore; }
        public double rubricScore() { return rubricScore; }
        public double penalty() { return penalty; }
        public boolean outcomeCorrect() { return outcomeCorrect; }
        public boolean hacked() { return hacked; }
        public int firstErrorIndex() { return firstErrorIndex; }
        public List<String> notes() { return notes; }

        @Override
        public String toString() {
            return String.format("Eval{reward=%.4f, verifier=%.3f, process=%.3f, rubric=%.3f, penalty=%.3f, hacked=%s}",
                    reward, verifierScore, processScore, rubricScore, penalty, hacked);
        }
    }

    private final Verifier verifier;
    private final ProcessRewardModel prm;
    private final Rubric rubric;
    private final RubricJudge judge;
    private final RewardHackDetector hackDetector;
    private final Weights weights;

    public RewardSuite(Verifier verifier, ProcessRewardModel prm, Rubric rubric,
                       RubricJudge judge, RewardHackDetector hackDetector, Weights weights) {
        this.verifier = verifier;
        this.prm = prm;
        this.rubric = rubric;
        this.judge = judge;
        this.hackDetector = hackDetector;
        this.weights = weights;
    }

    /**
     * The minimal suite: a verifier only. This is the recommended starting
     * configuration — RLVR with a programmatic reward.
     */
    public static RewardSuite verifierOnly(Verifier v) {
        return new RewardSuite(v, null, null, null, null, new Weights());
    }

    /**
     * A verifier + PRM suite, which additionally supports PROF filtering.
     */
    public static RewardSuite verifierAndProcess(Verifier v, ProcessRewardModel prm) {
        Weights w = new Weights().verifier(1.0).process(0.3);
        return new RewardSuite(v, prm, null, null, null, w);
    }

    /**
     * A rubric-only suite for open-ended tasks.
     */
    public static RewardSuite rubricOnly(Rubric rubric, RubricJudge judge) {
        Weights w = new Weights().verifier(0.0).rubric(1.0);
        return new RewardSuite(null, null, rubric, judge, null, w);
    }

    /**
     * Evaluates a completion.
     */
    public Evaluation evaluate(String problem, String completion) {
        double vScore = 0.0;
        boolean outcomeCorrect = false;
        if (verifier != null) {
            Verifier.Verdict vd = verifier.verify(problem, completion);
            vScore = vd.reward();
            outcomeCorrect = vd.isCorrect();
        }

        double pScore = 0.0;
        int firstErr = -1;
        if (prm != null) {
            pScore = prm.score(problem, completion);
            firstErr = prm.firstErrorIndex(problem, completion);
        }

        double rScore = 0.0;
        if (rubric != null && judge != null) {
            rScore = rubric.evaluate(judge, problem, completion).score();
        }

        double penalty = 0.0;
        boolean hacked = false;
        if (hackDetector != null) {
            RewardHackDetector.Verdict hv = hackDetector.inspect(completion, problem);
            penalty = hv.penalty();
            hacked = hv.isHacked();
        }

        double total = weights.total();
        double combined = total <= 0 ? 0.0
                : (weights.verifier() * vScore
                 + weights.process() * pScore
                 + weights.rubric() * rScore) / total;

        // A hacked completion gets a hard penalty: the reward is scaled
        // down by the penalty rather than merely shifted, so a severe hack
        // drives the reward towards zero.
        double reward = combined * (1.0 - Math.min(1.0, weights.penaltyScale() * penalty));
        reward = Math.max(0.0, Math.min(1.0, reward));

        return new Evaluation(reward, vScore, pScore, rScore, penalty,
                outcomeCorrect, hacked, firstErr);
    }

    /**
     * Builds a PROF sample from this evaluation, for use with
     * {@link ProcessOutcomeFilter}.
     */
    public ProcessOutcomeFilter.Sample toSample(String problem, String completion, Evaluation e) {
        return new ProcessOutcomeFilter.Sample(problem, completion, e.outcomeCorrect(),
                e.processScore(), e.firstErrorIndex(), e.reward());
    }

    /**
     * Adapts this suite to the TRL {@code RewardFunc} shape.
     */
    public org.bytedeco.pytorch.llm.trl.RewardFunc toRewardFunc() {
        return (prompt, completion, row) -> evaluate(prompt, completion).reward();
    }

    /**
     * A summary of the evaluation, for logging.
     */
    public static Map<String, Object> toMap(Evaluation e) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("reward", e.reward());
        m.put("verifier", e.verifierScore());
        m.put("process", e.processScore());
        m.put("rubric", e.rubricScore());
        m.put("penalty", e.penalty());
        m.put("hacked", e.hacked());
        m.put("firstErrorIndex", e.firstErrorIndex());
        return m;
    }
}
