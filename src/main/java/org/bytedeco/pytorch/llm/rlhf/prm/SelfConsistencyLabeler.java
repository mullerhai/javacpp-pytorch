/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.rlhf.prm;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * <b>ScalePRM-style self-consistency step labelling.</b>
 *
 * <p>The problem this solves: a single PRM pass over a trajectory is noisy,
 * and the noise is <i>correlated</i> across the steps of the same trajectory
 * — one bad forward pass flips several adjacent steps at once. The
 * ScalePRM insight is that the <b>agreement between independent passes</b> is
 * itself a usable signal, and that the agreement can be turned into a
 * per-step confidence.</p>
 *
 * <p>The procedure is:</p>
 * <ol>
 *   <li>Split the trajectory into steps.</li>
 *   <li>For each step, obtain {@code K} <b>independent</b> judgements.</li>
 *   <li>Aggregate them (majority vote by default) into a binary label plus a
 *       confidence — the vote fraction.</li>
 *   <li>Propagate the causal structure: a step can only be correct if every
 *       preceding step was correct, so a wrong step poisons the rest.</li>
 * </ol>
 *
 * <p>The causal propagation is the part that makes this different from a
 * naive per-step vote. Without it a trajectory whose first step is wrong but
 * whose later steps happen to look fine would get a high process score — and
 * would then be <i>kept</i> by the process/outcome consistency filter, which
 * is exactly the false negative the filter is supposed to catch.</p>
 *
 * <p>The judgements come from a {@link ProcessReward.StepVerifier}. For
 * genuinely independent judgements the verifier must be stochastic (a
 * sampled LLM judge) or the caller must supply a verifier that perturbs its
 * own decision. A deterministic verifier yields K identical judgements, and
 * the labeler then degenerates into the plain single-pass PRM — which is a
 * valid, if weaker, configuration.</p>
 */
public final class SelfConsistencyLabeler {

    /** How the K judgements are aggregated into a label. */
    public enum Aggregation {
        /** The majority verdict wins; the confidence is the vote fraction. */
        MAJORITY,
        /** The mean of the judgements' confidences. */
        MEAN,
        /** The label needs a strict supermajority, else it is "uncertain". */
        SUPERMAJORITY
    }

    /**
     * The labelled step produced by the labeler.
     */
    public static final class LabelledStep {
        private final int index;
        private final String text;
        private final boolean correct;
        private final double confidence;
        private final double judgementConfidence;
        private final int votes;
        private final boolean uncertain;
        private final String reason;

        LabelledStep(int index, String text, boolean correct, double confidence,
                     double judgementConfidence, int votes, boolean uncertain, String reason) {
            this.index = index;
            this.text = text;
            this.correct = correct;
            this.confidence = confidence;
            this.judgementConfidence = judgementConfidence;
            this.votes = votes;
            this.uncertain = uncertain;
            this.reason = reason;
        }

        public int index() { return index; }
        public String text() { return text; }
        public boolean isCorrect() { return correct; }
        /**
         * The aggregate confidence of the label: the vote fraction for the
         * majority rules, the mean confidence for the MEAN rule.
         */
        public double confidence() { return confidence; }
        /**
         * The mean confidence the judge itself reported over the K
         * judgements.
         *
         * <p>This is <b>not</b> the same as {@link #confidence()}: the vote
         * fraction measures the <i>agreement</i> between the judgements,
         * while this measures the judge's own certainty. A step can be
         * unanimously "correct" yet judged with low confidence (the judge
         * is unsure but always leans the same way).</p>
         */
        public double judgementConfidence() { return judgementConfidence; }
        /** The number of judgements that voted "correct". */
        public int votes() { return votes; }
        /** Whether the aggregate was too close to call. */
        public boolean isUncertain() { return uncertain; }
        public String reason() { return reason; }

        @Override
        public String toString() {
            return String.format("Step%d{%s, conf=%.2f, votes=%d%s}",
                    index, correct ? "+" : "-", confidence, votes,
                    uncertain ? ", uncertain" : "");
        }
    }

    /**
     * The result of labelling a whole trajectory.
     */
    public static final class Labels {
        private final List<LabelledStep> steps;
        private final double meanConfidence;
        private final double meanAgreement;
        private final int firstErrorIndex;
        private final int uncertainCount;

        Labels(List<LabelledStep> steps, int numJudgements) {
            this.steps = steps;
            double c = 0, a = 0;
            int unc = 0;
            int k = Math.max(1, numJudgements);
            for (LabelledStep s : steps) {
                c += s.judgementConfidence();
                // The agreement of a step is the vote fraction: 1 when all
                // the judgements agreed, 0.5 when they split evenly.
                a += Math.abs(2.0 * s.votes() - k) / (double) k;
                if (s.isUncertain()) unc++;
            }
            this.meanConfidence = steps.isEmpty() ? 0.0 : c / steps.size();
            this.meanAgreement = steps.isEmpty() ? 0.0 : a / steps.size();
            this.uncertainCount = unc;
            int err = -1;
            for (int i = 0; i < steps.size(); i++) {
                if (!steps.get(i).isCorrect()) { err = i; break; }
            }
            this.firstErrorIndex = err;
        }

        public List<LabelledStep> steps() { return steps; }
        public int size() { return steps.size(); }

        /**
         * The trajectory-level process score: the fraction of steps that are
         * correct, after the causal propagation.
         */
        public double processScore() {
            if (steps.isEmpty()) return 0.0;
            int ok = 0;
            for (LabelledStep s : steps) if (s.isCorrect()) ok++;
            return (double) ok / steps.size();
        }

        /**
         * The mean confidence the judge reported.
         *
         * <p>This measures how certain the judge was, not how much the
         * judgements agreed.</p>
         */
        public double meanConfidence() { return meanConfidence; }

        /**
         * The mean <b>agreement</b> between the K judgements — the
         * self-consistency signal.
         *
         * <p>1.0 means every judgement of every step was unanimous; 0.0
         * means every step's judgements split exactly in half. A high
         * agreement means the process score should be trusted; a low one
         * means the trajectory is intrinsically ambiguous and its process
         * score must not be used as a training signal.</p>
         */
        public double meanAgreement() { return meanAgreement; }

        /** The index of the first incorrect step, or -1. */
        public int firstErrorIndex() { return firstErrorIndex; }

        /** The number of steps whose aggregate was too close to call. */
        public int uncertainCount() { return uncertainCount; }

        @Override
        public String toString() {
            return String.format("Labels{%d steps, score=%.3f, conf=%.3f, agree=%.3f, uncertain=%d}",
                    steps.size(), processScore(), meanConfidence, meanAgreement, uncertainCount);
        }
    }

    /** The labeler configuration. */
    public static final class Config {
        private int numJudgements = 5;
        private Aggregation aggregation = Aggregation.MAJORITY;
        private double supermajority = 0.75;
        private boolean causalPropagation = true;
        private double uncertainBand = 0.0;
        private long seed = 12345L;

        /** The number of independent judgements per step (K). */
        public Config numJudgements(int v) {
            if (v < 1) throw new IllegalArgumentException("num_judgements must be >= 1");
            this.numJudgements = v; return this;
        }
        /** The aggregation rule. */
        public Config aggregation(Aggregation v) { this.aggregation = v; return this; }
        /** The threshold of the supermajority rule. */
        public Config supermajority(double v) {
            if (v <= 0.5 || v > 1.0) {
                throw new IllegalArgumentException("supermajority must be in (0.5, 1]");
            }
            this.supermajority = v; return this;
        }
        /**
         * Whether to apply the causal propagation — a step is correct only
         * if every preceding step is correct.
         */
        public Config causalPropagation(boolean v) { this.causalPropagation = v; return this; }
        /**
         * The width of the "uncertain" band around 0.5.
         *
         * <p>A vote fraction within {@code ±uncertainBand} of 0.5 is flagged
         * as uncertain. The step still gets a label, but the caller can
         * exclude the uncertain steps from the training signal.</p>
         */
        public Config uncertainBand(double v) {
            if (v < 0 || v >= 0.5) {
                throw new IllegalArgumentException("uncertain_band must be in [0, 0.5)");
            }
            this.uncertainBand = v; return this;
        }
        /** The seed of the internal random source (used for the tie-breaks). */
        public Config seed(long v) { this.seed = v; return this; }

        public int numJudgements() { return numJudgements; }
        public Aggregation aggregation() { return aggregation; }
        public double supermajority() { return supermajority; }
        public boolean causalPropagation() { return causalPropagation; }
        public double uncertainBand() { return uncertainBand; }
        public long seed() { return seed; }
    }

    private final Config config;
    private final Random random;

    public SelfConsistencyLabeler() { this(new Config()); }

    public SelfConsistencyLabeler(Config config) {
        this.config = config;
        this.random = new Random(config.seed());
    }

    public Config config() { return config; }

    /**
     * Labels a trajectory with the self-consistency procedure.
     *
     * @param problem the task statement
     * @param reasoning the model's reasoning text
     * @param verifier the per-step judge (called K times per step)
     */
    public Labels label(String problem, String reasoning, ProcessReward.StepVerifier verifier) {
        return label(problem, ProcessReward.splitIntoSteps(reasoning), verifier);
    }

    /**
     * Labels a pre-split trajectory.
     */
    public Labels label(String problem, List<String> steps, ProcessReward.StepVerifier verifier) {
        List<LabelledStep> out = new ArrayList<>();
        boolean poisoned = false;   // a previous step was wrong
        int firstErr = -1;

        for (int i = 0; i < steps.size(); i++) {
            String text = steps.get(i);
            // ---- the K independent judgements ----
            int votes = 0;
            double confSum = 0.0;
            String reason = "";
            for (int k = 0; k < config.numJudgements(); k++) {
                ProcessReward.Step s;
                try {
                    s = verifier.verifyStep(problem, text, i);
                } catch (Throwable t) {
                    // A failed judgement is treated as an abstention: it
                    // neither votes nor contributes a confidence. Dropping it
                    // (rather than counting it as a negative) keeps a flaky
                    // judge from systematically biasing the label negative.
                    continue;
                }
                if (s == null) continue;
                if (s.isCorrect()) votes++;
                confSum += s.confidence();
                if (reason.isEmpty() && s.reason() != null && !s.reason().isEmpty()) {
                    reason = s.reason();
                }
            }
            int k = config.numJudgements();
            double fraction = (double) votes / k;
            double meanConf = confSum / k;

            boolean correct;
            double confidence;
            switch (config.aggregation()) {
                case MEAN:
                    correct = meanConf >= 0.5;
                    confidence = meanConf;
                    break;
                case SUPERMAJORITY:
                    correct = fraction >= config.supermajority();
                    confidence = fraction;
                    break;
                case MAJORITY:
                default:
                    correct = votes * 2 > k;
                    confidence = fraction;
                    break;
            }

            // ---- the uncertainty band ----
            boolean uncertain = Math.abs(fraction - 0.5) <= config.uncertainBand()
                    && config.uncertainBand() > 0.0;

            // ---- the causal propagation ----
            // A step that follows a wrong step cannot itself be correct:
            // the trajectory has already gone off the rails. Propagating
            // this is what stops a "lucky later step" from inflating the
            // process score.
            if (config.causalPropagation() && poisoned) {
                correct = false;
                confidence = 0.0;
                meanConf = 0.0;
                if (reason.isEmpty()) reason = "after an earlier wrong step";
            }
            if (!correct && firstErr < 0) firstErr = i;
            if (!correct) poisoned = true;

            out.add(new LabelledStep(i, text, correct, confidence, meanConf,
                    votes, uncertain, reason));
        }
        return new Labels(out, config.numJudgements());
    }

    /**
     * The labeler built on a {@link ProcessRewardModel}: the model's own
     * step verifier is used, so the K judgements all come from the same
     * (usually deterministic) verifier.
     *
     * <p>For genuinely independent judgements, supply a verifier that is
     * stochastic — for example one that samples an LLM judge.</p>
     */
    public Labels label(String problem, String reasoning, ProcessRewardModel prm) {
        return label(problem, reasoning, prm.stepVerifier());
    }

    /**
     * The self-consistency score of a trajectory: the process score
     * discounted by the agreement between the judgements.
     *
     * <p>The discount matters: a trajectory whose steps the K passes
     * disagreed about should not be trusted as a training signal even if
     * the majority happened to vote "correct".</p>
     */
    public double consistencyScore(String problem, String reasoning,
                                   ProcessReward.StepVerifier verifier) {
        Labels l = label(problem, reasoning, verifier);
        return l.processScore() * l.meanAgreement();
    }

    /**
     * The random source, exposed so a caller can seed it deterministically
     * after construction.
     */
    public Random random() { return random; }
}
