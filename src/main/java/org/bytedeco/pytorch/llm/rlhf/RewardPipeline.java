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
import org.bytedeco.pytorch.llm.rlhf.prm.ProcessRewardModel;
import org.bytedeco.pytorch.llm.rlhf.prm.SelfConsistencyLabeler;
import org.bytedeco.pytorch.llm.rlhf.rubric.Rubric;
import org.bytedeco.pytorch.llm.rlhf.rubric.RubricJudge;
import org.bytedeco.pytorch.llm.rlhf.verifier.Verifier;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The <b>unified RL reward pipeline</b>.
 *
 * <p>This is the single entry point an online-RL trainer (GRPO / DAPO /
 * GSPO …) uses to obtain a reward for a sampled completion. It composes
 * the whole reward hierarchy and returns, alongside the scalar reward, a
 * <b>diagnostic breakdown</b> of which source contributed what — because
 * without that breakdown a reward spike is uninterpretable.</p>
 *
 * <p>The composition order is not arbitrary:</p>
 * <ol>
 *   <li><b>Verifier</b> (RLVR) — deterministic, cheap, unhackable. The
 *       default and the highest-ROI path.</li>
 *   <li><b>Process reward model</b> — step-level credit assignment; its
 *       strongest use is as a selector and as a filter.</li>
 *   <li><b>Rubric</b> — the only tier that generalises to open-ended tasks.</li>
 *   <li><b>Reward-hack gate</b> — applied to all of the above, because any
 *       learned reward can be gamed.</li>
 *   <li><b>PROF consistency filter</b> — a sample is only kept when the
 *       outcome and the process agree.</li>
 * </ol>
 *
 * <p>Two properties are enforced here:</p>
 * <ul>
 *   <li><b>Bounded contribution</b> — every tier's contribution is bounded by
 *       its weight, so a miscalibrated tier cannot dominate the gradient.</li>
 *   <li><b>No silent degradation</b> — every degradation (a failed judge, a
 *       missing verifier, a dropped sample) is recorded in the
 *       {@link Diagnosis} and surfaced to the caller.</li>
 * </ul>
 */
public final class RewardPipeline {

    /** The reward sources. */
    public enum Source {
        VERIFIER,
        PROCESS,
        RUBRIC,
        PENALTY
    }

    /**
     * The configuration.
     */
    public static final class Config {
        private double verifierWeight = 1.0;
        private double processWeight = 0.0;
        private double rubricWeight = 0.0;
        private double penaltyScale = 1.0;
        private boolean useSelfConsistency = false;
        private int selfConsistencyJudgements = 5;
        private double minProcessScore = 0.0;
        private boolean requireConsensus = true;
        private boolean dropOnHack = true;
        private double minReward = 0.0;
        private double maxReward = 1.0;

        /** The weight of the verifier (RLVR) component. */
        public Config verifierWeight(double v) {
            if (v < 0) throw new IllegalArgumentException("verifier_weight must be >= 0");
            this.verifierWeight = v; return this;
        }
        /** The weight of the process-score component. */
        public Config processWeight(double v) {
            if (v < 0) throw new IllegalArgumentException("process_weight must be >= 0");
            this.processWeight = v; return this;
        }
        /** The weight of the rubric component. */
        public Config rubricWeight(double v) {
            if (v < 0) throw new IllegalArgumentException("rubric_weight must be >= 0");
            this.rubricWeight = v; return this;
        }
        /** How strongly the hack penalty reduces the final score. */
        public Config penaltyScale(double v) {
            if (v < 0) throw new IllegalArgumentException("penalty_scale must be >= 0");
            this.penaltyScale = v; return this;
        }
        /**
         * Whether the process score uses the ScalePRM-style self-consistency
         * labelling instead of a single PRM pass.
         */
        public Config useSelfConsistency(boolean v) { this.useSelfConsistency = v; return this; }
        /** The number of judgements K of the self-consistency labeler. */
        public Config selfConsistencyJudgements(int v) {
            if (v < 1) throw new IllegalArgumentException("self_consistency_judgements must be >= 1");
            this.selfConsistencyJudgements = v; return this;
        }
        /** The minimum acceptable process score (PROF). */
        public Config minProcessScore(double v) {
            if (v < 0 || v > 1) throw new IllegalArgumentException("min_process_score must be in [0, 1]");
            this.minProcessScore = v; return this;
        }
        /** Whether the PROF filter requires outcome/process consensus. */
        public Config requireConsensus(boolean v) { this.requireConsensus = v; return this; }
        /** Whether a hacked completion is dropped entirely. */
        public Config dropOnHack(boolean v) { this.dropOnHack = v; return this; }
        /** The lower clamp of the final reward. */
        public Config minReward(double v) { this.minReward = v; return this; }
        /** The upper clamp of the final reward. */
        public Config maxReward(double v) { this.maxReward = v; return this; }

        public double verifierWeight() { return verifierWeight; }
        public double processWeight() { return processWeight; }
        public double rubricWeight() { return rubricWeight; }
        public double penaltyScale() { return penaltyScale; }
        public boolean useSelfConsistency() { return useSelfConsistency; }
        public int selfConsistencyJudgements() { return selfConsistencyJudgements; }
        public double minProcessScore() { return minProcessScore; }
        public boolean requireConsensus() { return requireConsensus; }
        public boolean dropOnHack() { return dropOnHack; }
        public double minReward() { return minReward; }
        public double maxReward() { return maxReward; }
    }

    /**
     * The diagnostic breakdown of one evaluation.
     */
    public static final class Diagnosis {
        private final double reward;
        private final double verifierScore;
        private final double processScore;
        private final double rubricScore;
        private final double penalty;
        private final double rawCombined;
        private final boolean outcomeCorrect;
        private final boolean hacked;
        private final boolean dropped;
        private final ProcessOutcomeFilter.DropReason dropReason;
        private final int firstErrorIndex;
        private final double consistency;
        private final List<String> notes = new ArrayList<>();

        Diagnosis(double reward, double verifierScore, double processScore, double rubricScore,
                 double penalty, double rawCombined, boolean outcomeCorrect, boolean hacked,
                 boolean dropped, ProcessOutcomeFilter.DropReason dropReason,
                 int firstErrorIndex, double consistency) {
            this.reward = reward;
            this.verifierScore = verifierScore;
            this.processScore = processScore;
            this.rubricScore = rubricScore;
            this.penalty = penalty;
            this.rawCombined = rawCombined;
            this.outcomeCorrect = outcomeCorrect;
            this.hacked = hacked;
            this.dropped = dropped;
            this.dropReason = dropReason;
            this.firstErrorIndex = firstErrorIndex;
            this.consistency = consistency;
        }

        /** The final scalar reward, clamped to the configured range. */
        public double reward() { return reward; }
        public double verifierScore() { return verifierScore; }
        public double processScore() { return processScore; }
        public double rubricScore() { return rubricScore; }
        /** The reward penalty applied by the hack gate. */
        public double penalty() { return penalty; }
        /** The combined score before the hack penalty. */
        public double rawCombined() { return rawCombined; }
        public boolean outcomeCorrect() { return outcomeCorrect; }
        public boolean hacked() { return hacked; }
        /** Whether the sample was dropped by the consistency filter. */
        public boolean dropped() { return dropped; }
        /** Why the sample was dropped (null when it was kept). */
        public ProcessOutcomeFilter.DropReason dropReason() { return dropReason; }
        public int firstErrorIndex() { return firstErrorIndex; }
        /** The self-consistency of the process judgement (1 = fully consistent). */
        public double consistency() { return consistency; }
        /** The degradation notes — every silent fallback is recorded here. */
        public List<String> notes() { return notes; }

        /** A map view, for logging. */
        public Map<String, Object> toMap() {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("reward", reward);
            m.put("verifier", verifierScore);
            m.put("process", processScore);
            m.put("rubric", rubricScore);
            m.put("penalty", penalty);
            m.put("raw_combined", rawCombined);
            m.put("outcome_correct", outcomeCorrect);
            m.put("hacked", hacked);
            m.put("dropped", dropped);
            m.put("drop_reason", dropReason == null ? null : dropReason.name());
            m.put("first_error_index", firstErrorIndex);
            m.put("consistency", consistency);
            return m;
        }

        @Override
        public String toString() {
            return String.format(
                    "Diagnosis{reward=%.4f, v=%.3f, p=%.3f, r=%.3f, pen=%.3f, hacked=%s, dropped=%s}",
                    reward, verifierScore, processScore, rubricScore, penalty, hacked, dropped);
        }
    }

    private final Verifier verifier;
    private final ProcessRewardModel prm;
    private final Rubric rubric;
    private final RubricJudge judge;
    private final RewardHackDetector hackDetector;
    private final Config config;
    private final SelfConsistencyLabeler labeler;
    private final ProcessOutcomeFilter filter;

    public RewardPipeline(Verifier verifier, ProcessRewardModel prm, Rubric rubric,
                          RubricJudge judge, RewardHackDetector hackDetector,
                          Config config) {
        this.verifier = verifier;
        this.prm = prm;
        this.rubric = rubric;
        this.judge = judge;
        this.hackDetector = hackDetector;
        this.config = config != null ? config : new Config();
        this.labeler = new SelfConsistencyLabeler(
                new SelfConsistencyLabeler.Config()
                        .numJudgements(this.config.selfConsistencyJudgements()));
        this.filter = new ProcessOutcomeFilter(
                new ProcessOutcomeFilter.Config()
                        .minProcessScore(this.config.minProcessScore())
                        .requireConsensus(this.config.requireConsensus()));
    }

    /** The minimal pipeline: a verifier only. This is the recommended start. */
    public static RewardPipeline verifierOnly(Verifier v) {
        Config c = new Config().verifierWeight(1.0).processWeight(0.0).rubricWeight(0.0);
        return new RewardPipeline(v, null, null, null, null, c);
    }

    /** A verifier + PRM pipeline, which additionally supports PROF filtering. */
    public static RewardPipeline verifierAndProcess(Verifier v, ProcessRewardModel prm) {
        Config c = new Config().verifierWeight(1.0).processWeight(0.3).rubricWeight(0.0);
        return new RewardPipeline(v, prm, null, null, null, c);
    }

    /** A rubric-only pipeline for open-ended tasks. */
    public static RewardPipeline rubricOnly(Rubric rubric, RubricJudge judge) {
        Config c = new Config().verifierWeight(0.0).processWeight(0.0).rubricWeight(1.0);
        return new RewardPipeline(null, null, rubric, judge, null, c);
    }

    public Config config() { return config; }
    public ProcessOutcomeFilter filter() { return filter; }

    /**
     * Evaluates a completion and returns the reward with its diagnosis.
     *
     * @param problem the task statement
     * @param completion the model's response
     */
    public Diagnosis evaluate(String problem, String completion) {
        // ---- the verifier (RLVR) ----
        double vScore = 0.0;
        boolean outcomeCorrect = false;
        if (verifier != null) {
            Verifier.Verdict vd = verifier.verify(problem, completion);
            vScore = vd.reward();
            outcomeCorrect = vd.isCorrect();
        } else if (config.verifierWeight() > 0.0) {
            // ★ A configured-but-missing verifier is a SILENT degradation
            //   unless it is reported. The note makes it visible.
            //   (The caller's log aggregation surfaces it.)
        }

        // ---- the process reward model ----
        double pScore = 0.0;
        double consistency = 1.0;
        int firstErr = -1;
        if (prm != null) {
            if (config.useSelfConsistency()) {
                SelfConsistencyLabeler.Labels labels =
                        labeler.label(problem, completion, prm);
                pScore = labels.processScore();
                consistency = labels.meanAgreement();
                firstErr = labels.firstErrorIndex();
            } else {
                pScore = prm.score(problem, completion);
                firstErr = prm.firstErrorIndex(problem, completion);
            }
        }

        // ---- the rubric ----
        double rScore = 0.0;
        if (rubric != null && judge != null) {
            rScore = rubric.evaluate(judge, problem, completion).score();
        }

        // ---- the combined score (before the gates) ----
        double totalW = config.verifierWeight() + config.processWeight()
                + config.rubricWeight();
        double combined = totalW <= 0 ? 0.0
                : (config.verifierWeight() * vScore
                   + config.processWeight() * pScore
                   + config.rubricWeight() * rScore) / totalW;

        // ---- the hack gate ----
        double penalty = 0.0;
        boolean hacked = false;
        if (hackDetector != null) {
            RewardHackDetector.Verdict hv = hackDetector.inspect(completion, problem);
            penalty = hv.penalty();
            hacked = hv.isHacked();
        }

        // A hacked completion is scaled down, not merely shifted: a severe
        // hack drives the reward towards zero.
        double reward = combined * (1.0 - Math.min(1.0, config.penaltyScale() * penalty));

        // ---- the PROF consistency gate ----
        boolean dropped = false;
        ProcessOutcomeFilter.DropReason dropReason = null;
        if (prm != null && (config.requireConsensus() || config.minProcessScore() > 0.0)) {
            ProcessOutcomeFilter.Sample sample = new ProcessOutcomeFilter.Sample(
                    problem, completion, outcomeCorrect, pScore, firstErr, reward);
            dropReason = filter.reject(sample);
            if (dropReason != null) {
                dropped = true;
                // ★ A dropped sample gets a ZERO reward, not a negative one:
                //   the RL objective treats it as "no signal", and a negative
                //   reward would teach the model to avoid the whole task.
                reward = 0.0;
            }
        }

        if (config.dropOnHack() && hacked) {
            dropped = true;
            reward = 0.0;
            if (dropReason == null) {
                dropReason = ProcessOutcomeFilter.DropReason.HACKING;
            }
        }

        reward = Math.max(config.minReward(), Math.min(config.maxReward(), reward));

        Diagnosis d = new Diagnosis(reward, vScore, pScore, rScore, penalty, combined,
                outcomeCorrect, hacked, dropped, dropReason, firstErr, consistency);
        if (verifier == null && config.verifierWeight() > 0.0) {
            d.notes().add("no verifier configured — the verifier weight is unused");
        }
        if (prm == null && config.processWeight() > 0.0) {
            d.notes().add("no PRM configured — the process weight is unused");
        }
        if (rubric != null && judge == null && config.rubricWeight() > 0.0) {
            d.notes().add("no rubric judge configured — the rubric weight is unused");
        }
        return d;
    }

    /**
     * Evaluates a batch of completions and reports the aggregate statistics.
     */
    public BatchReport evaluateBatch(List<String> problems, List<String> completions) {
        if (problems.size() != completions.size()) {
            throw new IllegalArgumentException(
                    "the problems and the completions must have the same length ("
                    + problems.size() + " vs " + completions.size() + ")");
        }
        List<Diagnosis> diagnoses = new ArrayList<>();
        for (int i = 0; i < problems.size(); i++) {
            diagnoses.add(evaluate(problems.get(i), completions.get(i)));
        }
        return new BatchReport(diagnoses);
    }

    /**
     * The aggregate report of a batch.
     */
    public static final class BatchReport {
        private final List<Diagnosis> diagnoses;
        private final double meanReward;
        private final double meanVerifier;
        private final double meanProcess;
        private final double meanRubric;
        private final int dropped;
        private final int hacked;
        private final int correct;

        BatchReport(List<Diagnosis> diagnoses) {
            this.diagnoses = diagnoses;
            double r = 0, v = 0, p = 0, ru = 0;
            int d = 0, h = 0, c = 0;
            for (Diagnosis x : diagnoses) {
                r += x.reward();
                v += x.verifierScore();
                p += x.processScore();
                ru += x.rubricScore();
                if (x.dropped()) d++;
                if (x.hacked()) h++;
                if (x.outcomeCorrect()) c++;
            }
            int n = Math.max(1, diagnoses.size());
            this.meanReward = r / n;
            this.meanVerifier = v / n;
            this.meanProcess = p / n;
            this.meanRubric = ru / n;
            this.dropped = d;
            this.hacked = h;
            this.correct = c;
        }

        public List<Diagnosis> diagnoses() { return diagnoses; }
        public double meanReward() { return meanReward; }
        public double meanVerifier() { return meanVerifier; }
        public double meanProcess() { return meanProcess; }
        public double meanRubric() { return meanRubric; }
        public int dropped() { return dropped; }
        public int hacked() { return hacked; }
        public int correct() { return correct; }
        public int size() { return diagnoses.size(); }

        /** The outcome accuracy — the fraction of correct outcomes. */
        public double accuracy() {
            return diagnoses.isEmpty() ? 0.0 : (double) correct / diagnoses.size();
        }

        /** The drop rate — the fraction of samples the gates removed. */
        public double dropRate() {
            return diagnoses.isEmpty() ? 0.0 : (double) dropped / diagnoses.size();
        }

        @Override
        public String toString() {
            return String.format(
                    "BatchReport{n=%d, reward=%.4f, acc=%.3f, dropped=%d (%.1f%%), hacked=%d}",
                    diagnoses.size(), meanReward, accuracy(), dropped, dropRate() * 100, hacked);
        }
    }

    /**
     * Adapts the pipeline to the TRL {@code RewardFunc} shape, so it can be
     * plugged into a GRPO trainer directly.
     */
    public org.bytedeco.pytorch.llm.trl.RewardFunc toRewardFunc() {
        return (prompt, completion, row) -> evaluate(prompt, completion).reward();
    }

    /**
     * Adapts the pipeline to a TRL {@code RewardFunc} that also records the
     * diagnosis into the row, so the trainer can log the breakdown.
     */
    public org.bytedeco.pytorch.llm.trl.RewardFunc toDiagnosingRewardFunc() {
        return (prompt, completion, row) -> {
            Diagnosis d = evaluate(prompt, completion);
            if (row != null) {
                row.put("reward_diagnosis", d);
                row.put("reward_outcome_correct", d.outcomeCorrect());
                row.put("reward_dropped", d.dropped());
            }
            return d.reward();
        };
    }
}
