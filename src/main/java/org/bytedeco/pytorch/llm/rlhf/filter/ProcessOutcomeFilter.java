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
package org.bytedeco.pytorch.llm.rlhf.filter;

import org.bytedeco.pytorch.llm.rlhf.prm.ProcessRewardModel;

import java.util.ArrayList;
import java.util.List;

/**
 * The process/outcome consistency filter (PROF).
 *
 * <p>The problem this solves is the "false positive" failure of outcome
 * supervision. When the final answer happens to be right but the reasoning
 * that produced it is wrong, an outcome reward rewards the wrong process.
 * Training on such samples teaches the model to reach the right answer by
 * accident, and the error rate compounds over RL rounds.</p>
 *
 * <p>The filter keeps a sample only when the outcome and the process agree:</p>
 *
 * <table border="1">
 *   <caption>PROF consistency matrix</caption>
 *   <tr><th></th><th>process correct</th><th>process wrong</th></tr>
 *   <tr><td>outcome correct</td><td><b>KEEP</b> (consensus)</td>
 *       <td>DROP (false positive)</td></tr>
 *   <tr><td>outcome wrong</td><td>DROP (false negative)</td>
 *       <td><b>KEEP</b> (consensus)</td></tr>
 * </table>
 *
 * <p>Only the two consensus cells survive. The two disagreement cells are
 * exactly the samples that teach the model to get the right answer for the
 * wrong reason.</p>
 *
 * <p>This is the bridge between the PRM and RLVR: the PRM supplies the
 * process judgement, the verifier supplies the outcome judgement, and this
 * filter keeps only the samples where both agree.</p>
 */
public final class ProcessOutcomeFilter {

    /**
     * A candidate sample.
     */
    public static final class Sample {
        private final String problem;
        private final String completion;
        private final boolean outcomeCorrect;
        private final double processScore;
        private final int firstErrorIndex;
        private final double reward;

        public Sample(String problem, String completion, boolean outcomeCorrect,
                     double processScore, int firstErrorIndex, double reward) {
            this.problem = problem;
            this.completion = completion;
            this.outcomeCorrect = outcomeCorrect;
            this.processScore = processScore;
            this.firstErrorIndex = firstErrorIndex;
            this.reward = reward;
        }

        public String problem() { return problem; }
        public String completion() { return completion; }
        public boolean outcomeCorrect() { return outcomeCorrect; }
        public double processScore() { return processScore; }
        public int firstErrorIndex() { return firstErrorIndex; }
        public double reward() { return reward; }

        @Override
        public String toString() {
            return "Sample{outcome=" + (outcomeCorrect ? "OK" : "BAD")
                    + ", process=" + String.format("%.3f", processScore)
                    + ", reward=" + String.format("%.3f", reward) + '}';
        }
    }

    /**
     * The reason a sample was dropped.
     */
    public enum DropReason {
        /** Outcome correct but the reasoning was wrong. */
        FALSE_POSITIVE,
        /** Outcome wrong but the reasoning looked right. */
        FALSE_NEGATIVE,
        /** The sample was explicitly blacklisted (e.g. reward hacking). */
        HACKING,
        /** Below the minimum process score threshold. */
        LOW_PROCESS_SCORE,
        /** Empty or malformed. */
        MALFORMED
    }

    /**
     * The filtering configuration.
     */
    public static final class Config {
        private double minProcessScore = 0.0;
        private double maxProcessScore = 1.0;
        private boolean requireConsensus = true;
        private boolean dropLowProcess = true;

        /** Minimum acceptable process score. */
        public Config minProcessScore(double v) { this.minProcessScore = v; return this; }

        /** Maximum acceptable process score (used to drop "too good" samples). */
        public Config maxProcessScore(double v) { this.maxProcessScore = v; return this; }

        /**
         * Whether to require outcome/process consensus. Turning this off
         * degrades the filter into a plain process-score threshold.
         */
        public Config requireConsensus(boolean v) { this.requireConsensus = v; return this; }

        /** Whether to drop samples whose process score is below the minimum. */
        public Config dropLowProcess(boolean v) { this.dropLowProcess = v; return this; }

        public double minProcessScore() { return minProcessScore; }
        public double maxProcessScore() { return maxProcessScore; }
        public boolean requireConsensus() { return requireConsensus; }
        public boolean dropLowProcess() { return dropLowProcess; }
    }

    private final Config config;

    public ProcessOutcomeFilter() { this(new Config()); }

    public ProcessOutcomeFilter(Config config) { this.config = config; }

    public Config config() { return config; }

    /**
     * Decides whether a sample survives the filter.
     *
     * @return the drop reason, or null when the sample is kept
     */
    public DropReason reject(Sample s) {
        if (s == null || s.completion() == null || s.completion().trim().isEmpty()) {
            return DropReason.MALFORMED;
        }
        if (config.requireConsensus()) {
            boolean processOk = s.processScore() >= 0.5;
            if (s.outcomeCorrect() && !processOk) {
                return DropReason.FALSE_POSITIVE;
            }
            if (!s.outcomeCorrect() && processOk) {
                return DropReason.FALSE_NEGATIVE;
            }
        }
        if (config.dropLowProcess() && s.processScore() < config.minProcessScore()) {
            return DropReason.LOW_PROCESS_SCORE;
        }
        if (s.processScore() > config.maxProcessScore()) {
            return DropReason.LOW_PROCESS_SCORE;
        }
        return null;
    }

    /**
     * Filters a batch of samples.
     */
    public List<Sample> keep(List<Sample> samples) {
        List<Sample> out = new ArrayList<>();
        for (Sample s : samples) {
            if (reject(s) == null) out.add(s);
        }
        return out;
    }

    /**
     * Reports what fraction of samples survived, per reason.
     */
    public Report report(List<Sample> samples) {
        int kept = 0;
        int fp = 0, fn = 0, low = 0, malformed = 0, hacking = 0;
        for (Sample s : samples) {
            DropReason r = reject(s);
            if (r == null) { kept++; continue; }
            switch (r) {
                case FALSE_POSITIVE: fp++; break;
                case FALSE_NEGATIVE: fn++; break;
                case LOW_PROCESS_SCORE: low++; break;
                case MALFORMED: malformed++; break;
                case HACKING: hacking++; break;
                default: break;
            }
        }
        return new Report(samples.size(), kept, fp, fn, low, malformed, hacking);
    }

    /**
     * The filtering report.
     */
    public static final class Report {
        public final int total, kept, falsePositive, falseNegative, lowProcess, malformed, hacking;

        Report(int total, int kept, int fp, int fn, int low, int malformed, int hacking) {
            this.total = total;
            this.kept = kept;
            this.falsePositive = fp;
            this.falseNegative = fn;
            this.lowProcess = low;
            this.malformed = malformed;
            this.hacking = hacking;
        }

        public double keepRate() { return total == 0 ? 0.0 : (double) kept / total; }

        @Override
        public String toString() {
            return String.format(
                "PROF{total=%d, kept=%d (%.1f%%), FP=%d, FN=%d, lowProcess=%d, malformed=%d, hacking=%d}",
                total, kept, keepRate() * 100, falsePositive, falseNegative,
                lowProcess, malformed, hacking);
        }
    }

    /**
     * Convenience: builds a sample by combining a verifier verdict with a
     * PRM score.
     */
    public static Sample make(String problem, String completion,
                              boolean outcomeCorrect, ProcessRewardModel prm,
                              double reward) {
        int errIdx = prm.firstErrorIndex(problem, completion);
        double ps = prm.score(problem, completion);
        return new Sample(problem, completion, outcomeCorrect, ps, errIdx, reward);
    }
}
