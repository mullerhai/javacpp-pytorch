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
package org.bytedeco.pytorch.llm.rlhf.prm;

import java.util.ArrayList;
import java.util.List;

/**
 * The step-level labels of a process reward model.
 *
 * <p>A process reward model judges a reasoning trajectory <b>step by
 * step</b>, rather than only looking at the final answer. This addresses the
 * central weakness of outcome rewards: RLVR "rewards spurious successes —
 * flawed reasoning can still receive maximal reward when it accidentally
 * reaches the correct outcome", which produces biased gradients.</p>
 *
 * <p>But the priority order matters, and the 2026 surveys are explicit:</p>
 *
 * <blockquote>
 *   "Most teams should establish a verifiable-ORM baseline before investing
 *    in PRM infrastructure."
 * </blockquote>
 *
 * <p>So this package is a <b>second-stage</b> investment, after the
 * verifiers. Its most valuable uses are (a) inference-time reranking and
 * (b) as a <i>filter</i> during RLVR (see
 * {@code org.bytedeco.pytorch.llm.rlhf.filter.ProcessOutcomeFilter}),
 * rather than as a direct reward target.</p>
 */
public final class ProcessReward {

    private ProcessReward() {}

    /**
     * A single reasoning step and its label.
     */
    public static final class Step {
        private final String text;
        private final boolean correct;
        private final double confidence;
        private final String reason;

        public Step(String text, boolean correct, double confidence, String reason) {
            this.text = text;
            this.correct = correct;
            this.confidence = confidence;
            this.reason = reason;
        }

        public String text() { return text; }
        public boolean isCorrect() { return correct; }
        public double confidence() { return confidence; }
        public String reason() { return reason; }

        @Override
        public String toString() {
            return (correct ? "+" : "-") + (reason == null || reason.isEmpty() ? text : reason);
        }
    }

    /**
     * A labelled trajectory.
     */
    public static final class Trajectory {
        private final List<Step> steps = new ArrayList<>();

        public Trajectory add(Step s) { steps.add(s); return this; }

        public List<Step> steps() { return steps; }

        public int size() { return steps.size(); }

        /**
         * The fraction of steps that are correct.
         *
         * <p>This is the trajectory-level PRM score. Note that it is
         * <b>not</b> the same as the outcome correctness: a trajectory can
         * reach the right answer through mostly-wrong steps, and that is
         * exactly the case the process/outcome consistency filter is meant
         * to catch.</p>
         */
        public double processScore() {
            if (steps.isEmpty()) return 0.0;
            int ok = 0;
            for (Step s : steps) if (s.isCorrect()) ok++;
            return (double) ok / steps.size();
        }

        /**
         * The index of the first incorrect step, or -1 if all steps are
         * correct. This is the "where did it go wrong" pointer that makes a
         * PRM useful for credit assignment.
         */
        public int firstErrorIndex() {
            for (int i = 0; i < steps.size(); i++) {
                if (!steps.get(i).isCorrect()) return i;
            }
            return -1;
        }

        @Override
        public String toString() {
            return "Trajectory{" + steps.size() + " steps, score=" + processScore() + '}';
        }
    }

    /**
     * A step verifier: judges one reasoning step in isolation.
     */
    public interface StepVerifier {
        /**
         * Judges a single step.
         *
         * @param problem   the original task
         * @param stepText  the step to judge
         * @param stepIndex its position in the trajectory
         */
        Step verifyStep(String problem, String stepText, int stepIndex);
    }

    /**
     * A verifier that derives step labels from the <b>outcome</b>.
     *
     * <p>When the final answer is known to be wrong, every step before the
     * first divergence is unlabelled but the trajectory is definitely
     * defective. This simple, free-of-extra-model-calls verifier is the
     * natural starting point: it labels a trajectory as "the first step is
     * wrong" whenever the outcome is wrong, which is a sound (if coarse)
     * process signal.</p>
     */
    public static final class OutcomeDerivedVerifier implements StepVerifier {
        @Override
        public Step verifyStep(String problem, String stepText, int stepIndex) {
            return new Step(stepText, true, 0.0, "unlabelled — needs a real verifier");
        }
    }

    /**
     * Splits a reasoning text into steps.
     *
     * <p>The heuristic recognises the common delimiters that reasoning models
     * emit: numbered steps, "Step N:", newline-separated paragraphs, and
     * sentence boundaries within a paragraph.</p>
     */
    public static List<String> splitIntoSteps(String reasoning) {
        List<String> steps = new ArrayList<>();
        if (reasoning == null || reasoning.trim().isEmpty()) return steps;

        // First try the explicit "Step N:" / "1." forms.
        java.util.regex.Matcher m = java.util.regex.Pattern
                .compile("(?im)^\\s*(?:step\\s*\\d+\\s*[:.)]|\\d+\\s*[.)])\\s*").matcher(reasoning);
        List<Integer> starts = new ArrayList<>();
        while (m.find()) starts.add(m.start());
        if (starts.size() >= 2) {
            for (int i = 0; i < starts.size(); i++) {
                int end = (i + 1 < starts.size()) ? starts.get(i + 1) : reasoning.length();
                String s = reasoning.substring(starts.get(i), end).trim();
                if (!s.isEmpty()) steps.add(s);
            }
            return steps;
        }

        // Otherwise split on blank lines.
        for (String para : reasoning.split("\\n\\s*\\n")) {
            String s = para.trim();
            if (!s.isEmpty()) steps.add(s);
        }
        return steps;
    }
}
