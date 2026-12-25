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
package org.bytedeco.pytorch.llm.rlhf.verifier;

import java.util.ArrayList;
import java.util.List;

/**
 * A <b>verifiable reward</b>: a deterministic function that checks whether a
 * completion is correct, without needing a learned reward model.
 *
 * <p>This is the highest-ROI entry point for reinforcement learning with
 * verifiable rewards (RLVR). The 2026 guidance is explicit about the
 * priority order:</p>
 *
 * <blockquote>
 *   "Is correctness cheaply verifiable? (unit tests, exact-match math,
 *    formal proof checker) → Start with RLVR / verifiable ORM. This is the
 *    default and the highest-ROI path."
 * </blockquote>
 *
 * <p>and</p>
 *
 * <blockquote>
 *   "Do you need a better selector than generator? (best-of-N, agentic
 *    search, tree search) → A PRM as inference verifier is often worth the
 *    cost; this is its strongest documented use."
 * </blockquote>
 *
 * <p>So a verifier should be built <b>before</b> a process reward model.</p>
 *
 * <p>Implementations must be deterministic: the same input must always
 * produce the same verdict, or the RL training signal becomes noise.</p>
 */
public interface Verifier {

    /**
     * Verifies a completion.
     *
     * @param problem    the task statement
     * @param completion the model's answer
     * @return the verdict
     */
    Verdict verify(String problem, String completion);

    /** A short name, used in logs and in the multi-verifier report. */
    default String name() { return getClass().getSimpleName(); }

    /**
     * The verdict of a verification.
     */
    final class Verdict {
        private final boolean correct;
        private final double confidence;
        private final String reason;

        public Verdict(boolean correct, double confidence, String reason) {
            this.correct = correct;
            this.confidence = confidence;
            this.reason = reason;
        }

        /** A correct verdict with full confidence and no reason. */
        public static Verdict correct() { return new Verdict(true, 1.0, ""); }

        /** An incorrect verdict with full confidence and no reason. */
        public static Verdict incorrect() { return new Verdict(false, 1.0, ""); }

        public boolean isCorrect() { return correct; }
        public double confidence() { return confidence; }
        public String reason() { return reason; }

        /**
         * The scalar reward this verdict contributes.
         *
         * <p>By default a correct answer is worth {@code +1} and an incorrect
         * one {@code 0}. The confidence scales the positive reward, so a
         * partial or uncertain pass gives a fractional reward — which is
         what makes partial credit possible without a separate mechanism.</p>
         */
        public double reward() { return correct ? confidence : 0.0; }

        @Override
        public String toString() {
            return (correct ? "PASS" : "FAIL")
                    + (reason == null || reason.isEmpty() ? "" : " (" + reason + ")");
        }
    }

    /**
     * A verifier that combines several verifiers.
     *
     * <p>The combination is configurable, because the right policy differs by
     * task:</p>
     * <ul>
     *   <li>{@code ALL} — every verifier must pass (strictest; use when a
     *       single wrong aspect invalidates the answer)</li>
     *   <li>{@code ANY} — at least one must pass (use for alternative
     *       formulations)</li>
     *   <li>{@code MAJORITY} — more than half must pass (use when verifiers
     *       are individually noisy)</li>
     *   <li>{@code AVERAGE} — the mean reward (use for partial credit)</li>
     * </ul>
     */
    final class MultiVerifier implements Verifier {

        /** How the sub-verdicts are combined. */
        public enum Mode { ALL, ANY, MAJORITY, AVERAGE }

        private final List<Verifier> verifiers = new ArrayList<>();
        private final Mode mode;

        public MultiVerifier(Mode mode) { this.mode = mode; }

        public MultiVerifier add(Verifier v) { verifiers.add(v); return this; }

        public List<Verifier> verifiers() { return verifiers; }

        @Override
        public Verdict verify(String problem, String completion) {
            if (verifiers.isEmpty()) {
                return new Verdict(false, 0.0, "no verifiers configured");
            }
            int passes = 0;
            double rewardSum = 0.0;
            List<String> failures = new ArrayList<>();
            for (Verifier v : verifiers) {
                Verdict vd = v.verify(problem, completion);
                if (vd.isCorrect()) passes++;
                rewardSum += vd.reward();
                if (!vd.isCorrect() && vd.reason() != null && !vd.reason().isEmpty()) {
                    failures.add(v.name() + ": " + vd.reason());
                }
            }
            int n = verifiers.size();
            boolean correct;
            double confidence;
            switch (mode) {
                case ALL:
                    correct = passes == n;
                    confidence = correct ? 1.0 : 0.0;
                    break;
                case ANY:
                    correct = passes > 0;
                    confidence = correct ? 1.0 : 0.0;
                    break;
                case MAJORITY:
                    correct = passes * 2 > n;
                    confidence = correct ? 1.0 : 0.0;
                    break;
                case AVERAGE:
                default:
                    correct = passes > 0;
                    confidence = rewardSum / n;
                    break;
            }
            String reason = failures.isEmpty() ? "" : String.join("; ", failures);
            return new Verdict(correct, confidence, reason);
        }

        @Override
        public String name() {
            return "Multi(" + mode + ", " + verifiers.size() + ")";
        }
    }
}
