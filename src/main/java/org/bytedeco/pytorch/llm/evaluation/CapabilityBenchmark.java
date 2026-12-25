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

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The capability benchmark.
 *
 * <p>A benchmark that measures a single aggregate score is not useful for
 * deciding what to do next, because different capabilities respond
 * differently to a given intervention. A LoRA that improves math by 20%
 * and destroys code formatting by 15% has made the model worse, and an
 * aggregate number would hide that.</p>
 *
 * <p>This class therefore reports a <b>vector</b> of per-capability scores,
 * plus the two aggregate numbers that matter for decisions:</p>
 *
 * <ul>
 *   <li><b>Macro average</b> — the unweighted mean over capabilities. Use
 *       it to compare against the baseline: a drop here is a regression
 *       regardless of which capability caused it.</li>
 *   <li><b>Worst-capability score</b> — the minimum over capabilities.
 *       This is the number that correlates with deployment safety: a
 *       model that is excellent at 9 capabilities and broken at the
 *       10th is broken.</li>
 * </ul>
 *
 * <p>The benchmark is deliberately built on top of the {@link Verifier}
 * abstraction, so the same suite runs against programmatic verifiers
 * (deterministic, cheap) or a learned judge, and the results are directly
 * comparable across the two.</p>
 */
public final class CapabilityBenchmark {

    /**
     * One capability: a name, a set of problems, and the verifier that
     * decides whether a completion is correct.
     */
    public static final class Capability {
        private final String name;
        private final List<String> problems = new ArrayList<>();
        private final Verifier verifier;

        public Capability(String name, Verifier verifier) {
            this.name = name;
            this.verifier = verifier;
        }

        public String name() { return name; }
        public Verifier verifier() { return verifier; }
        public List<String> problems() { return problems; }

        public Capability add(String problem) { problems.add(problem); return this; }

        @Override
        public String toString() { return "Capability{" + name + ", n=" + problems.size() + '}'; }
    }

    /**
     * The per-capability result.
     */
    public static final class Result {
        private final String capability;
        private final int problems;
        private final int correct;
        private final double passAt1;
        private final double passAtK;
        private final int k;

        Result(String capability, int problems, int correct, double passAt1, double passAtK, int k) {
            this.capability = capability;
            this.problems = problems;
            this.correct = correct;
            this.passAt1 = passAt1;
            this.passAtK = passAtK;
            this.k = k;
        }

        public String capability() { return capability; }
        public int problems() { return problems; }
        public int correct() { return correct; }
        public double passAt1() { return passAt1; }
        public double passAtK() { return passAtK; }
        public int k() { return k; }

        @Override
        public String toString() {
            return String.format("%-22s pass@1=%.4f pass@%d=%.4f (%d/%d)",
                    capability, passAt1, k, passAtK, correct, problems);
        }
    }

    /**
     * The full benchmark report.
     */
    public static final class Report {
        private final List<Result> results;
        private final double macroAverage;
        private final double worstCapability;

        Report(List<Result> results) {
            this.results = results;
            double sum = 0.0;
            double worst = Double.MAX_VALUE;
            for (Result r : results) {
                sum += r.passAt1();
                worst = Math.min(worst, r.passAt1());
            }
            this.macroAverage = results.isEmpty() ? 0.0 : sum / results.size();
            this.worstCapability = results.isEmpty() ? 0.0 : worst;
        }

        public List<Result> results() { return results; }
        public double macroAverage() { return macroAverage; }
        public double worstCapability() { return worstCapability; }

        /**
         * The result for one capability.
         */
        public Result get(String capability) {
            for (Result r : results) if (r.capability().equals(capability)) return r;
            return null;
        }

        /**
         * Compares this report against a baseline report.
         *
         * <p>A capability is a <b>regression</b> when its pass@1 dropped by
         * more than the tolerance. This is the check that stops a change
         * from being shipped on the strength of an improved average.</p>
         */
        public Regression vs(Report baseline, double tolerance) {
            List<String> regressions = new ArrayList<>();
            List<String> improvements = new ArrayList<>();
            for (Result r : results) {
                Result b = baseline == null ? null : baseline.get(r.capability());
                if (b == null) continue;
                double delta = r.passAt1() - b.passAt1();
                if (delta < -tolerance) regressions.add(r.capability());
                else if (delta > tolerance) improvements.add(r.capability());
            }
            return new Regression(regressions, improvements, macroAverage - (baseline == null ? 0 : baseline.macroAverage()));
        }

        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder("Benchmark{\n");
            for (Result r : results) sb.append("  ").append(r).append('\n');
            sb.append(String.format("  macro=%.4f  worst=%.4f%n}", macroAverage, worstCapability));
            return sb.toString();
        }
    }

    /**
     * The regression comparison.
     */
    public static final class Regression {
        private final List<String> regressions;
        private final List<String> improvements;
        private final double macroDelta;

        Regression(List<String> regressions, List<String> improvements, double macroDelta) {
            this.regressions = regressions;
            this.improvements = improvements;
            this.macroDelta = macroDelta;
        }

        public List<String> regressions() { return regressions; }
        public List<String> improvements() { return improvements; }
        public double macroDelta() { return macroDelta; }

        /** Whether the change is safe to ship. */
        public boolean acceptable() { return regressions.isEmpty(); }

        @Override
        public String toString() {
            return String.format("Regression{regressions=%s, improvements=%s, macroDelta=%+.4f}",
                    regressions, improvements, macroDelta);
        }
    }

    /**
     * The sampler that produces a completion for a problem.
     */
    public interface Sampler {
        /**
         * @return the completions for the problem (one per sample)
         */
        List<String> sample(String problem, int numSamples);
    }

    private final List<Capability> capabilities = new ArrayList<>();
    private int samplesPerProblem = 1;

    public CapabilityBenchmark() {}

    public CapabilityBenchmark samplesPerProblem(int n) {
        this.samplesPerProblem = Math.max(1, n);
        return this;
    }

    public int samplesPerProblem() { return samplesPerProblem; }

    public CapabilityBenchmark add(Capability c) { capabilities.add(c); return this; }

    public List<Capability> capabilities() { return capabilities; }

    /**
     * Runs the benchmark.
     */
    public Report run(Sampler sampler) {
        List<Result> results = new ArrayList<>();
        for (Capability cap : capabilities) {
            List<int[]> counts = new ArrayList<>();
            int correct = 0;
            for (String problem : cap.problems()) {
                List<String> completions = sampler.sample(problem, samplesPerProblem);
                int c = 0;
                for (String comp : completions) {
                    if (cap.verifier().verify(problem, comp).isCorrect()) c++;
                }
                counts.add(new int[]{Math.max(completions.size(), 1), c});
                if (c > 0) correct++;
            }
            double passAt1 = cap.problems().isEmpty() ? 0.0 : (double) correct / cap.problems().size();
            double passAtK = PassAtK.mean(counts, samplesPerProblem);
            results.add(new Result(cap.name(), cap.problems().size(), correct,
                    passAt1, passAtK, samplesPerProblem));
        }
        return new Report(results);
    }

    /**
     * A convenience benchmark built from a map of capability name to
     * (problems, verifier).
     */
    public static CapabilityBenchmark of(Map<String, Verifier> verifiers,
                                         Map<String, List<String>> problems) {
        CapabilityBenchmark b = new CapabilityBenchmark();
        for (Map.Entry<String, Verifier> e : verifiers.entrySet()) {
            Capability cap = new Capability(e.getKey(), e.getValue());
            List<String> ps = problems.getOrDefault(e.getKey(), List.of());
            ps.forEach(cap::add);
            b.add(cap);
        }
        return b;
    }
}
