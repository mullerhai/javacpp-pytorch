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
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The concrete verifiers.
 *
 * <p>All of them are deterministic and allocation-light, because they run
 * once per rollout per verifier — in a GRPO run with a group of 8 and 1000
 * prompts that is 8000 calls per step.</p>
 */
public final class Verifiers {

    private Verifiers() {}

    // =====================================================================
    // Exact / normalised match
    // =====================================================================

    /**
     * Checks whether the completion contains the expected answer, after
     * normalising whitespace, case and common punctuation.
     */
    public static final class ExactMatchVerifier implements Verifier {
        private final boolean normalize;
        private final boolean caseSensitive;

        public ExactMatchVerifier() { this(true, false); }

        public ExactMatchVerifier(boolean normalize, boolean caseSensitive) {
            this.normalize = normalize;
            this.caseSensitive = caseSensitive;
        }

        @Override
        public Verdict verify(String problem, String completion) {
            if (problem == null || completion == null) {
                return new Verdict(false, 0.0, "null input");
            }
            // The expected answer is taken from the problem's "#### <answer>"
            // marker (GSM8K style) or from the whole problem when absent.
            String expected = extractMarkedAnswer(problem);
            if (expected == null) expected = problem;
            String got = extractMarkedAnswer(completion);
            if (got == null) got = completion;

            String a = normalize ? normalizeText(got) : got;
            String b = normalize ? normalizeText(expected) : expected;
            if (!caseSensitive) {
                a = a.toLowerCase(Locale.ROOT);
                b = b.toLowerCase(Locale.ROOT);
            }
            boolean ok = a.equals(b);
            // A partial credit variant: the expected answer appears inside
            // the completion. Useful when the model wraps its answer in
            // prose ("Therefore, the answer is 42.").
            if (!ok && normalize) {
                ok = a.contains(b) && b.length() > 0;
            }
            return new Verdict(ok, ok ? 1.0 : 0.0, ok ? "" : "expected '" + b + "', got '" + a + "'");
        }

        @Override
        public String name() { return "ExactMatch"; }
    }

    /**
     * Checks whether the completion matches a regular expression.
     */
    public static final class RegexVerifier implements Verifier {
        private final Pattern pattern;
        private final int group;

        public RegexVerifier(String regex) { this(regex, 0); }

        public RegexVerifier(String regex, int group) {
            this.pattern = Pattern.compile(regex, Pattern.DOTALL);
            this.group = group;
        }

        @Override
        public Verdict verify(String problem, String completion) {
            if (completion == null) return new Verdict(false, 0.0, "null completion");
            Matcher m = pattern.matcher(completion);
            if (!m.find()) return new Verdict(false, 0.0, "no match for " + pattern.pattern());
            String captured = group < m.groupCount() ? m.group(group) : m.group();
            return new Verdict(true, 1.0, captured);
        }

        @Override
        public String name() { return "Regex(" + pattern.pattern() + ")"; }
    }

    // =====================================================================
    // Mathematics
    // =====================================================================

    /**
     * Verifies a mathematical answer by numeric equivalence.
     *
     * <p>Handles the usual formatting differences: thousands separators,
     * currency symbols, LaTeX wrappers ({@code \boxed{...}}), trailing
     * periods, fractions ({@code 3/4}), and scientific notation.</p>
     */
    public static final class MathAnswerVerifier implements Verifier {
        private final double tolerance;

        public MathAnswerVerifier() { this(1e-6); }

        public MathAnswerVerifier(double tolerance) { this.tolerance = tolerance; }

        @Override
        public Verdict verify(String problem, String completion) {
            String expected = extractMarkedAnswer(problem);
            if (expected == null) expected = problem;
            String got = extractMarkedAnswer(completion);
            if (got == null) got = completion;

            Double e = parseNumber(expected);
            Double g = parseNumber(got);
            if (e == null) {
                // Not a numeric problem — fall back to normalised text match.
                return new ExactMatchVerifier().verify(problem, completion);
            }
            if (g == null) {
                return new Verdict(false, 0.0, "could not parse a number from '" + got + "'");
            }
            double diff = Math.abs(e - g);
            double scale = Math.max(1.0, Math.abs(e));
            boolean ok = diff / scale <= tolerance;
            return new Verdict(ok, ok ? 1.0 : 0.0,
                    ok ? "" : "expected " + e + ", got " + g);
        }

        @Override
        public String name() { return "MathAnswer"; }
    }

    // =====================================================================
    // Code
    // =====================================================================

    /**
     * Verifies code by running the supplied tests.
     *
     * <p>The test runner is injected so that this class stays free of any
     * dependency on a specific sandboxing mechanism: the caller supplies a
     * function that runs the candidate code against the tests and reports
     * whether they passed.</p>
     */
    public static final class CodeTestVerifier implements Verifier {

        /** A sandboxed test runner. */
        public interface TestRunner {
            /**
             * Runs the candidate code against the tests.
             *
             * @param candidate the model's code
             * @param tests     the test source
             * @return true if all tests pass
             */
            boolean run(String candidate, String tests);
        }

        private final TestRunner runner;
        private final String tests;

        public CodeTestVerifier(String tests, TestRunner runner) {
            this.tests = tests;
            this.runner = runner;
        }

        @Override
        public Verdict verify(String problem, String completion) {
            if (completion == null) return new Verdict(false, 0.0, "null completion");
            String code = extractCodeBlock(completion);
            if (code == null) code = completion;
            try {
                boolean ok = runner.run(code, tests);
                return new Verdict(ok, ok ? 1.0 : 0.0, ok ? "" : "tests failed");
            } catch (Throwable t) {
                return new Verdict(false, 0.0, "test runner error: " + t);
            }
        }

        @Override
        public String name() { return "CodeTest"; }
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /**
     * Extracts the content of a {@code #### <answer>} marker, if present.
     */
    public static String extractMarkedAnswer(String text) {
        if (text == null) return null;
        Matcher m = Pattern.compile("####\\s*(.+?)(?:\\n|$)").matcher(text);
        if (m.find()) return m.group(1).trim();
        return null;
    }

    /**
     * Extracts the content of the last fenced code block, if present.
     *
     * <p>The fences are paired by scanning for successive occurrences of
     * {@code ```}; the content of the final complete pair is returned.</p>
     */
    public static String extractCodeBlock(String text) {
        if (text == null) return null;
        int open = text.indexOf("```");
        String last = null;
        while (open >= 0) {
            int close = text.indexOf("```", open + 3);
            if (close < 0) {
                // Unterminated fence: take everything after its newline.
                int nl = text.indexOf('\n', open);
                return nl < 0 ? "" : text.substring(nl + 1);
            }
            int nl = text.indexOf('\n', open);
            if (nl < 0 || nl > close) {
                // No newline inside the fence: an inline code span, not a block.
                open = text.indexOf("```", close + 3);
                continue;
            }
            last = text.substring(nl + 1, close).strip();
            open = text.indexOf("```", close + 3);
        }
        return last;
    }

    /**
     * Strips a LaTeX {@code \boxed{...}} wrapper and common decorations.
     *
     * <p>The brace matching starts at depth 1 (the opening brace of
     * {@code \boxed{} is already consumed by the search index), so nested
     * braces are handled correctly.</p>
     */
    public static String stripBoxed(String s) {
        if (s == null) return null;
        String t = s.trim();
        int i = t.indexOf("\\boxed{");
        if (i >= 0) {
            int depth = 1;
            int start = i + "\\boxed{".length();
            for (int j = start; j < t.length(); j++) {
                char c = t.charAt(j);
                if (c == '{') depth++;
                else if (c == '}') {
                    depth--;
                    if (depth == 0) return t.substring(start, j);
                }
            }
        }
        // \text{...} / \mathrm{...} wrappers
        t = t.replaceAll("\\\\(?:text|mathrm|mathbf)\\{([^}]*)\\}", "$1");
        return t;
    }

    /**
     * Normalises a string for comparison: strips LaTeX wrappers, currency
     * symbols, thousands separators, collapses whitespace, and drops a
     * trailing period.
     */
    public static String normalizeText(String s) {
        if (s == null) return "";
        String t = stripBoxed(s);
        t = t.replace("$", "").replace("\\%", "%");
        t = t.replaceAll("[,$£€¥￥]", "");
        t = t.replaceAll("\\\\left|\\\\right", "");
        t = t.replaceAll("\\s+", " ").trim();
        // Drop a trailing sentence period but keep decimal points.
        while (t.endsWith(".")) t = t.substring(0, t.length() - 1).trim();
        return t;
    }

    /**
     * Parses a number out of a string, handling fractions and the common
     * decorations. Returns null when no number can be found.
     */
    public static Double parseNumber(String s) {
        if (s == null) return null;
        String t = stripBoxed(s).trim();
        // A simple fraction: "3/4" or "-3 / 4"
        Matcher frac = Pattern.compile("^([-+]?\\d+(?:\\.\\d+)?)\\s*/\\s*(\\d+(?:\\.\\d+)?)$").matcher(t);
        if (frac.matches()) {
            double num = Double.parseDouble(frac.group(1));
            double den = Double.parseDouble(frac.group(2));
            if (den == 0.0) return null;
            return num / den;
        }
        // Otherwise, find the first numeric literal.
        Matcher m = Pattern.compile("[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?").matcher(t);
        if (m.find()) {
            try {
                return Double.parseDouble(m.group());
            } catch (NumberFormatException e) {
                return null;
            }
        }
        return null;
    }

    /**
     * A convenience factory for the common "any of these" case.
     */
    public static Verifier anyOf(Verifier... vs) {
        Verifier.MultiVerifier m = new Verifier.MultiVerifier(Verifier.MultiVerifier.Mode.ANY);
        for (Verifier v : vs) m.add(v);
        return m;
    }

    /**
     * A convenience factory for the common "all of these" case.
     */
    public static Verifier allOf(Verifier... vs) {
        Verifier.MultiVerifier m = new Verifier.MultiVerifier(Verifier.MultiVerifier.Mode.ALL);
        for (Verifier v : vs) m.add(v);
        return m;
    }
}
