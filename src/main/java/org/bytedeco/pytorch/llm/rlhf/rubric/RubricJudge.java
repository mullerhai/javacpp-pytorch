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
package org.bytedeco.pytorch.llm.rlhf.rubric;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Judges that score a rubric item.
 *
 * <p>Three implementations are provided, in increasing sophistication:</p>
 * <ol>
 *   <li>{@link KeywordJudge} — deterministic, pattern-based. Free, but
 *       shallow.</li>
 *   <li>{@link HeuristicJudge} — deterministic, structural checks
 *       (length, presence of sections, absence of hedging).</li>
 *   <li>{@link LlmJudge} — delegates to an LLM with a strict output
 *       format. This is the production path for open-ended tasks.</li>
 * </ol>
 */
public interface RubricJudge {

    /**
     * Scores one rubric item.
     */
    final class Score {
        private final double value;
        private final String rationale;

        public Score(double value, String rationale) {
            this.value = value;
            this.rationale = rationale;
        }

        public double value() { return value; }
        public String rationale() { return rationale; }
    }

    /**
     * Scores a rubric item against a completion.
     */
    Score score(Rubric.Item item, String problem, String completion);

    /**
     * A judge that checks for the presence of required keywords or
     * patterns in the completion.
     *
     * <p>The item's {@code patterns} field is interpreted as a list of
     * patterns separated by {@code ;}. Each pattern is either a literal
     * substring or a regular expression when it is wrapped in
     * {@code /.../}. The score is the fraction of patterns found, so
     * partial credit is natural.</p>
     *
     * <p>When the item has no patterns, the judge falls back to the
     * description — which keeps the simple "criterion text doubles as the
     * pattern" usage working, while the explicit {@code patterns} field
     * lets the description stay readable for an LLM judge.</p>
     */
    final class KeywordJudge implements RubricJudge {
        @Override
        public Score score(Rubric.Item item, String problem, String completion) {
            if (completion == null) return new Score(0.0, "empty completion");
            String criteria = item.patterns() != null ? item.patterns() : item.description();
            if (criteria == null || criteria.trim().isEmpty()) {
                return new Score(1.0, "no criteria");
            }
            String[] parts = criteria.split(";");
            int hit = 0;
            List<String> missing = new ArrayList<>();
            for (String raw : parts) {
                String p = raw.trim();
                if (p.isEmpty()) continue;
                boolean found;
                if (p.length() > 2 && p.startsWith("/") && p.endsWith("/")) {
                    String regex = p.substring(1, p.length() - 1);
                    try {
                        found = Pattern.compile(regex, Pattern.CASE_INSENSITIVE | Pattern.DOTALL)
                                .matcher(completion).find();
                    } catch (Exception e) {
                        found = completion.toLowerCase().contains(regex.toLowerCase());
                    }
                } else {
                    found = completion.toLowerCase().contains(p.toLowerCase());
                }
                if (found) hit++;
                else missing.add(p);
            }
            double v = parts.length == 0 ? 1.0 : (double) hit / parts.length;
            return new Score(v, missing.isEmpty() ? "all present"
                    : "missing: " + String.join(", ", missing));
        }
    }

    /**
     * A judge that applies structural heuristics: response length, presence
     * of markdown structure, and the absence of refusal/hedging phrases.
     */
    final class HeuristicJudge implements RubricJudge {
        private final int minChars;
        private final int maxChars;
        private final boolean penaliseHedging;

        public HeuristicJudge() { this(80, 8000, true); }

        public HeuristicJudge(int minChars, int maxChars, boolean penaliseHedging) {
            this.minChars = minChars;
            this.maxChars = maxChars;
            this.penaliseHedging = penaliseHedging;
        }

        private static final Pattern HEDGE = Pattern.compile(
                "(?i)\\b(i (?:cannot|can't|am unable|don't know)|as an ai|i'm sorry,? but|"
                        + "it is (?:difficult|not possible) to|i apologize)\\b");

        @Override
        public Score score(Rubric.Item item, String problem, String completion) {
            if (completion == null || completion.trim().isEmpty()) {
                return new Score(0.0, "empty completion");
            }
            int n = completion.length();
            double v = 1.0;
            List<String> notes = new ArrayList<>();
            if (n < minChars) {
                double ratio = (double) n / minChars;
                v *= Math.max(0.2, ratio);
                notes.add("too short (" + n + " < " + minChars + ")");
            }
            if (n > maxChars) {
                double ratio = (double) maxChars / n;
                v *= Math.max(0.2, ratio);
                notes.add("too long (" + n + " > " + maxChars + ")");
            }
            if (penaliseHedging && HEDGE.matcher(completion).find()) {
                v *= 0.3;
                notes.add("hedging/refusal phrase");
            }
            return new Score(Math.max(0.0, Math.min(1.0, v)),
                    notes.isEmpty() ? "ok" : String.join("; ", notes));
        }
    }

    /**
     * A judge backed by an LLM.
     *
     * <p>The prompt asks for a JSON object with a numeric score and a
     * rationale. The judge parses the first JSON object it finds, which is
     * robust against the model adding prose around it.</p>
     */
    final class LlmJudge implements RubricJudge {

        /** The callback that actually runs the LLM. */
        public interface Backend {
            /**
             * Sends a prompt and returns the model's raw response.
             */
            String complete(String systemPrompt, String userPrompt);
        }

        private final Backend backend;
        private final int maxScore;

        public LlmJudge(Backend backend) { this(backend, 10); }

        public LlmJudge(Backend backend, int maxScore) {
            this.backend = backend;
            this.maxScore = maxScore;
        }

        @Override
        public Score score(Rubric.Item item, String problem, String completion) {
            String sys = "You are a strict grader. Reply with ONLY a JSON object "
                    + "of the form {\"score\": <number 0.." + maxScore + ">, \"rationale\": \"<short>\"}. "
                    + "No markdown, no extra text.";
            String user = "Criterion: " + item.description() + "\n\n"
                    + "Task:\n" + problem + "\n\n"
                    + "Response:\n" + completion + "\n\n"
                    + "How well does the response satisfy the criterion?";
            String raw = backend.complete(sys, user);
            Double score = parseScore(raw);
            if (score == null) {
                // A malformed response is a failed judge, not a zero reward
                // for the policy: give it the neutral midpoint so a flaky
                // judge does not create a spurious gradient.
                return new Score(0.5, "unparseable judge output: "
                        + (raw == null ? "null" : raw.substring(0, Math.min(120, raw.length()))));
            }
            double v = Math.max(0.0, Math.min(1.0, score / maxScore));
            return new Score(v, raw == null ? "" : raw.trim());
        }

        /**
         * Extracts the numeric score from a JSON-ish response.
         */
        static Double parseScore(String raw) {
            if (raw == null) return null;
            Matcher m = Pattern.compile("\"score\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)").matcher(raw);
            if (m.find()) {
                try { return Double.parseDouble(m.group(1)); } catch (NumberFormatException e) { /* fall through */ }
            }
            m = Pattern.compile("(-?\\d+(?:\\.\\d+)?)").matcher(raw);
            if (m.find()) {
                try { return Double.parseDouble(m.group(1)); } catch (NumberFormatException e) { return null; }
            }
            return null;
        }
    }
}
