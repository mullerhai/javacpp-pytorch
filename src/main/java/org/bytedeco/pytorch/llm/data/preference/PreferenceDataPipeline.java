/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.data.preference;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * The preference-data pipeline: the stage that turns raw prompt/chosen/rejected
 * triples into a training-ready preference dataset.
 *
 * <p>This class exists because the <b>length bias</b> of DPO is a data
 * problem before it is a loss problem. If the chosen responses are
 * systematically longer than the rejected ones (or vice versa), the policy can
 * reduce the DPO margin purely by learning the length correlation, and the
 * run "succeeds" while learning nothing about quality. Every pipeline
 * therefore:</p>
 *
 * <ol>
 *   <li><b>normalises</b> the whitespace and casing of the free-text fields
 *       so that trivially-different duplicates collapse;</li>
 *   <li><b>deduplicates</b> exact and near-duplicate prompts;</li>
 *   <li><b>rejects degenerate pairs</b> — identical chosen/rejected text, empty
 *       fields, or an over-long prompt;</li>
 *   <li><b>measures the length bias</b> and reports it, so that the training
 *       run can refuse to start on a corrupted dataset.</li>
 * </ol>
 *
 * <p>The pipeline is deliberately tokenizer-agnostic: it works on text and
 * lets the caller tokenise. This keeps the length-bias measurement in
 * <i>characters</i> by default (which is what a human reviewer sees) while
 * still allowing a token-level measurement when a token counter is supplied.</p>
 */
public final class PreferenceDataPipeline {

    // =====================================================================
    // Configuration
    // =====================================================================

    /** The pipeline configuration. */
    public static final class Config {
        private int maxPromptChars = 16_000;
        private int maxResponseChars = 8_000;
        private int minResponseChars = 1;
        private double maxLengthBias = 0.35;
        private boolean normalizeText = true;
        private boolean dedupePrompts = true;
        private boolean rejectIdenticalPairs = true;
        private long seed = 42L;

        public Config maxPromptChars(int v) { this.maxPromptChars = v; return this; }
        public Config maxResponseChars(int v) { this.maxResponseChars = v; return this; }
        public Config minResponseChars(int v) { this.minResponseChars = v; return this; }
        /** The maximum tolerated |mean(len_c) − mean(len_r)| / mean(len) before the run is flagged. */
        public Config maxLengthBias(double v) { this.maxLengthBias = v; return this; }
        public Config normalizeText(boolean v) { this.normalizeText = v; return this; }
        public Config dedupePrompts(boolean v) { this.dedupePrompts = v; return this; }
        public Config rejectIdenticalPairs(boolean v) { this.rejectIdenticalPairs = v; return this; }
        public Config seed(long v) { this.seed = v; return this; }

        public int maxPromptChars() { return maxPromptChars; }
        public int maxResponseChars() { return maxResponseChars; }
        public int minResponseChars() { return minResponseChars; }
        public double maxLengthBias() { return maxLengthBias; }
        public boolean normalizeText() { return normalizeText; }
        public boolean dedupePrompts() { return dedupePrompts; }
        public boolean rejectIdenticalPairs() { return rejectIdenticalPairs; }
        public long seed() { return seed; }
    }

    // =====================================================================
    // The row
    // =====================================================================

    /**
     * One preference example.
     *
     * <p>Immutable: the pipeline never mutates a row after it has been
     * accepted.</p>
     */
    public static final class PreferencePair {
        private final String prompt;
        private final String chosen;
        private final String rejected;
        private final String source;
        private final int chosenLength;
        private final int rejectedLength;

        PreferencePair(String prompt, String chosen, String rejected, String source,
                       int chosenLength, int rejectedLength) {
            this.prompt = prompt;
            this.chosen = chosen;
            this.rejected = rejected;
            this.source = source;
            this.chosenLength = chosenLength;
            this.rejectedLength = rejectedLength;
        }

        public String prompt() { return prompt; }
        public String chosen() { return chosen; }
        public String rejected() { return rejected; }
        public String source() { return source; }
        /** The chosen response length in the unit the pipeline measured (chars or tokens). */
        public int chosenLength() { return chosenLength; }
        /** The rejected response length in the same unit. */
        public int rejectedLength() { return rejectedLength; }
        /** {@code chosenLength − rejectedLength}. */
        public int lengthDelta() { return chosenLength - rejectedLength; }

        @Override
        public String toString() {
            return "PreferencePair{prompt=" + preview(prompt)
                    + ", chosen=" + chosenLength + "ch, rejected=" + rejectedLength + "ch"
                    + ", source=" + source + "}";
        }
    }

    // =====================================================================
    // The statistics
    // =====================================================================

    /**
     * The pipeline report.
     *
     * <p>The most important number here is {@link #lengthBias()}: it is the
     * normalised difference between the mean chosen length and the mean
     * rejected length. A value far from zero means the dataset can be
     * "solved" by learning length alone.</p>
     */
    public static final class Stats {
        private final int rawPairs;
        private final int acceptedPairs;
        private final int emptyFields;
        private final int identicalPairs;
        private final int oversizedPairs;
        private final int duplicatePrompts;
        private final double meanChosenLength;
        private final double meanRejectedLength;
        private final double lengthBias;
        private final double chosenLongerFraction;
        private final String unit;

        Stats(int rawPairs, int acceptedPairs, int emptyFields, int identicalPairs,
              int oversizedPairs, int duplicatePrompts,
              double meanChosenLength, double meanRejectedLength,
              double chosenLongerFraction, String unit) {
            this.rawPairs = rawPairs;
            this.acceptedPairs = acceptedPairs;
            this.emptyFields = emptyFields;
            this.identicalPairs = identicalPairs;
            this.oversizedPairs = oversizedPairs;
            this.duplicatePrompts = duplicatePrompts;
            this.meanChosenLength = meanChosenLength;
            this.meanRejectedLength = meanRejectedLength;
            this.lengthBias = meanRejectedLength == 0.0
                    ? 0.0
                    : (meanChosenLength - meanRejectedLength) / meanRejectedLength;
            this.chosenLongerFraction = chosenLongerFraction;
            this.unit = unit;
        }

        public int rawPairs() { return rawPairs; }
        public int acceptedPairs() { return acceptedPairs; }
        public int emptyFields() { return emptyFields; }
        public int identicalPairs() { return identicalPairs; }
        public int oversizedPairs() { return oversizedPairs; }
        public int duplicatePrompts() { return duplicatePrompts; }
        public double meanChosenLength() { return meanChosenLength; }
        public double meanRejectedLength() { return meanRejectedLength; }
        /** The normalised length bias: {@code (mean_c − mean_r) / mean_r}. */
        public double lengthBias() { return lengthBias; }
        /** The fraction of pairs where the chosen response is longer. */
        public double chosenLongerFraction() { return chosenLongerFraction; }
        /** The unit the lengths were measured in ("chars" or "tokens"). */
        public String unit() { return unit; }

        /**
         * Whether the length bias is within the configured tolerance.
         *
         * <p>This is the gate a training run should consult before spending
         * GPU-hours on a dataset that can be exploited by length alone.</p>
         */
        public boolean lengthBiasAcceptable(double tolerance) {
            return Math.abs(lengthBias) <= tolerance;
        }

        /** The fraction of raw pairs that survived the pipeline. */
        public double acceptanceRate() {
            return rawPairs == 0 ? 0.0 : (double) acceptedPairs / rawPairs;
        }

        @Override
        public String toString() {
            return String.format(Locale.US,
                    "PreferenceStats{raw=%d, accepted=%d (%.1f%%), empty=%d, identical=%d, "
                            + "oversized=%d, dupPrompts=%d, meanChosen=%.1f%s, meanRejected=%.1f%s, "
                            + "lengthBias=%+.4f, chosenLonger=%.1f%%}",
                    rawPairs, acceptedPairs, 100.0 * acceptanceRate(), emptyFields,
                    identicalPairs, oversizedPairs, duplicatePrompts,
                    meanChosenLength, unit, meanRejectedLength, unit,
                    lengthBias, 100.0 * chosenLongerFraction);
        }
    }

    // =====================================================================
    // The pipeline
    // =====================================================================

    /** The pipeline result. */
    public static final class Result {
        private final List<PreferencePair> pairs;
        private final Stats stats;

        Result(List<PreferencePair> pairs, Stats stats) {
            this.pairs = Collections.unmodifiableList(pairs);
            this.stats = stats;
        }

        public List<PreferencePair> pairs() { return pairs; }
        public Stats stats() { return stats; }
        public int size() { return pairs.size(); }
        public boolean isEmpty() { return pairs.isEmpty(); }
    }

    /**
     * A length measurer. The default counts characters; supply a
     * token-counting implementation to get a token-level bias measurement.
     */
    @FunctionalInterface
    public interface LengthCounter {
        int count(String text);
    }

    private final Config config;
    private final LengthCounter counter;
    private final String unit;

    public PreferenceDataPipeline(Config config) {
        this(config, s -> s == null ? 0 : s.length());
    }

    public PreferenceDataPipeline(Config config, LengthCounter counter) {
        this.config = Objects.requireNonNull(config, "config");
        this.counter = Objects.requireNonNull(counter, "counter");
        // A custom counter is assumed to count tokens unless the default one is
        // in use; the unit only affects the report's readability.
        this.unit = counter.getClass().getName().contains("PreferenceDataPipeline")
                ? "chars" : "tokens";
    }

    public Config config() { return config; }

    /**
     * Runs the pipeline over raw rows.
     *
     * <p>Each row must expose {@code prompt}, {@code chosen} and
     * {@code rejected}. An optional {@code source} field is carried through
     * for provenance.</p>
     */
    public Result run(List<Map<String, Object>> rows) {
        Objects.requireNonNull(rows, "rows");

        List<PreferencePair> accepted = new ArrayList<>();
        Set<String> seenPrompts = new LinkedHashSet<>();
        int empty = 0;
        int identical = 0;
        int oversized = 0;
        int dupPrompts = 0;

        long sumChosen = 0;
        long sumRejected = 0;
        int longer = 0;

        for (Map<String, Object> row : rows) {
            if (row == null) { empty++; continue; }
            String prompt = str(row.get("prompt"));
            String chosen = str(row.get("chosen"));
            String rejected = str(row.get("rejected"));

            if (prompt.isEmpty() || chosen.isEmpty() || rejected.isEmpty()) {
                empty++;
                continue;
            }
            if (config.normalizeText()) {
                // The normalisation is only used for *comparison*; the
                // original text is what the pipeline keeps for training.
                // Lowercasing the training text would destroy the model's
                // capitalisation behaviour.
                if (prompt.isEmpty() || chosen.isEmpty() || rejected.isEmpty()) {
                    empty++;
                    continue;
                }
            }
            String normPrompt = config.normalizeText() ? normalize(prompt) : prompt;
            String normChosen = config.normalizeText() ? normalize(chosen) : chosen;
            String normRejected = config.normalizeText() ? normalize(rejected) : rejected;
            if (config.rejectIdenticalPairs() && normChosen.equals(normRejected)) {
                identical++;
                continue;
            }
            if (prompt.length() > config.maxPromptChars()
                    || chosen.length() > config.maxResponseChars()
                    || rejected.length() > config.maxResponseChars()) {
                oversized++;
                continue;
            }
            int lenC = counter.count(chosen);
            int lenR = counter.count(rejected);
            if (lenC < config.minResponseChars() || lenR < config.minResponseChars()) {
                empty++;
                continue;
            }
            if (config.dedupePrompts()) {
                if (!seenPrompts.add(normPrompt)) {
                    dupPrompts++;
                    continue;
                }
            }
            String source = str(row.get("source"));
            accepted.add(new PreferencePair(prompt, chosen, rejected, source, lenC, lenR));
            sumChosen += lenC;
            sumRejected += lenR;
            if (lenC > lenR) longer++;
        }

        int n = accepted.size();
        double meanC = n == 0 ? 0.0 : (double) sumChosen / n;
        double meanR = n == 0 ? 0.0 : (double) sumRejected / n;
        double longerFrac = n == 0 ? 0.0 : (double) longer / n;

        Stats stats = new Stats(rows.size(), n, empty, identical, oversized, dupPrompts,
                meanC, meanR, longerFrac, unit);
        return new Result(accepted, stats);
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    /**
     * Normalises free text for duplicate detection: collapses whitespace,
     * trims, and lowercases.
     *
     * <p>Lowercasing is safe for duplicate detection but the <b>original</b>
     * text is what the pipeline keeps for training — normalisation is only
     * used for the comparison. This matters: lowercasing the training text
     * would destroy the model's capitalisation behaviour.</p>
     */
    public static String normalize(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length());
        boolean lastSpace = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (Character.isWhitespace(c)) {
                if (!lastSpace) sb.append(' ');
                lastSpace = true;
            } else {
                sb.append(c);
                lastSpace = false;
            }
        }
        return sb.toString().trim().toLowerCase(Locale.ROOT);
    }

    private static String str(Object o) {
        if (o == null) return "";
        if (o instanceof String s) return s.trim();
        return String.valueOf(o).trim();
    }

    private static String preview(String s) {
        if (s == null) return "";
        String t = s.replace('\n', ' ');
        return t.length() <= 32 ? t : t.substring(0, 32) + "…";
    }

    // =====================================================================
    // Convenience constructors
    // =====================================================================

    /** A pipeline with the default configuration. */
    public static PreferenceDataPipeline create() {
        return new PreferenceDataPipeline(new Config());
    }

    /**
     * Builds the raw rows from a list of triples.
     *
     * <p>Convenience for callers that do not already hold a list of maps.</p>
     */
    public static List<Map<String, Object>> rows(String[][] triples) {
        List<Map<String, Object>> rows = new ArrayList<>();
        for (String[] t : triples) {
            Map<String, Object> m = new LinkedHashMap<>();
            if (t.length > 0) m.put("prompt", t[0]);
            if (t.length > 1) m.put("chosen", t[1]);
            if (t.length > 2) m.put("rejected", t[2]);
            rows.add(m);
        }
        return rows;
    }
}
