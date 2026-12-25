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

/**
 * A rubric: a structured, checkable specification of what a good response
 * looks like.
 *
 * <p>The rubric-based reward is the third tier of the reward hierarchy, and
 * it exists because neither a binary verifier nor a learned RM generalises
 * to open-ended tasks:</p>
 *
 * <ul>
 *   <li>A <b>verifier</b> needs a ground-truth answer. It cannot score
 *       "write a helpful email to my manager about a delayed shipment".</li>
 *   <li>A <b>learned RM</b> generalises, but it is trained on human
 *       preferences that are expensive to collect and easy to hack.</li>
 *   <li>A <b>rubric</b> decomposes the quality of an open-ended response into
 *       a handful of explicit, auditable criteria, each of which is scored
 *       independently. The score is then a weighted sum, so it is
 *       interpretable and easy to debug.</li>
 * </ul>
 *
 * <p>The 2026 guidance describes this as "SWE-TRACE-style conditional
 * scoring": each rubric item carries the condition under which it applies,
 * so an irrelevant criterion contributes zero rather than dragging the score
 * down. This matters for RL: a rubric with inapplicable items would
 * otherwise produce a systematically depressed reward and a biased
 * gradient.</p>
 *
 * <p>Each rubric item is scored by a {@link RubricJudge}. The judge may be
 * an LLM, a programmatic check, or a heuristic — the rubric itself is
 * agnostic.</p>
 */
public final class Rubric {

    /**
     * How an item is scored and under which condition it applies.
     *
     * <p>The {@code description} is the human-readable criterion (it is what
     * an LLM judge is shown). The optional {@code patterns} field holds the
     * machine-checkable form used by {@code KeywordJudge}: a
     * {@code ;}-separated list of literals or {@code /regex/} forms.
     *
     * <p>Keeping the two separate matters: overloading the description with
     * patterns makes the item unreadable for an LLM judge, while having no
     * pattern field makes the deterministic judge unusable.</p>
     */
    public static final class Item {
        private final String name;
        private final String description;
        private final String patterns;
        private final double weight;
        private final Condition condition;
        private final Double threshold;

        public Item(String name, String description, double weight) {
            this(name, description, null, weight, Condition.ALWAYS, null);
        }

        public Item(String name, String description, double weight,
                    Condition condition, Double threshold) {
            this(name, description, null, weight, condition, threshold);
        }

        public Item(String name, String description, String patterns, double weight,
                    Condition condition, Double threshold) {
            this.name = name;
            this.description = description;
            this.patterns = patterns;
            this.weight = weight;
            this.condition = condition;
            this.threshold = threshold;
        }

        /**
         * A copy of this item with machine-checkable patterns attached.
         */
        public Item withPatterns(String p) {
            return new Item(name, description, p, weight, condition, threshold);
        }

        public String name() { return name; }
        public String description() { return description; }

        /**
         * The machine-checkable patterns, or null when the item is only
         * judgeable by a model.
         */
        public String patterns() { return patterns; }

        public double weight() { return weight; }
        public Condition condition() { return condition; }
        public Double threshold() { return threshold; }

        /**
         * Whether this item applies to the given problem.
         */
        public boolean appliesTo(String problem) {
            return condition.test(problem);
        }

        @Override
        public String toString() {
            return "Item{" + name + ", w=" + weight + ", cond=" + condition + '}';
        }
    }

    /**
     * The applicability condition of a rubric item.
     */
    public interface Condition {
        boolean test(String problem);

        /** Always applicable. */
        Condition ALWAYS = p -> true;

        /** Applies only when the problem mentions the given keyword. */
        static Condition mentions(String keyword) {
            String k = keyword.toLowerCase();
            return p -> p != null && p.toLowerCase().contains(k);
        }

        /** Applies only when the problem matches the given regex. */
        static Condition matches(String regex) {
            java.util.regex.Pattern pat = java.util.regex.Pattern.compile(regex,
                    java.util.regex.Pattern.CASE_INSENSITIVE);
            return p -> p != null && pat.matcher(p).find();
        }
    }

    /**
     * A scored rubric item.
     */
    public static final class Scored {
        private final Item item;
        private final double score;
        private final boolean applicable;
        private final String rationale;

        public Scored(Item item, double score, boolean applicable, String rationale) {
            this.item = item;
            this.score = score;
            this.applicable = applicable;
            this.rationale = rationale;
        }

        public Item item() { return item; }
        public double score() { return score; }
        public boolean applicable() { return applicable; }
        public String rationale() { return rationale; }

        /** The weighted contribution, zero when the item does not apply. */
        public double weighted() { return applicable ? item.weight() * score : 0.0; }
    }

    /**
     * The final rubric evaluation.
     */
    public static final class Result {
        private final List<Scored> scored;
        private final double totalWeight;
        private final double earnedWeight;

        public Result(List<Scored> scored) {
            this.scored = scored;
            double tw = 0, ew = 0;
            for (Scored s : scored) {
                if (s.applicable()) {
                    tw += s.item().weight();
                    ew += s.weighted();
                }
            }
            this.totalWeight = tw;
            this.earnedWeight = ew;
        }

        public List<Scored> scored() { return scored; }

        /**
         * The normalised score in [0, 1].
         *
         * <p>Normalising by the <b>applicable</b> weight (not the total
         * weight) is the key detail: it keeps the score comparable across
         * problems with different rubric subsets, so the RL advantage
         * computation is not biased by which criteria happened to apply.</p>
         */
        public double score() {
            return totalWeight <= 0 ? 0.0 : earnedWeight / totalWeight;
        }

        /** The raw (unnormalised) weighted sum. */
        public double rawScore() { return earnedWeight; }

        public double totalApplicableWeight() { return totalWeight; }

        @Override
        public String toString() {
            return String.format("RubricResult{%.4f, earned=%.3f/%.3f}",
                    score(), earnedWeight, totalWeight);
        }
    }

    private final String name;
    private final List<Item> items = new ArrayList<>();

    public Rubric(String name) { this.name = name; }

    public Rubric add(Item item) { items.add(item); return this; }

    public Rubric add(String name, String description, double weight) {
        return add(new Item(name, description, weight));
    }

    /**
     * Adds an item with machine-checkable patterns.
     */
    public Rubric add(String name, String description, String patterns, double weight) {
        return add(new Item(name, description, patterns, weight, Condition.ALWAYS, null));
    }

    public String name() { return name; }
    public List<Item> items() { return items; }

    /**
     * Evaluates a completion against this rubric.
     *
     * @param judge   the judge that scores each applicable item
     * @param problem the task statement
     * @param completion the model's response
     */
    public Result evaluate(RubricJudge judge, String problem, String completion) {
        List<Scored> out = new ArrayList<>();
        for (Item item : items) {
            if (!item.appliesTo(problem)) {
                out.add(new Scored(item, 0.0, false, "not applicable"));
                continue;
            }
            double s;
            String why;
            try {
                RubricJudge.Score sc = judge.score(item, problem, completion);
                s = sc.value();
                why = sc.rationale();
            } catch (Throwable t) {
                s = 0.0;
                why = "judge error: " + t;
            }
            // A per-item threshold, if present, converts the judge's
            // continuous score into a pass/fail contribution.
            if (item.threshold() != null) {
                boolean pass = s >= item.threshold();
                s = pass ? 1.0 : 0.0;
                why = why + " [threshold " + item.threshold() + " -> " + (pass ? "pass" : "fail") + "]";
            }
            s = Math.max(0.0, Math.min(1.0, s));
            out.add(new Scored(item, s, true, why));
        }
        return new Result(out);
    }
}
