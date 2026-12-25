/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.rlhf.rubric;

import org.bytedeco.pytorch.llm.trl.RewardFunc;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * The <b>rubric reward</b>: turns a {@link Rubric} into a scalar reward for
 * the RL loop, with SWE-TRACE-style conditional scoring.
 *
 * <p>A raw rubric score is not directly usable as an RL reward for two
 * reasons, and this class fixes both.</p>
 *
 * <h3>1. The score must be centred, not bounded to [0, 1]</h3>
 *
 * <p>RL advantage computation (group-relative in GRPO, or a value baseline
 * in PPO) subtracts a baseline. A reward that is always in [0, 1] and
 * usually near 0.7 produces a <b>compressed</b> advantage — the differences
 * between good and bad responses vanish into the floating-point noise, and
 * the gradient becomes tiny.</p>
 *
 * <p>This class therefore exposes a configurable <b>reward range</b>
 * {@code [lo, hi]} (default {@code [-1, 1]}), so that the reward spans a
 * full symmetric interval around zero and the group-relative advantage has
 * room to breathe.</p>
 *
 * <h3>2. The inapplicable criteria must not dilute the score</h3>
 *
 * <p>This is the SWE-TRACE conditional-scoring point. A rubric for a
 * multi-criterion task has items that only apply to some problems. If the
 * score were {@code earnedWeight / totalWeight} with the <i>total</i>
 * weight in the denominator, an inapplicable item would silently drag the
 * score down for every sample of that problem type — a systematic, group-
 * correlated bias that the advantage computation would then amplify.</p>
 *
 * <p>{@link Rubric.Result} already normalises by the applicable weight;
 * this class preserves that and additionally reports which items were
 * skipped, so the bias is auditable rather than hidden.</p>
 *
 * <h3>Usage</h3>
 *
 * <pre>{@code
 * Rubric rubric = new Rubric("code_review")
 *         .add(new Rubric.Item("has_tests", "Includes unit tests", 2.0,
 *                 Rubric.Condition.mentions("test"), null));
 * RubricReward reward = new RubricReward(rubric, new RubricJudge.LlmJudge(backend));
 * double r = reward.reward(problem, completion);
 * }</pre>
 */
public final class RubricReward {

    /** The reward configuration. */
    public static final class Config {
        private double lo = -1.0;
        private double hi = 1.0;
        private boolean skipInapplicable = true;
        private boolean penaliseJudgeError = true;
        private double judgeErrorReward = 0.0;

        /**
         * The lower end of the reward range.
         *
         * <p>Keep the range symmetric around zero so that the reward's
         * distribution is centred — an asymmetric range shifts the baseline
         * and turns every advantage into a systematic drift.</p>
         */
        public Config lo(double v) { this.lo = v; return this; }
        /** The upper end of the reward range. */
        public Config hi(double v) {
            if (v <= lo) throw new IllegalArgumentException("hi must be greater than lo");
            this.hi = v; return this;
        }
        /**
         * Whether the inapplicable items are excluded from the score (the
         * SWE-TRACE conditional-scoring behaviour).
         */
        public Config skipInapplicable(boolean v) { this.skipInapplicable = v; return this; }
        /**
         * Whether a judge failure is treated as a zero score.
         *
         * <p>When false, the item keeps its neutral midpoint instead, which
         * avoids turning a flaky judge into a systematic negative
         * gradient.</p>
         */
        public Config penaliseJudgeError(boolean v) { this.penaliseJudgeError = v; return this; }
        /** The reward given to a failed judge when the failure is not penalised. */
        public Config judgeErrorReward(double v) { this.judgeErrorReward = v; return this; }

        public double lo() { return lo; }
        public double hi() { return hi; }
        public boolean skipInapplicable() { return skipInapplicable; }
        public boolean penaliseJudgeError() { return penaliseJudgeError; }
        public double judgeErrorReward() { return judgeErrorReward; }
    }

    /**
     * The detailed result of one rubric reward computation.
     */
    public static final class Detail {
        private final double reward;
        private final double rawScore;
        private final double totalApplicableWeight;
        private final int applicableItems;
        private final int skippedItems;
        private final List<String> skippedNames = new ArrayList<>();
        private final List<String> judgeErrors = new ArrayList<>();

        Detail(double reward, double rawScore, double totalApplicableWeight,
              int applicableItems, int skippedItems, Rubric.Result result) {
            this.reward = reward;
            this.rawScore = rawScore;
            this.totalApplicableWeight = totalApplicableWeight;
            this.applicableItems = applicableItems;
            this.skippedItems = skippedItems;
            if (result != null) {
                for (Rubric.Scored s : result.scored()) {
                    if (!s.applicable()) {
                        skippedNames.add(s.item().name());
                    } else if (s.rationale() != null && s.rationale().startsWith("judge error")) {
                        judgeErrors.add(s.item().name() + ": " + s.rationale());
                    }
                }
            }
        }

        /** The final reward, mapped into the configured range. */
        public double reward() { return reward; }
        /** The normalised rubric score in [0, 1]. */
        public double rawScore() { return rawScore; }
        public double totalApplicableWeight() { return totalApplicableWeight; }
        public int applicableItems() { return applicableItems; }
        /** The number of items skipped because their condition did not hold. */
        public int skippedItems() { return skippedItems; }
        /** The names of the skipped items. */
        public List<String> skippedNames() { return skippedNames; }
        /** The judge failures, if any. */
        public List<String> judgeErrors() { return judgeErrors; }

        @Override
        public String toString() {
            return String.format("RubricReward{reward=%.4f, raw=%.4f, applicable=%d, skipped=%d}",
                    reward, rawScore, applicableItems, skippedItems);
        }
    }

    private final Rubric rubric;
    private final RubricJudge judge;
    private final Config config;

    public RubricReward(Rubric rubric, RubricJudge judge) {
        this(rubric, judge, new Config());
    }

    public RubricReward(Rubric rubric, RubricJudge judge, Config config) {
        this.rubric = rubric;
        this.judge = judge;
        this.config = config != null ? config : new Config();
    }

    public Rubric rubric() { return rubric; }
    public RubricJudge judge() { return judge; }
    public Config config() { return config; }

    /**
     * Computes the reward and its detail.
     */
    public Detail rewardDetail(String problem, String completion) {
        if (rubric == null || judge == null) {
            return new Detail(config.judgeErrorReward(), 0.0, 0.0, 0, 0, null);
        }
        Rubric.Result result = rubric.evaluate(judge, problem, completion);
        double raw = result.score();

        if (!config.skipInapplicable() && result.totalApplicableWeight() < totalWeight()) {
            // The caller asked for the inapplicable items to count: dilate
            // the score by the fraction of the rubric that did apply.
            double tw = totalWeight();
            raw = tw <= 0 ? 0.0 : result.rawScore() / tw;
        }

        double mapped = config.lo() + raw * (config.hi() - config.lo());

        int applicable = 0, skipped = 0;
        for (Rubric.Scored s : result.scored()) {
            if (s.applicable()) applicable++; else skipped++;
        }
        return new Detail(mapped, raw, result.totalApplicableWeight(), applicable, skipped, result);
    }

    /**
     * Computes the scalar reward.
     */
    public double reward(String problem, String completion) {
        return rewardDetail(problem, completion).reward();
    }

    /**
     * The sum of all the item weights of the rubric.
     */
    public double totalWeight() {
        double w = 0;
        for (Rubric.Item item : rubric.items()) w += item.weight();
        return w;
    }

    /**
     * Adapts to the TRL reward-function shape.
     */
    public RewardFunc toRewardFunc() {
        return (prompt, completion, row) -> {
            Detail d = rewardDetail(prompt, completion);
            if (row != null) {
                row.put("rubric_raw_score", d.rawScore());
                row.put("rubric_skipped_items", d.skippedItems());
            }
            return d.reward();
        };
    }

    /**
     * Adapts to the TRL reward-function shape, recording the detail.
     */
    public RewardFunc toDiagnosingRewardFunc() {
        return (prompt, completion, row) -> {
            Detail d = rewardDetail(prompt, completion);
            if (row != null) {
                row.put("rubric_detail", d);
                row.put("rubric_reward", d.reward());
            }
            return d.reward();
        };
    }
}
