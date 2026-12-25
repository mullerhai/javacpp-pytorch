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
package org.bytedeco.pytorch.llm.peft.diagnostics;

/**
 * The stability probe for low-rank adapters.
 *
 * <p><b>Why this exists.</b> The 2026 audits of PEFT claims (AACL 2026's
 * "Auditing PEFT Claims", and the 303-run stability landscape that backs it)
 * found that most reported LoRA-variant gains do not survive paired
 * multi-seed evaluation — but they also found a <b>mechanism</b> that
 * explains a large share of the failures:</p>
 *
 * <blockquote>
 *   "The effective adapter learning rate, {@code lr × α/√r}, marks a risk
 *    boundary near {@code 5×10⁻⁴} on BERT-base/MNLI/AdamW: nothing below it
 *    collapsed (40/40 stable), while 11 of 32 configurations above it did.
 *    The boundary transfers to 7B (Mistral rsLoRA: 3/10 seeds degrade at
 *    {@code α/√r = 4}) and predicts DoRA's α-driven failures at high rank."
 * </blockquote>
 *
 * <p>So the single most useful thing a training stack can do for a LoRA user
 * is <b>tell them where they are relative to that boundary before the run
 * starts</b> — and report it afterwards, because the audit also recommends
 * "disclosure of {@code α/√r}" as part of a minimal reporting standard.</p>
 *
 * <p>This class implements exactly that: a deterministic risk classification
 * from the three numbers that determine the effective adapter learning rate.</p>
 */
public final class StabilityProbe {

    /**
     * The risk boundary, in units of the effective adapter learning rate.
     *
     * <p>Below this the audit observed 40/40 stable configurations; above it
     * 11/32 collapsed.</p>
     */
    public static final double SAFE_BOUNDARY = 5e-4;

    /** The upper edge of the caution band. */
    public static final double CAUTION_BOUNDARY = 1e-3;

    /** The risk levels. */
    public enum Risk {
        /** {@code lr × α/√r < 5e-4} — the audit's stable regime. */
        SAFE,
        /** {@code 5e-4 ≤ lr × α/√r < 1e-3} — some configurations collapse here. */
        CAUTION,
        /** {@code lr × α/√r ≥ 1e-3} — a substantial share of runs collapse. */
        HIGH
    }

    private final double learningRate;
    private final double alpha;
    private final int rank;
    private final double effectiveAdapterLr;

    public StabilityProbe(double learningRate, double alpha, int rank) {
        if (rank <= 0) throw new IllegalArgumentException("rank must be > 0");
        this.learningRate = learningRate;
        this.alpha = alpha;
        this.rank = rank;
        // The audit's quantity: lr × α / √r.
        // NOTE: this uses the *rank-scaled* α/√r convention (rsLoRA's), not
        // the classic α/r — the boundary was calibrated against rsLoRA and
        // transfers to DoRA, so it is the right yardstick.
        this.effectiveAdapterLr = learningRate * alpha / Math.sqrt(rank);
    }

    /** The effective adapter learning rate {@code lr × α/√r}. */
    public double effectiveAdapterLr() { return effectiveAdapterLr; }

    /** The adapter's rank. */
    public int rank() { return rank; }

    /** The classic LoRA scaling {@code α/r} (the one actually applied to ΔW). */
    public double classicScaling() { return alpha / (double) rank; }

    /** The rsLoRA scaling {@code α/√r}. */
    public double rankScaledScaling() { return alpha / Math.sqrt(rank); }

    public Risk risk() {
        if (effectiveAdapterLr < SAFE_BOUNDARY) return Risk.SAFE;
        if (effectiveAdapterLr < CAUTION_BOUNDARY) return Risk.CAUTION;
        return Risk.HIGH;
    }

    /** True when the configuration is in the audit's stable regime. */
    public boolean isSafe() { return risk() == Risk.SAFE; }

    /**
     * A human-readable report.
     *
     * <p>This is the string a trainer should log before the first step, and
     * that a run's report file should carry.</p>
     */
    public String report() {
        StringBuilder sb = new StringBuilder();
        sb.append("[peft-stability] ").append(risk()).append('\n');
        sb.append("    learning_rate      = ").append(fmt(learningRate)).append('\n');
        sb.append("    alpha              = ").append(fmt(alpha)).append('\n');
        sb.append("    rank               = ").append(rank).append('\n');
        sb.append("    alpha/r            = ").append(fmt(classicScaling())).append("  (classic LoRA)\n");
        sb.append("    alpha/sqrt(r)      = ").append(fmt(rankScaledScaling())).append("  (rsLoRA / audit yardstick)\n");
        sb.append("    effective lr x a/sqrt(r) = ").append(fmt(effectiveAdapterLr)).append('\n');
        sb.append("    safe boundary      = ").append(fmt(SAFE_BOUNDARY)).append('\n');
        switch (risk()) {
            case SAFE:
                sb.append("    verdict            = below the audited stability boundary; ")
                  .append("expected to train stably.\n");
                break;
            case CAUTION:
                sb.append("    verdict            = ABOVE the audited stability boundary; ")
                  .append("a substantial share of configurations in this band collapse.\n")
                  .append("                        Consider lowering the learning rate, ")
                  .append("lowering alpha, or raising the rank.\n");
                break;
            case HIGH:
                sb.append("    verdict            = WELL ABOVE the audited stability boundary; ")
                  .append("expect training collapse without intervention.\n")
                  .append("                        Suggested max lr = ")
                  .append(fmt(suggestedMaxLearningRate())).append('\n');
                break;
        }
        return sb.toString();
    }

    /**
     * The largest learning rate that keeps the effective adapter learning
     * rate inside the safe regime, for the given {@code α} and {@code r}.
     *
     * <p>The result is scaled by {@link #SAFETY_MARGIN} so that it lands
     * strictly <i>inside</i> the band rather than exactly on its edge —
     * {@code effectiveAdapterLr < SAFE_BOUNDARY} is the safety condition, so
     * a learning rate that lands exactly on the boundary would be classified
     * as CAUTION.</p>
     */
    public double suggestedMaxLearningRate() {
        return SAFE_BOUNDARY * SAFETY_MARGIN * Math.sqrt(rank) / alpha;
    }

    /**
     * The safety margin applied to the suggested learning rates, so that the
     * result lands strictly inside the safe band.
     */
    public static final double SAFETY_MARGIN = 0.9;

    /**
     * The probe for a run whose rank is pattern-dependent.
     *
     * <p>The audit's boundary is per-adapter, and the rank varies per module
     * when a {@code rank_pattern} is used. This returns the <b>worst</b>
     * (highest-risk) module, which is the one that will actually break
     * first.</p>
     *
     * @param alpha the adapter's alpha
     * @param ranks the per-module ranks
     */
    public static StabilityProbe worstCase(double learningRate, double alpha, int[] ranks) {
        StabilityProbe worst = null;
        for (int r : ranks) {
            StabilityProbe p = new StabilityProbe(learningRate, alpha, Math.max(1, r));
            if (worst == null || p.effectiveAdapterLr > worst.effectiveAdapterLr) worst = p;
        }
        if (worst == null) throw new IllegalArgumentException("ranks must not be empty");
        return worst;
    }

    /**
     * The smallest learning rate that is <i>guaranteed</i> to be in the safe
     * regime for every module — i.e. the one that keeps the
     * <b>lowest</b>-rank module safe too.
     */
    public static double safeLearningRateForAll(double alpha, int[] ranks) {
        int minRank = Integer.MAX_VALUE;
        for (int r : ranks) minRank = Math.min(minRank, r);
        return SAFE_BOUNDARY * SAFETY_MARGIN * Math.sqrt(minRank) / alpha;
    }

    private static String fmt(double v) {
        return String.format("%.6e", v);
    }

    @Override
    public String toString() {
        return "StabilityProbe{lr=" + learningRate + ", alpha=" + alpha + ", r=" + rank
                + ", effectiveLr=" + effectiveAdapterLr + ", risk=" + risk() + '}';
    }
}
