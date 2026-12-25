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
package org.bytedeco.pytorch.llm.trl.loss.kernel;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The immutable context every loss kernel receives.
 *
 * <p>All hyper-parameters that a loss can depend on live here — never as
 * scattered magic numbers inside a trainer. This is the single place where a
 * training run's "shape" is declared, which makes runs reproducible and makes
 * the numerical-alignment tests exhaustive.</p>
 */
public final class LossContext {

    private final Map<String, Object> values = new LinkedHashMap<>();

    private LossContext(Builder b) {
        put("beta", b.beta);
        put("eps", b.eps);
        put("gamma", b.gamma);
        put("lambda", b.lambda);
        put("groupSize", b.groupSize);
        put("labelSmoothing", b.labelSmoothing);
        put("lengthNormalize", b.lengthNormalize);
        put("useWeighting", b.useWeighting);
        put("useLengthDesensitized", b.useLengthDesensitized);
        put("ldAlpha", b.ldAlpha);
        put("sftWeight", b.sftWeight);
        put("clipRange", b.clipRange);
        put("clipHighRange", b.clipHighRange);
        put("normalizeAdvantage", b.normalizeAdvantage);
        put("tokenLevelLoss", b.tokenLevelLoss);
        put("klEstimator", b.klEstimator);
        put("adaptiveGroupSize", b.adaptiveGroupSize);
        // ----- LF-1 additions -----
        put("simpoGamma", b.simpoGamma);
        put("gammaC", b.gammaC);
        put("gammaD", b.gammaD);
        put("responseLengths", b.responseLengths);
        put("referenceChosen", b.referenceChosen);
        put("referenceRejected", b.referenceRejected);
        put("mpoRewards", b.mpoRewards);
        put("mpoBetas", b.mpoBetas);
        // ----- M3 additions -----
        put("sftLogits", b.sftLogits);
        put("sftLabels", b.sftLabels);
        put("sftIgnoreIndex", b.sftIgnoreIndex);
        put("apoTarget", b.apoTarget);
        put("aposMargin", b.aposMargin);
        put("ktoIsDesirable", b.ktoIsDesirable);
        put("ktoMismatchedLogRatio", b.ktoMismatchedLogRatio);
        put("gdpoRewardWeights", b.gdpoRewardWeights);
        put("prefTokenLevelNll", b.prefTokenLevelNll);
    }

    private void put(String k, Object v) { values.put(k, v); }

    public double beta() { return (Double) values.get("beta"); }
    public double eps() { return (Double) values.get("eps"); }
    public double gamma() { return (Double) values.get("gamma"); }
    public double lambda() { return (Double) values.get("lambda"); }
    public int groupSize() { return (Integer) values.get("groupSize"); }
    public double labelSmoothing() { return (Double) values.get("labelSmoothing"); }
    public boolean lengthNormalize() { return (Boolean) values.get("lengthNormalize"); }
    public boolean useWeighting() { return (Boolean) values.get("useWeighting"); }
    public boolean useLengthDesensitized() { return (Boolean) values.get("useLengthDesensitized"); }
    public double ldAlpha() { return (Double) values.get("ldAlpha"); }
    public double sftWeight() { return (Double) values.get("sftWeight"); }
    public double clipRange() { return (Double) values.get("clipRange"); }
    public double clipHighRange() { return (Double) values.get("clipHighRange"); }
    public boolean normalizeAdvantage() { return (Boolean) values.get("normalizeAdvantage"); }
    public boolean tokenLevelLoss() { return (Boolean) values.get("tokenLevelLoss"); }
    public String klEstimator() { return (String) values.get("klEstimator"); }
    public boolean adaptiveGroupSize() { return (Boolean) values.get("adaptiveGroupSize"); }

    // ----- LF-1 additions -------------------------------------------------

    /** The SimPO target margin γ. */
    public double simpoGamma() { return (Double) values.get("simpoGamma"); }
    /** The KTO weight of the desirable term (γ_C). */
    public double gammaC() { return (Double) values.get("gammaC"); }
    /** The KTO weight of the undesirable term (γ_D). */
    public double gammaD() { return (Double) values.get("gammaD"); }
    /**
     * The response lengths {@code [B, 2]} — column 0 the chosen, column 1 the
     * rejected. Required by SimPO's length normalisation.
     */
    public org.bytedeco.pytorch.Tensor responseLengths() {
        return (org.bytedeco.pytorch.Tensor) values.get("responseLengths");
    }
    /** The reference log-probability of the chosen response (KTO-pair). */
    public org.bytedeco.pytorch.Tensor referenceChosen() {
        return (org.bytedeco.pytorch.Tensor) values.get("referenceChosen");
    }
    /** The reference log-probability of the rejected response (KTO-pair). */
    public org.bytedeco.pytorch.Tensor referenceRejected() {
        return (org.bytedeco.pytorch.Tensor) values.get("referenceRejected");
    }
    /** The per-objective preference margins {@code [B, K]} (MPO). */
    public org.bytedeco.pytorch.Tensor mpoRewards() {
        return (org.bytedeco.pytorch.Tensor) values.get("mpoRewards");
    }
    /** The per-objective β values (MPO). */
    public double[] mpoBetas() { return (double[]) values.get("mpoBetas"); }

    // ----- M3 additions ---------------------------------------------------

    /**
     * The policy logits {@code [B, T, V]} for the chosen responses, used by the
     * token-level SFT / preference NLL terms.
     */
    public org.bytedeco.pytorch.Tensor sftLogits() {
        return (org.bytedeco.pytorch.Tensor) values.get("sftLogits");
    }
    /** The labels {@code [B, T]} matching {@link #sftLogits()}. */
    public org.bytedeco.pytorch.Tensor sftLabels() {
        return (org.bytedeco.pytorch.Tensor) values.get("sftLabels");
    }
    /** The ignore-index sentinel used by the token-level NLL. */
    public long sftIgnoreIndex() { return (Long) values.get("sftIgnoreIndex"); }

    /**
     * The APO anchor target: the log-probability the policy should match on
     * the chosen response. {@code null} means "match the reference" (the
     * {@code apo_zero} semantics).
     */
    public Double apoTarget() { return (Double) values.get("apoTarget"); }

    /**
     * The APOS margin: the weight is {@code σ(γ·Δ − margin)}.
     *
     * <p>{@code null} means "use γ", which is the paper's form
     * {@code σ(γ·(Δ − 1))}. An explicit {@code 0.0} means a zero margin and
     * is <b>not</b> the same as "unset" — the distinction matters because a
     * zero margin reproduces the old (marginless) behaviour exactly.</p>
     */
    public Double aposMargin() { return (Double) values.get("aposMargin"); }

    /**
     * The KTO desirability mask {@code [B]} — {@code 1} for a desirable
     * completion, {@code 0} for an undesirable one.
     */
    public org.bytedeco.pytorch.Tensor ktoIsDesirable() {
        return (org.bytedeco.pytorch.Tensor) values.get("ktoIsDesirable");
    }
    /**
     * The KTO v4 reference point {@code z_0}: the mean log-ratio over the
     * <i>mismatched</i> pairs. Must be detached by the caller.
     */
    public org.bytedeco.pytorch.Tensor ktoMismatchedLogRatio() {
        return (org.bytedeco.pytorch.Tensor) values.get("ktoMismatchedLogRatio");
    }

    /**
     * The per-reward weights {@code [K]} used by the GDPO objective
     * (each reward is normalised by its own group statistics).
     */
    public double[] gdpoRewardWeights() { return (double[]) values.get("gdpoRewardWeights"); }

    /**
     * Whether the preference losses may use the token-level NLL when the
     * logits are available.
     */
    public boolean prefTokenLevelNll() { return (Boolean) values.get("prefTokenLevelNll"); }

    public Object get(String key) { return values.get(key); }
    public Map<String, Object> asMap() { return java.util.Collections.unmodifiableMap(values); }

    public static Builder builder() { return new Builder(); }

    /** A builder with the defaults used by the HuggingFace TRL reference. */
    public static final class Builder {
        private double beta = 0.1;
        private double eps = 1e-8;
        private double gamma = 0.0;
        private double lambda = 1.0;
        private int groupSize = 8;
        private double labelSmoothing = 0.0;
        private boolean lengthNormalize = false;
        private boolean useWeighting = false;
        private boolean useLengthDesensitized = false;
        private double ldAlpha = 0.0;
        private double sftWeight = 0.0;
        private double clipRange = 0.2;
        private double clipHighRange = 0.28;
        private boolean normalizeAdvantage = true;
        private boolean tokenLevelLoss = false;
        private String klEstimator = "k3";
        private boolean adaptiveGroupSize = false;

        // ----- LF-1 additions -----
        private double simpoGamma = 0.5;
        private double gammaC = 1.0;
        private double gammaD = 1.0;
        private org.bytedeco.pytorch.Tensor responseLengths = null;
        private org.bytedeco.pytorch.Tensor referenceChosen = null;
        private org.bytedeco.pytorch.Tensor referenceRejected = null;
        private org.bytedeco.pytorch.Tensor mpoRewards = null;
        private double[] mpoBetas = null;

        // ----- M3 additions -----
        private org.bytedeco.pytorch.Tensor sftLogits = null;
        private org.bytedeco.pytorch.Tensor sftLabels = null;
        private long sftIgnoreIndex = -100L;
        private Double apoTarget = null;
        private Double aposMargin = null;
        private org.bytedeco.pytorch.Tensor ktoIsDesirable = null;
        private org.bytedeco.pytorch.Tensor ktoMismatchedLogRatio = null;
        private double[] gdpoRewardWeights = null;
        private boolean prefTokenLevelNll = true;

        public Builder beta(double v) { beta = v; return this; }
        public Builder eps(double v) { eps = v; return this; }
        public Builder gamma(double v) { gamma = v; return this; }
        public Builder lambda(double v) { lambda = v; return this; }
        public Builder groupSize(int v) { groupSize = v; return this; }
        public Builder labelSmoothing(double v) { labelSmoothing = v; return this; }
        public Builder lengthNormalize(boolean v) { lengthNormalize = v; return this; }
        public Builder useWeighting(boolean v) { useWeighting = v; return this; }
        public Builder useLengthDesensitized(boolean v) { useLengthDesensitized = v; return this; }
        public Builder ldAlpha(double v) { ldAlpha = v; return this; }
        public Builder sftWeight(double v) { sftWeight = v; return this; }
        public Builder clipRange(double v) { clipRange = v; return this; }
        public Builder clipHighRange(double v) { clipHighRange = v; return this; }
        public Builder normalizeAdvantage(boolean v) { normalizeAdvantage = v; return this; }
        public Builder tokenLevelLoss(boolean v) { tokenLevelLoss = v; return this; }
        public Builder klEstimator(String v) { klEstimator = v; return this; }
        public Builder adaptiveGroupSize(boolean v) { adaptiveGroupSize = v; return this; }

        // ----- LF-1 additions -----
        public Builder simpoGamma(double v) { simpoGamma = v; return this; }
        public Builder gammaC(double v) { gammaC = v; return this; }
        public Builder gammaD(double v) { gammaD = v; return this; }
        public Builder responseLengths(org.bytedeco.pytorch.Tensor v) { responseLengths = v; return this; }
        public Builder referenceChosen(org.bytedeco.pytorch.Tensor v) { referenceChosen = v; return this; }
        public Builder referenceRejected(org.bytedeco.pytorch.Tensor v) { referenceRejected = v; return this; }
        public Builder mpoRewards(org.bytedeco.pytorch.Tensor v) { mpoRewards = v; return this; }
        public Builder mpoBetas(double[] v) { mpoBetas = v; return this; }

        // ----- M3 additions -----
        public Builder sftLogits(org.bytedeco.pytorch.Tensor v) { sftLogits = v; return this; }
        public Builder sftLabels(org.bytedeco.pytorch.Tensor v) { sftLabels = v; return this; }
        public Builder sftIgnoreIndex(long v) { sftIgnoreIndex = v; return this; }
        public Builder apoTarget(Double v) { apoTarget = v; return this; }
        public Builder aposMargin(Double v) { aposMargin = v; return this; }
        public Builder ktoIsDesirable(org.bytedeco.pytorch.Tensor v) { ktoIsDesirable = v; return this; }
        public Builder ktoMismatchedLogRatio(org.bytedeco.pytorch.Tensor v) { ktoMismatchedLogRatio = v; return this; }
        public Builder gdpoRewardWeights(double[] v) { gdpoRewardWeights = v; return this; }
        public Builder prefTokenLevelNll(boolean v) { prefTokenLevelNll = v; return this; }

        public LossContext build() { return new LossContext(this); }
    }
}
