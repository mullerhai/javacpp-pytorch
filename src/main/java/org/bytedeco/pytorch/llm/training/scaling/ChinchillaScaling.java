/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.training.scaling;

import java.util.ArrayList;
import java.util.List;

/**
 * <b>ChinchillaScaling</b>: the model-size scaling law.
 *
 * <p>This is the one-parameter fit</p>
 *
 * \[ L(N) \;=\; E + \frac{A}{N^{\alpha}} \]
 *
 * <p>where $N$ is the parameter count, $E$ is the irreducible loss (the
 * floor of the curve), $A$ is a constant and $\alpha$ is the exponent
 * (≈ 0.34 in the Chinchilla paper, ≈ 0.34–0.38 in the Kaplan-style fits,
 * and lower for heavily-filtered modern corpora).</p>
 *
 * <h2>Why this fit is separable</h2>
 *
 * <p>The joint law $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ becomes
 * $L(N) = E' + A N^{-\alpha}$ once the data term is frozen, with</p>
 *
 * \[ E' = E + B D^{-\beta} \]
 *
 * <p>being the effective floor for a fixed token budget. This class fits
 * that one-parameter curve, which is what a <i>scaling experiment</i>
 * (several model sizes at a fixed token budget) actually measures. It
 * complements {@link ScalingLawTracker}, which fits the joint law from a
 * grid of (params, tokens) runs.</p>
 *
 * <h2>The exponent is usually NOT fitted</h2>
 *
 * <p>Fitting $\alpha$ from a handful of runs is badly conditioned: the
 * exponent and $E$ trade off strongly when the model sizes span less than
 * an order of magnitude. The class therefore <b>holds $\alpha$ at its
 * literature default</b> by default and fits only $(E, A)$, and offers an
 * explicit opt-in for fitting $\alpha$ with a guard on the conditioning.
 * A fit that reports a wildly implausible $\alpha$ is <b>rejected</b> and
 * the default is used instead — a silently wrong exponent produces a
 * confidently wrong extrapolation, which is worse than no extrapolation
 * at all.</p>
 */
public final class ChinchillaScaling {

    /** The default exponent (the Chinchilla value). */
    public static final double DEFAULT_ALPHA = 0.34;
    /** The plausible range of the exponent. */
    public static final double MIN_ALPHA = 0.05;
    public static final double MAX_ALPHA = 0.80;

    /**
     * One observation: a model of {@code params} parameters reached a
     * validation {@code loss}.
     */
    public static final class Observation {
        private final double params;
        private final double loss;
        private final String name;

        public Observation(String name, double params, double loss) {
            this.name = name;
            this.params = params;
            this.loss = loss;
        }

        public String name() { return name; }
        public double params() { return params; }
        public double loss() { return loss; }

        @Override
        public String toString() {
            return String.format("Obs{%s, N=%.3g, L=%.4f}", name, params, loss);
        }
    }

    /**
     * The fitted parameters.
     */
    public static final class Fit {
        private final double irreducible;
        private final double a;
        private final double alpha;
        private final int observations;
        private final double rSquared;
        private final double residualSum;
        private final double totalSum;

        Fit(double irreducible, double a, double alpha, int observations,
            double rSquared, double residualSum, double totalSum) {
            this.irreducible = irreducible;
            this.a = a;
            this.alpha = alpha;
            this.observations = observations;
            this.rSquared = rSquared;
            this.residualSum = residualSum;
            this.totalSum = totalSum;
        }

        /** The irreducible loss $E$ (the effective floor). */
        public double irreducible() { return irreducible; }
        /** The coefficient $A$. */
        public double a() { return a; }
        /** The exponent $\alpha$. */
        public double alpha() { return alpha; }
        public int observations() { return observations; }
        /** The coefficient of determination $R^2$. */
        public double rSquared() { return rSquared; }
        /** The sum of the squared residuals. */
        public double residualSum() { return residualSum; }

        /**
         * The predicted loss for a model of the given size.
         */
        public double predict(double params) {
            if (params <= 0) return irreducible;
            return irreducible + a / Math.pow(params, alpha);
        }

        /**
         * The parameter count at which the size term falls to a given
         * fraction of the total excess loss.
         *
         * <p>Solving $A/N^{\alpha} = f \cdot (L - E)$ gives</p>
         *
         * \[ N = \left(\frac{A}{f (L - E)}\right)^{1/\alpha} \]
         *
         * <p>This is the "how many parameters do I need to halve the
         * excess loss" question — the practical form of the scaling law.</p>
         */
        public double paramsForExcessFraction(double fraction, double targetLoss) {
            double excess = targetLoss - irreducible;
            if (excess <= 0 || a <= 0) return 0.0;
            double inner = a / (fraction * excess);
            return Math.pow(inner, 1.0 / alpha);
        }

        /**
         * The <b>marginal</b> loss reduction per doubling of the parameter
         * count — the practical "is it worth it" metric.
         */
        public double gainPerDoubling(double params) {
            if (params <= 0) return 0.0;
            return predict(params) - predict(params * 2.0);
        }

        @Override
        public String toString() {
            return String.format("ChinchillaFit{E=%.4f, A=%.4f, alpha=%.4f, R2=%.4f, n=%d}",
                    irreducible, a, alpha, rSquared, observations);
        }
    }

    private final List<Observation> observations = new ArrayList<>();
    private double alpha = DEFAULT_ALPHA;
    private boolean alphaFixed = true;

    public ChinchillaScaling() {}

    /**
     * Records an observation.
     */
    public ChinchillaScaling record(String name, double params, double loss) {
        observations.add(new Observation(name, params, loss));
        return this;
    }

    /**
     * Records an observation.
     */
    public ChinchillaScaling record(Observation o) {
        observations.add(o);
        return this;
    }

    public List<Observation> observations() { return observations; }

    /**
     * Sets the exponent explicitly (and unfits it).
     */
    public ChinchillaScaling alpha(double v) {
        if (v <= 0) throw new IllegalArgumentException("alpha must be positive");
        this.alpha = v;
        this.alphaFixed = true;
        return this;
    }

    /**
     * Allows the exponent to be fitted from the observations.
     *
     * <p>The fit is still guarded: an implausible exponent is rejected and
     * the default is used.</p>
     */
    public ChinchillaScaling fitAlpha(boolean v) {
        this.alphaFixed = !v;
        return this;
    }

    public double alpha() { return alpha; }

    /**
     * Fits $L(N) = E + A N^{-\alpha}$.
     *
     * <p>With $\alpha$ held fixed the model is linear in the transformed
     * space $x = N^{-\alpha}$: $L = E + A x$, which is an ordinary
     * least-squares problem in $(E, A)$. The system is solved with the
     * normal equations and a 2×2 Gaussian elimination, so the fit needs
     * no external dependency and is exactly reproducible.</p>
     */
    public Fit fit() {
        int n = observations.size();
        if (n < 2) {
            throw new IllegalStateException(
                    "at least 2 observations are needed to fit the scaling law (have " + n + ")");
        }

        double a = alpha;
        if (!alphaFixed) {
            Double fitted = fitAlphaByGridSearch();
            // ★ The guard: an implausible exponent means the fit is
            //   ill-conditioned, not that the data says something exotic.
            if (fitted == null || fitted < MIN_ALPHA || fitted > MAX_ALPHA) {
                a = DEFAULT_ALPHA;
            } else {
                a = fitted;
            }
        }

        // --- the least-squares fit of (E, A) at the chosen alpha ---
        double sxx = 0, sxy = 0, sy = 0, sxx2 = 0, sxy2 = 0;
        for (Observation o : observations) {
            double x = 1.0 / Math.pow(o.params(), a);
            double y = o.loss();
            sxx += x * x;
            sxy += x * y;
            sy += y;
            sxx2 += x;
            sxy2 += y;
        }
        // The normal equations of  L = E + A x :
        //   [n   Σx] [E]   [Σy]
        //   [Σx  Σx²][A] = [Σxy]
        double m11 = n, m12 = sxx2, m22 = sxx;
        double r1 = sy, r2 = sxy;
        double det = m11 * m22 - m12 * m12;
        if (Math.abs(det) < 1e-18) {
            throw new IllegalStateException(
                    "the scaling-law fit is singular — the observations do not span "
                            + "a range of model sizes");
        }
        double E = (r1 * m22 - m12 * r2) / det;
        double A = (m11 * r2 - m12 * r1) / det;

        // A negative A would mean the loss increases with the model size —
        // that is a data problem, not a law, so it is clamped to zero
        // (a flat fit) rather than propagated.
        if (A < 0) A = 0.0;

        // --- the R² ---
        double mean = sy / n;
        double ssTot = 0, ssRes = 0;
        for (Observation o : observations) {
            double pred = E + A / Math.pow(o.params(), a);
            ssRes += (o.loss() - pred) * (o.loss() - pred);
            ssTot += (o.loss() - mean) * (o.loss() - mean);
        }
        double rSquared = ssTot <= 0 ? 1.0 : 1.0 - ssRes / ssTot;

        return new Fit(E, A, a, n, rSquared, ssRes, ssTot);
    }

    /**
     * Fits the exponent by a coarse grid search over the plausible range.
     *
     * <p>For a fixed $\alpha$ the fit is a closed-form least squares, so
     * the exponent can be found by scanning $\alpha$ and keeping the
     * minimum residual. A coarse grid is used because the exponent is
     * weakly identified — a fine grid would only amplify the noise.</p>
     */
    private Double fitAlphaByGridSearch() {
        int steps = 40;
        double lo = MIN_ALPHA, hi = MAX_ALPHA;
        double best = Double.NaN;
        double bestRes = Double.POSITIVE_INFINITY;
        for (int i = 0; i <= steps; i++) {
            double cand = lo + (hi - lo) * i / steps;
            try {
                Fit f = fitWithAlpha(cand);
                if (f.residualSum() < bestRes) {
                    bestRes = f.residualSum();
                    best = cand;
                }
            } catch (RuntimeException e) {
                // A singular system at this alpha: skip it.
            }
        }
        return Double.isNaN(best) ? null : best;
    }

    private Fit fitWithAlpha(double a) {
        int n = observations.size();
        double sxx = 0, sxy = 0, sy = 0, sxx2 = 0;
        for (Observation o : observations) {
            double x = 1.0 / Math.pow(o.params(), a);
            double y = o.loss();
            sxx += x * x;
            sxy += x * y;
            sy += y;
            sxx2 += x;
        }
        double det = n * sxx - sxx2 * sxx2;
        if (Math.abs(det) < 1e-18) {
            throw new IllegalStateException("singular");
        }
        double E = (sy * sxx - sxx2 * sxy) / det;
        double A = (n * sxy - sxx2 * sy) / det;
        if (A < 0) A = 0.0;
        double mean = sy / n;
        double ssTot = 0, ssRes = 0;
        for (Observation o : observations) {
            double pred = E + A / Math.pow(o.params(), a);
            ssRes += (o.loss() - pred) * (o.loss() - pred);
            ssTot += (o.loss() - mean) * (o.loss() - mean);
        }
        double rSquared = ssTot <= 0 ? 1.0 : 1.0 - ssRes / ssTot;
        return new Fit(E, A, a, n, rSquared, ssRes, ssTot);
    }
    /**
     * The loss reduction achievable by going from {@code from} to
     * {@code to} parameters — the "should I scale up?" question.
     */
    public double gain(Fit fit, double from, double to) {
        return fit.predict(from) - fit.predict(to);
    }

    /**
     * A report of the fit's quality, for the preflight report.
     */
    public static String qualityReport(Fit fit) {
        StringBuilder sb = new StringBuilder();
        sb.append("ChinchillaScaling fit:\n");
        sb.append(String.format("  E       = %.5f%n", fit.irreducible()));
        sb.append(String.format("  A       = %.5e%n", fit.a()));
        sb.append(String.format("  alpha   = %.4f%n", fit.alpha()));
        sb.append(String.format("  R²      = %.5f%n", fit.rSquared()));
        sb.append(String.format("  n       = %d%n", fit.observations()));
        if (fit.rSquared() < 0.9) {
            sb.append("  ⚠ the fit is poor (R² < 0.9): the extrapolation is unreliable\n");
        }
        if (fit.observations() < 3) {
            sb.append("  ⚠ fewer than 3 observations: the exponent is weakly identified\n");
        }
        return sb.toString();
    }
}
