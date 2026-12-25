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
package org.bytedeco.pytorch.llm.training.scaling;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The Chinchilla scaling-law tracker.
 *
 * <p>The Chinchilla result (Hoffmann et al., 2022) states that for a fixed
 * compute budget $C$, the loss is minimised when the number of training
 * tokens $D$ is proportional to the number of model parameters $N$:</p>
 *
 * \[ D \;\approx\; 20\,N \quad\text{(Chinchilla optimal)} \]
 *
 * <p>equivalently $C \approx 6ND$, which for $C$ FLOPs gives
 * $N \approx \sqrt{C/6}$.</p>
 *
 * <p>But the 2026 view has matured past the original claim, and the
 * nuance matters for planning:</p>
 *
 * <ul>
 *   <li><b>The "20 tokens per parameter" figure is not a constant.</b>
 *       It depends on the data quality, the model family, the sequence
 *       length, and the training schedule. For modern, heavily filtered
 *       corpora the optimal ratio is often <b>lower</b> (4–8 tokens per
 *       parameter), because the tokens are more informative per token.</li>
 *   <li><b>Chinchilla-optimal is compute-optimal, not
 *       loss-optimal.</b> If you have a fixed inference budget, it is
 *       often better to train a smaller model on more tokens, because
 *       inference cost scales with the parameter count.</li>
 *   <li><b>Data quality shifts the curve down.</b> A model trained on
 *       10x better data reaches the same loss with far fewer tokens. This
 *       is why "train on more data" and "train on better data" are not
 *       interchangeable.</li>
 * </ul>
 *
 * <p>This class fits the parametric form</p>
 *
 * \[ L(N, D) \;=\; E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}} \]
 *
 * <p>by ordinary least squares over the observed runs, and exposes the
 * derived quantities the planner needs: the optimal token budget for a
 * given model, the optimal model size for a given compute budget, and
 * the predicted loss of a proposed run <b>before</b> spending the
 * compute.</p>
 */
public final class ScalingLawTracker {

    /**
     * One observed training run.
     */
    public static final class Run {
        private final double params;
        private final double tokens;
        private final double loss;
        private final String name;

        public Run(String name, double params, double tokens, double loss) {
            this.name = name;
            this.params = params;
            this.tokens = tokens;
            this.loss = loss;
        }

        public String name() { return name; }
        public double params() { return params; }
        public double tokens() { return tokens; }
        public double loss() { return loss; }

        /**
         * The compute in FLOPs, using the standard $C \approx 6ND$.
         */
        public double flops() { return 6.0 * params * tokens; }

        @Override
        public String toString() {
            return String.format("Run{%s, N=%.3g, D=%.3g, L=%.4f}", name, params, tokens, loss);
        }
    }

    /**
     * The fitted parameters of the scaling law.
     */
    public static final class Fit {
        private final double irreducible;
        private final double a;
        private final double alpha;
        private final double b;
        private final double beta;
        private final int observations;

        Fit(double irreducible, double a, double alpha, double b, double beta, int observations) {
            this.irreducible = irreducible;
            this.a = a;
            this.alpha = alpha;
            this.b = b;
            this.beta = beta;
            this.observations = observations;
        }

        /** The irreducible loss $E$ — the floor of the curve. */
        public double irreducible() { return irreducible; }

        /** The coefficient $A$ of the model-size term. */
        public double a() { return a; }

        /** The exponent $\alpha$ of the model-size term. */
        public double alpha() { return alpha; }

        /** The coefficient $B$ of the data term. */
        public double b() { return b; }

        /** The exponent $\beta$ of the data term. */
        public double beta() { return beta; }

        public int observations() { return observations; }

        /**
         * The predicted loss.
         */
        public double predict(double params, double tokens) {
            return irreducible + a / Math.pow(params, alpha) + b / Math.pow(tokens, beta);
        }

        /**
         * The token count that equalises the marginal returns of the model
         * size and the data volume, for a fixed model size.
         *
         * <p>Under a fixed compute budget C = 6*N*D, increasing the model
         * size by dN forces dD = -(D/N)*dN. The total loss change is</p>
         *
         * <pre>
         *   dL/dN = -alpha*A/N^(alpha+1) + beta*B/(N*D^beta)
         * </pre>
         *
         * <p>Setting this to zero gives</p>
         *
         * <pre>
         *   D* = ( beta*B*N^alpha / (alpha*A) )^(1/beta)
         * </pre>
         *
         * <p>which is the token count at which the model-size term and the
         * data term contribute equally, and hence the point where the two
         * kinds of additional capacity are interchangeable.</p>
         */
        public double optimalTokens(double params) {
            if (a <= 0 || b <= 0) return 0.0;
            double inner = beta * b * Math.pow(params, alpha) / (alpha * a);
            return Math.pow(inner, 1.0 / beta);
        }

        /**
         * The model size that equalises the marginal returns, for a fixed
         * token budget.
         *
         * <p>With D held fixed the model-size term is monotonically
         * decreasing, so there is no interior optimum; the meaningful
         * symmetric quantity is the one at which the marginal returns of
         * N and D balance under a fixed compute budget, which is
         * {@link #optimalParamsForCompute}.</p>
         */
        public double optimalParams(double tokens) {
            if (a <= 0 || b <= 0) return 0.0;
            double inner = beta * b * Math.pow(tokens, beta) / alpha;
            return Math.pow(inner * a, 1.0 / (alpha + 1.0));
        }

        /**
         * The compute-optimal model size for a given compute budget C.
         *
         * <p>Substituting D = C/(6*N) into the loss and differentiating
         * with respect to N:</p>
         *
         * <pre>
         *   L(N)   = E + A*N^-alpha + B*(6*N/C)^beta
         *   dL/dN  = -alpha*A/N^(alpha+1) + 6^beta*beta*B/C^beta * N^(beta-1) = 0
         * </pre>
         *
         * <p>which yields</p>
         *
         * <pre>
         *   N* = ( alpha*A / (beta * 6^beta * B) )^(1/(alpha+beta)) * C^(beta/(alpha+beta))
         * </pre>
         *
         * <p>Note the exponent of C is beta/(alpha+beta), which for the
         * Chinchilla exponents (alpha = 0.34, beta = 0.28) is 0.452 --
         * close to, but not exactly, the familiar sqrt(C).</p>
         */
        public double optimalParamsForCompute(double flops) {
            if (a <= 0 || b <= 0) return 0.0;
            double coeff = alpha * a / (beta * Math.pow(6.0, beta) * b);
            return Math.pow(coeff, 1.0 / (alpha + beta))
                    * Math.pow(flops, beta / (alpha + beta));
        }

        /**
         * The compute-optimal token count: D* = C / (6*N*).
         */
        public double optimalTokensForCompute(double flops) {
            double n = optimalParamsForCompute(flops);
            return n <= 0 ? 0.0 : flops / (6.0 * n);
        }

        /**
         * The tokens-per-parameter ratio at the compute-optimal point.
         */
        public double optimalRatioForCompute(double flops) {
            double n = optimalParamsForCompute(flops);
            return n <= 0 ? 0.0 : flops / (6.0 * n * n);
        }

        /**
         * The predicted loss for a run with the given parameters and tokens.
         */
        public double predictForCompute(double params, double tokens) {
            return predict(params, tokens);
        }

        @Override
        public String toString() {
            return String.format(
                "Fit{E=%.4f, A=%.4f, alpha=%.4f, B=%.4f, beta=%.4f, n=%d}",
                irreducible, a, alpha, b, beta, observations);
        }
    }

    /**
     * The default exponents, from the Chinchilla paper: $\alpha = 0.34$,
     * $\beta = 0.28$.
     */
    public static final double DEFAULT_ALPHA = 0.34;
    public static final double DEFAULT_BETA = 0.28;

    private final List<Run> runs = new ArrayList<>();

    /**
     * Records an observed run.
     */
    public ScalingLawTracker record(String name, double params, double tokens, double loss) {
        runs.add(new Run(name, params, tokens, loss));
        return this;
    }

    public List<Run> runs() { return runs; }

    /**
     * Fits the scaling law.
     *
     * <p>The model is linear in the transformed space: with
     * $x_1 = N^{-\alpha}$, $x_2 = D^{-\beta}$, the loss is
     * $L = E + A x_1 + B x_2$, which is an ordinary least-squares problem in
     * $(E, A, B)$. The exponents themselves are not fitted here — they are
     * held at their literature defaults, because fitting them requires many
     * more runs than a typical project has, and a poorly-conditioned
     * non-linear fit would produce confidently wrong extrapolations.</p>
     */
    public Fit fit() {
        return fit(DEFAULT_ALPHA, DEFAULT_BETA);
    }

    /**
     * Fits with explicit exponents.
     */
    public Fit fit(double alpha, double beta) {
        if (runs.size() < 3) {
            // Not enough data for a 3-parameter fit. Fall back to a
            // single-parameter model: the irreducible loss is estimated as
            // the minimum observed loss, and the data term dominates.
            double e = Double.MAX_VALUE;
            for (Run r : runs) e = Math.min(e, r.loss());
            double bCoeff = 1.0;
            return new Fit(e, 0.0, alpha, bCoeff, beta, runs.size());
        }

        int n = runs.size();
        double[] x1 = new double[n];
        double[] x2 = new double[n];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            Run r = runs.get(i);
            x1[i] = Math.pow(r.params(), -alpha);
            x2[i] = Math.pow(r.tokens(), -beta);
            y[i] = r.loss();
        }

        // Solve the 3x3 normal equations for (E, A, B).
        double[][] X = new double[n][3];
        for (int i = 0; i < n; i++) {
            X[i][0] = 1.0;
            X[i][1] = x1[i];
            X[i][2] = x2[i];
        }
        double[][] XtX = new double[3][3];
        double[] Xty = new double[3];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++) {
                Xty[j] += X[i][j] * y[i];
                for (int k = 0; k < 3; k++) {
                    XtX[j][k] += X[i][j] * X[i][k];
                }
            }
        }
        double[] coef = solve3(XtX, Xty);
        if (coef == null) {
            // Singular: fall back to the mean of the observed losses.
            double mean = 0;
            for (double v : y) mean += v;
            mean /= n;
            return new Fit(mean, 0.0, alpha, 0.0, beta, n);
        }
        double e = coef[0];
        double a = Math.max(0.0, coef[1]);
        double b = Math.max(0.0, coef[2]);
        return new Fit(e, a, alpha, b, beta, n);
    }

    /**
     * Solves a 3x3 linear system by Gaussian elimination with partial
     * pivoting. Returns null when the system is singular.
     */
    static double[] solve3(double[][] m, double[] v) {
        double[][] a = new double[3][4];
        for (int i = 0; i < 3; i++) {
            System.arraycopy(m[i], 0, a[i], 0, 3);
            a[i][3] = v[i];
        }
        for (int col = 0; col < 3; col++) {
            int piv = col;
            for (int r = col + 1; r < 3; r++) {
                if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
            }
            if (Math.abs(a[piv][col]) < 1e-300) return null;
            double[] tmp = a[col]; a[col] = a[piv]; a[piv] = tmp;
            for (int r = 0; r < 3; r++) {
                if (r == col) continue;
                double f = a[r][col] / a[col][col];
                for (int c = col; c < 4; c++) {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
        double[] out = new double[3];
        for (int i = 0; i < 3; i++) out[i] = a[i][3] / a[i][i];
        return out;
    }

    /**
     * The loss curve of the fitted law, for plotting.
     *
     * @param params the model size to hold fixed
     * @param tokenGrid the token counts to evaluate at
     */
    public Map<Double, Double> lossCurve(Fit fit, double params, double[] tokenGrid) {
        Map<Double, Double> out = new LinkedHashMap<>();
        for (double d : tokenGrid) out.put(d, fit.predict(params, d));
        return out;
    }

    /**
     * A recommendation for a proposed run.
     */
    public static final class Plan {
        private final double params;
        private final double tokens;
        private final double predictedLoss;
        private final double tokensPerParam;
        private final double flops;
        private final boolean underTrained;
        private final boolean overTrained;

        Plan(double params, double tokens, double predictedLoss, double tokensPerParam,
             double flops, boolean underTrained, boolean overTrained) {
            this.params = params;
            this.tokens = tokens;
            this.predictedLoss = predictedLoss;
            this.tokensPerParam = tokensPerParam;
            this.flops = flops;
            this.underTrained = underTrained;
            this.overTrained = overTrained;
        }

        public double params() { return params; }
        public double tokens() { return tokens; }
        public double predictedLoss() { return predictedLoss; }
        public double tokensPerParam() { return tokensPerParam; }
        public double flops() { return flops; }

        /** Whether the run is short of the optimal token count. */
        public boolean underTrained() { return underTrained; }

        /** Whether the run is past the optimal token count. */
        public boolean overTrained() { return overTrained; }

        @Override
        public String toString() {
            return String.format(
                "Plan{N=%.3g, D=%.3g (%.1f tok/param), L=%.4f, C=%.3g FLOPs%s%s}",
                    params, tokens, tokensPerParam, predictedLoss, flops,
                    underTrained ? ", UNDER-TRAINED" : "", overTrained ? ", OVER-TRAINED" : "");
        }
    }

    /**
     * Evaluates a proposed run against the fitted law and reports whether
     * it is under- or over-trained relative to the optimum.
     */
    public Plan plan(Fit fit, double params, double tokens) {
        double opt = fit.optimalTokens(params);
        double ratio = tokens / opt;
        // A 20% deviation either way is within the noise of the fit.
        boolean under = ratio < 0.8;
        boolean over = ratio > 1.25;
        return new Plan(params, tokens, fit.predict(params, tokens),
                tokens / params, 6.0 * params * tokens, under, over);
    }
}
