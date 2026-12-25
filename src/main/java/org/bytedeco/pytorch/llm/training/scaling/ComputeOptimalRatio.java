/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.training.scaling;

/**
 * <b>ComputeOptimalRatio</b>: the optimal token-to-parameter ratio under a
 * compute budget.
 *
 * <h2>The derivation</h2>
 *
 * <p>The joint scaling law is</p>
 *
 * \[ L(N, D) = E + A N^{-\alpha} + B D^{-\beta} \]
 *
 * <p>Under a fixed compute budget $C = 6ND$, we substitute
 * $D = C/(6N)$:</p>
 *
 * \[ L(N) = E + A N^{-\alpha} + B \left(\frac{6N}{C}\right)^{\beta} \]
 *
 * <p>Differentiating with respect to $N$ and setting the derivative to
 * zero:</p>
 *
 * \[ -\alpha A N^{-(\alpha+1)} + 6^{\beta} B \beta C^{-\beta} N^{\beta-1} = 0 \]
 *
 * <p>which yields</p>
 *
 * \[ N^* = \left(\frac{\alpha A}{6^{\beta} \beta B}\right)^{\frac{1}{\alpha+\beta}}
 *         C^{\frac{\beta}{\alpha+\beta}} \]
 *
 * <p>and therefore the compute-optimal ratio</p>
 *
 * \[ \boxed{\frac{D^*}{N^*} = \frac{C}{6 (N^*)^2}} \]
 *
 * <p>The same result can be written in a budget-free form, by setting
 * $C = 6N D$ in the expression for $N^*$:</p>
 *
 * \[ \left(\frac{D}{N}\right)^{*} =
 *     \left(\frac{A(1-\alpha)}{B\alpha}\right)^{\frac{1}{1-\alpha}} \]
 *
 * <p>which is the "Chinchilla ratio" — <b>independent of the compute
 * budget</b>. This is the classical result, and it is the one the
 * "20 tokens per parameter" rule of thumb comes from.</p>
 *
 * <h2>Why the budget-free form is often wrong in 2026</h2>
 *
 * <p>The derivation above assumes the <b>joint</b> law with the exponents
 * $\alpha$ and $\beta$ of the Chinchilla paper. Two things changed since:</p>
 *
 * <ol>
 *   <li><b>The data term's exponent grew.</b> For heavily-filtered modern
 *       corpora the data is more informative per token, so $\beta$ is
 *       larger relative to $\alpha$ — and the optimum shifts toward
 *       <i>fewer</i> tokens per parameter, not more.</li>
 *   <li><b>The inference budget matters.</b> Chinchilla-optimal is
 *       <i>compute</i>-optimal, not <i>deployment</i>-optimal. If the model
 *       will be served at high request volume, the inference cost dominates
 *       and a smaller model trained on more tokens wins. This is the
 *       "Chinchilla-optimal ≠ inference-optimal" distinction, and it is the
 *       single most consequential decision in a pretraining budget plan.</li>
 * </ol>
 *
 * <p>This class therefore exposes <b>three</b> ratios, not one:</p>
 * <ul>
 *   <li>{@link #computeOptimalRatio()} — the classical Chinchilla ratio;</li>
 *   <li>{@link #computeOptimalRatio(double)} — the ratio as a function of
 *       the compute budget (the joint law's exponents make it
 *       budget-dependent);</li>
 *   <li>{@link #deploymentOptimalRatio(double)} — the ratio that minimises
 *       the <b>total</b> cost (training + a weighted inference bill) rather
 *       than the training compute alone.</li>
 * </ul>
 */
public final class ComputeOptimalRatio {

    /** The planning assumptions. */
    public static final class Config {
        private double a = 1.0;
        private double alpha = 0.34;
        private double b = 1.0;
        private double beta = 0.28;
        private double irreducible = 0.0;
        private double flopsPerParamToken = 6.0;
        /** The weight of the inference cost relative to the training cost. */
        private double inferenceWeight = 0.0;
        /**
         * The assumed number of times the trained model is served, divided
         * by the number of training tokens — the scale of the inference
         * bill relative to the training compute.
         */
        private double inferenceScale = 1.0;

        /** The coefficient $A$ of the model-size term. */
        public Config a(double v) { this.a = v; return this; }
        /** The exponent $\alpha$ of the model-size term. */
        public Config alpha(double v) {
            if (v <= 0 || v >= 1) throw new IllegalArgumentException("alpha must be in (0, 1)");
            this.alpha = v; return this;
        }
        /** The coefficient $B$ of the data term. */
        public Config b(double v) { this.b = v; return this; }
        /** The exponent $\beta$ of the data term. */
        public Config beta(double v) {
            if (v <= 0 || v >= 1) throw new IllegalArgumentException("beta must be in (0, 1)");
            this.beta = v; return this;
        }
        /** The irreducible loss $E$. */
        public Config irreducible(double v) { this.irreducible = v; return this; }
        /** The FLOPs per parameter per token ($C = 6ND$). */
        public Config flopsPerParamToken(double v) {
            if (v <= 0) throw new IllegalArgumentException("flops_per_param_token must be positive");
            this.flopsPerParamToken = v; return this;
        }
        /**
         * The weight of the inference cost in the total cost.
         *
         * <p>Zero means "pure compute-optimal" (the classical Chinchilla
         * answer). One means the inference bill counts as much as the
         * training bill.</p>
         */
        public Config inferenceWeight(double v) {
            if (v < 0) throw new IllegalArgumentException("inference_weight must be >= 0");
            this.inferenceWeight = v; return this;
        }
        /** The scale of the inference bill relative to the training compute. */
        public Config inferenceScale(double v) {
            if (v <= 0) throw new IllegalArgumentException("inference_scale must be positive");
            this.inferenceScale = v; return this;
        }

        public double a() { return a; }
        public double alpha() { return alpha; }
        public double b() { return b; }
        public double beta() { return beta; }
        public double irreducible() { return irreducible; }
        public double flopsPerParamToken() { return flopsPerParamToken; }
        public double inferenceWeight() { return inferenceWeight; }
        public double inferenceScale() { return inferenceScale; }
    }

    private final Config config;

    public ComputeOptimalRatio() { this(new Config()); }

    public ComputeOptimalRatio(Config config) {
        this.config = config != null ? config : new Config();
    }

    public Config config() { return config; }

    /**
     * Builds the configuration from a fitted {@link ScalingLawTracker.Fit}.
     */
    public static ComputeOptimalRatio from(ScalingLawTracker.Fit fit) {
        return new ComputeOptimalRatio(new Config()
                .a(fit.a()).alpha(fit.alpha())
                .b(fit.b()).beta(fit.beta())
                .irreducible(fit.irreducible()));
    }

    /**
     * Builds the configuration from a fitted {@link ChinchillaScaling.Fit},
     * assuming the classical Chinchilla data exponent.
     */
    public static ComputeOptimalRatio from(ChinchillaScaling.Fit fit, double beta) {
        return new ComputeOptimalRatio(new Config()
                .a(fit.a()).alpha(fit.alpha())
                .b(1.0).beta(beta)
                .irreducible(fit.irreducible()));
    }

    /**
     * The <b>budget-free</b> Chinchilla ratio:
     * $\left(\frac{D}{N}\right)^* = \left(\frac{A(1-\alpha)}{B\alpha}\right)^{1/(1-\alpha)}$.
     */
    public double computeOptimalRatio() {
        double alpha = config.alpha();
        double beta = config.beta();
        double inner = config.a() * (1.0 - alpha) / (config.b() * alpha);
        // The budget-free form assumes the exponents satisfy the Chinchilla
        // relation; when they do not, the budget-dependent form is used
        // instead (and this method reports the budget-free approximation).
        double r = Math.pow(inner, 1.0 / (1.0 - alpha));
        // ★ The classical form ignores the data exponent, which only
        //   enters through the budget. When the budget is not 1, the
        //   budget-free ratio is an approximation; the exact value is
        //   computeOptimalRatio(flops).
        return r;
    }

    /**
     * The compute-optimal ratio for a given FLOP budget.
     *
     * <p>Uses the exact joint-law derivation:
     * $N^* = \left(\frac{\alpha A}{6^{\beta}\beta B}\right)^{1/(\alpha+\beta)}
     * C^{\beta/(\alpha+\beta)}$ and $D^* / N^* = C / (6 (N^*)^2)$.</p>
     */
    public double computeOptimalRatio(double flops) {
        double alpha = config.alpha();
        double beta = config.beta();
        double k = config.flopsPerParamToken();
        double coeff = alpha * config.a() / (Math.pow(k, beta) * beta * config.b());
        double nStar = Math.pow(coeff, 1.0 / (alpha + beta))
                * Math.pow(flops, beta / (alpha + beta));
        if (nStar <= 0) return 0.0;
        return flops / (k * nStar * nStar);
    }

    /**
     * The compute-optimal parameter count for a given FLOP budget.
     */
    public double computeOptimalParams(double flops) {
        double alpha = config.alpha();
        double beta = config.beta();
        double k = config.flopsPerParamToken();
        double coeff = alpha * config.a() / (Math.pow(k, beta) * beta * config.b());
        return Math.pow(coeff, 1.0 / (alpha + beta))
                * Math.pow(flops, beta / (alpha + beta));
    }

    /**
     * The compute-optimal token count for a given FLOP budget.
     */
    public double computeOptimalTokens(double flops) {
        double n = computeOptimalParams(flops);
        return n <= 0 ? 0.0 : flops / (config.flopsPerParamToken() * n);
    }

    /**
     * The <b>deployment-optimal</b> ratio: the ratio that minimises the
     * <i>total</i> cost (training compute + the weighted inference bill)
     * rather than the training compute alone.
     *
     * <p>The total cost is</p>
     *
     * \[ \text{cost}(N, D) = 6ND + w \cdot \text{scale} \cdot N \]
     *
     * <p>with $D = C/(6N)$ fixed by the training budget. The first term is
     * the training compute (constant under the constraint), so the optimum
     * is found by minimising the second term plus the loss. A larger
     * inference weight therefore pushes the optimum toward a
     * <b>smaller</b> model (more tokens per parameter).</p>
     */
    public double deploymentOptimalRatio(double flops) {
        double w = config.inferenceWeight();
        if (w <= 0) return computeOptimalRatio(flops);

        double alpha = config.alpha();
        double beta = config.beta();
        double k = config.flopsPerParamToken();
        double scale = config.inferenceScale();

        // The total cost as a function of N:
        //   cost(N) = C + w*scale*N + E + A*N^-alpha + B*(k*N/C)^beta
        // Differentiate:
        //   d/dN = w*scale - alpha*A*N^(-alpha-1) + B*beta*k^beta*C^-beta*N^(beta-1)
        // and solve numerically by bisection on the derivative's sign.
        // The derivative is monotone in the relevant regime, so a bisection
        // on a log-spaced bracket is robust.
        double lo = Math.log(1e3);
        double hi = Math.log(1e13);
        // The derivative is decreasing in N when beta-1 < 0 and
        // -alpha-1 < 0, i.e. always for alpha, beta in (0, 1). So the
        // derivative is strictly decreasing → a unique root exists if the
        // signs at the ends differ.
        double dLo = derivative(Math.exp(lo), flops, w, scale, alpha, beta, k);
        double dHi = derivative(Math.exp(hi), flops, w, scale, alpha, beta, k);
        if (dLo * dHi > 0) {
            // No interior optimum: the inference bill dominates so hard
            // that the smallest model wins.
            return Double.POSITIVE_INFINITY;
        }
        for (int i = 0; i < 200; i++) {
            double mid = 0.5 * (lo + hi);
            double d = derivative(Math.exp(mid), flops, w, scale, alpha, beta, k);
            if (d * dLo > 0) { lo = mid; dLo = d; } else { hi = mid; }
        }
        double nStar = Math.exp(0.5 * (lo + hi));
        if (nStar <= 0) return 0.0;
        return flops / (k * nStar * nStar);
    }

    private double derivative(double n, double flops, double w, double scale,
                              double alpha, double beta, double k) {
        double d = w * scale
                - alpha * config.a() * Math.pow(n, -alpha - 1.0)
                + config.b() * beta * Math.pow(k, beta) * Math.pow(flops, -beta)
                        * Math.pow(n, beta - 1.0);
        return d;
    }

    /**
     * A complete budget plan.
     */
    public static final class Plan {
        private final double flops;
        private final double params;
        private final double tokens;
        private final double ratio;
        private final double predictedLoss;

        Plan(double flops, double params, double tokens, double ratio, double predictedLoss) {
            this.flops = flops;
            this.params = params;
            this.tokens = tokens;
            this.ratio = ratio;
            this.predictedLoss = predictedLoss;
        }

        public double flops() { return flops; }
        /** The compute-optimal parameter count. */
        public double params() { return params; }
        /** The compute-optimal token count. */
        public double tokens() { return tokens; }
        /** The tokens-per-parameter ratio. */
        public double ratio() { return ratio; }
        /** The predicted loss at the optimum. */
        public double predictedLoss() { return predictedLoss; }

        @Override
        public String toString() {
            return String.format("Plan{N=%.4g, D=%.4g, D/N=%.2f, loss=%.4f}",
                    params, tokens, ratio, predictedLoss);
        }
    }

    /**
     * Builds the compute-optimal plan for a FLOP budget.
     */
    public Plan plan(double flops) {
        double n = computeOptimalParams(flops);
        double d = computeOptimalTokens(flops);
        double ratio = n <= 0 ? 0.0 : d / n;
        double loss = config.irreducible()
                + config.a() / Math.pow(n, config.alpha())
                + config.b() / Math.pow(d, config.beta());
        return new Plan(flops, n, d, ratio, loss);
    }

    /**
     * The predicted loss of a proposed run.
     */
    public double predictLoss(double params, double tokens) {
        return config.irreducible()
                + config.a() / Math.pow(params, config.alpha())
                + config.b() / Math.pow(tokens, config.beta());
    }

    /**
     * A human-readable report of the budget planning, for the preflight
     * report.
     */
    public String report(double flops) {
        Plan p = plan(flops);
        StringBuilder sb = new StringBuilder();
        sb.append("Compute-optimal plan:\n");
        sb.append(String.format("  budget      = %.4g FLOPs%n", flops));
        sb.append(String.format("  params      = %.4g%n", p.params()));
        sb.append(String.format("  tokens      = %.4g%n", p.tokens()));
        sb.append(String.format("  D/N         = %.2f%n", p.ratio()));
        sb.append(String.format("  loss        = %.5f%n", p.predictedLoss()));
        double depRatio = deploymentOptimalRatio(flops);
        if (config.inferenceWeight() > 0) {
            sb.append(String.format("  D/N (deployment-optimal) = %s%n",
                    Double.isInfinite(depRatio) ? "∞ (the inference bill dominates)"
                            : String.format("%.2f", depRatio)));
            if (depRatio > p.ratio() * 1.5) {
                sb.append("  ⚠ the deployment-optimal ratio is far above the "
                        + "compute-optimal one: the inference bill dominates\n");
            }
        }
        return sb.toString();
    }
}
