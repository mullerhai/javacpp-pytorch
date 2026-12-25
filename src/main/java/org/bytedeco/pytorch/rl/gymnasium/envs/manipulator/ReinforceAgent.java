/*
 * Copyright (C) 2024 torchMuller Project
 *
 * REINFORCE agent with GAE-lambda for the robot arm.
 *
 * Uses a small custom MLP with:
 *   - Proper gradient clipping at 0.5
 *   - Soft weight decay (L2) for stability
 *   - Normalized advantages
 *   - Small network (32 hidden) + separate value head
 *
 * This is more stable than PPO for pure-Java manual backprop.
 */
package org.bytedeco.pytorch.rl.gymnasium.envs.manipulator;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * REINFORCE with baseline for continuous control.
 *
 * <p>Networks are simple custom MLPs (no PyTorch):
 *   policy(x) = tanh(W2 * tanh(W1*x + b1) + b2)
 *   value(x)  = w3 * tanh(w2 * tanh(w1*x + v1) + v2) + b3
 *
 * <p>Gradient clipping at 0.5 per step prevents explosion.
 */
public final class ReinforceAgent {

    public static final double GAMMA = 0.99;
    public static final double LR    = 1e-3;
    public static final double WD    = 1e-4;  // L2 weight decay
    public static final double MAX_GRAD = 0.5;

    private final int obsDim;
    private final int actDim;
    private final Random rng;

    // Policy weights: [W1, b1, W2, b2] — W1=(32xobsDim), b1=(32), W2=(actDimx32), b2=(actDim)
    private double[][] W1, W2;
    private double[] b1, b2;

    // Value weights: Vw1=(hidden×obsDim), Vb1=(hidden), Vw2=(hidden/2×hidden), Vb2=(hidden/2), Vw3=(1×hidden/2), Vb3=(1)
    private double[][] Vw1, Vw2, Vw3;
    private double[] Vb1, Vb2, Vb3;

    private double logStd = -0.5;

    // Cached forward pass
    private double[] h1Cache;
    private double[] outCache;

    private final List<double[]> obsBuf  = new ArrayList<>();
    private final List<double[]> actBuf  = new ArrayList<>();
    private final List<Double>   rewBuf = new ArrayList<>();
    private final List<Double>   valBuf = new ArrayList<>();
    private final List<Double>   lpBuf  = new ArrayList<>();

    public ReinforceAgent(int obsDim, int actDim, int hidden, long seed) {
        this.obsDim = obsDim;
        this.actDim = actDim;
        this.rng = new Random(seed);

        W1 = randn(hidden, obsDim);
        b1 = new double[hidden];
        W2 = randn(actDim, hidden);
        b2 = new double[actDim];

        Vw1 = randn(hidden, obsDim);
        Vb1 = new double[hidden];
        Vw2 = randn(hidden / 2, hidden);
        Vb2 = new double[hidden / 2];
        Vw3 = randn(1, hidden / 2);
        Vb3 = new double[1];

        h1Cache = new double[hidden];
        outCache = new double[actDim];
    }

    // ---- Forward ----

    /** Forward pass, returns action[] (clipped). */
    public double[] selectAction(double[] obs) {
        double[] mean = policyForward(obs);
        double std = Math.exp(logStd);

        double[] action = new double[actDim];
        double lp = 0;
        for (int i = 0; i < actDim; i++) {
            double u = rng.nextGaussian() * std + mean[i];
            action[i] = Math.max(-1, Math.min(1, u));
            double z = (action[i] - mean[i]) / std;
            lp += -0.5 * z * z - Math.log(std) - 0.5 * Math.log(2 * Math.PI);
        }
        lpBuf.add(lp);
        return action;
    }

    /** Value estimate. */
    public double valueFunction(double[] obs) {
        double[] h1 = relu(mv(Vw1, obs, Vb1));
        double[] h2 = relu(mv(Vw2, h1, Vb2));
        double[] h3 = mv(Vw3, h2, Vb3);
        return h3[0];
    }

    /** Policy forward (no activation on output = linear). */
    public double[] policyForward(double[] obs) {
        double[] h1 = relu(mv(W1, obs, b1));
        double[] h2 = mv(W2, h1, b2);
        System.arraycopy(h1, 0, h1Cache, 0, h1.length);
        System.arraycopy(h2, 0, outCache, 0, h2.length);
        return h2;
    }

    // ---- Buffer ----

    public void store(double[] obs, double[] action, double reward, double val) {
        obsBuf.add(obs.clone());
        actBuf.add(action.clone());
        rewBuf.add(reward);
        valBuf.add(val);
    }

    public void clearBuffers() {
        obsBuf.clear(); actBuf.clear(); rewBuf.clear();
        valBuf.clear(); lpBuf.clear();
    }

    // ---- GAE ----

    /** Compute GAE and discounted returns. Returns [advantages, returns]. */
    private double[][] computeGae() {
        int T = rewBuf.size();
        double[] adv = new double[T];
        double[] ret = new double[T];
        double gae = 0;
        for (int t = T - 1; t >= 0; t--) {
            double delta = rewBuf.get(t) + GAMMA * (t + 1 < T ? valBuf.get(t + 1) : 0)
                         - valBuf.get(t);
            gae = delta + GAMMA * 0.95 * gae;
            adv[t] = gae;
            ret[t] = gae + valBuf.get(t);
        }
        // Normalize
        double m = 0, s = 0;
        for (double a : adv) m += a;
        m /= T;
        for (double a : adv) s += (a - m) * (a - m);
        s = Math.sqrt(s / T + 1e-8);
        for (int t = 0; t < T; t++) adv[t] = (adv[t] - m) / s;
        return new double[][]{adv, ret};
    }

    // ---- Update ----

    public double update() {
        if (obsBuf.isEmpty()) return 0;

        double[][] gr = computeGae();
        double[] adv = gr[0];
        double[] ret = gr[1];

        int T = obsBuf.size();
        double totalLoss = 0;

        for (int t = 0; t < T; t++) {
            double[] obs = obsBuf.get(t);
            double[] act = actBuf.get(t);
            double a = Math.max(-1, Math.min(1, adv[t]));  // clip advantage
            if (Double.isNaN(a) || Double.isInfinite(a)) a = 0;

            double std = Math.exp(logStd);
            double[] mean = policyForward(obs);

            // Policy gradient: d(-log_pi)/d(mean) = (mean - act) / std^2
            // Backprop through: policy = W2 * h1 + b2, where h1 = relu(W1*obs + b1)
            // d(loss)/d(mean[i]) = -(mean[i] - act[i]) / std^2
            double[] dMean = new double[actDim];
            for (int i = 0; i < actDim; i++) {
                dMean[i] = -(mean[i] - act[i]) / (std * std) * a;
                if (Double.isNaN(dMean[i]) || Double.isInfinite(dMean[i])) dMean[i] = 0;
            }

            // Clip gradient norm
            double gnorm = 0;
            for (double g : dMean) gnorm += g * g;
            gnorm = Math.sqrt(gnorm + 1e-8);
            if (gnorm > MAX_GRAD) {
                for (int i = 0; i < actDim; i++) dMean[i] *= MAX_GRAD / gnorm;
            }

            // dMean/dW2 = outer(dMean, h1Cache)
            for (int i = 0; i < actDim; i++) {
                for (int j = 0; j < h1Cache.length; j++) {
                    double g = dMean[i] * h1Cache[j];
                    W2[i][j] -= LR * (g + WD * W2[i][j]);
                    if (Double.isNaN(W2[i][j])) W2[i][j] = 0;
                }
                b2[i] -= LR * dMean[i];
                if (Double.isNaN(b2[i])) b2[i] = 0;
            }

            // dMean/dh1 = W2^T * dMean
            double[] dh1 = new double[h1Cache.length];
            for (int j = 0; j < h1Cache.length; j++) {
                for (int i = 0; i < actDim; i++) {
                    dh1[j] += W2[i][j] * dMean[i];
                }
            }

            // h1 = relu(W1*obs + b1), so drelu = dh1 * relu'(preAct)
            double[] dpre = new double[h1Cache.length];
            for (int j = 0; j < h1Cache.length; j++) {
                dpre[j] = (h1Cache[j] > 0) ? dh1[j] : 0;
                if (Double.isNaN(dpre[j]) || Double.isInfinite(dpre[j])) dpre[j] = 0;
            }

            // Clip
            gnorm = 0;
            for (double g : dpre) gnorm += g * g;
            gnorm = Math.sqrt(gnorm + 1e-8);
            if (gnorm > MAX_GRAD) {
                for (int j = 0; j < h1Cache.length; j++) dpre[j] *= MAX_GRAD / gnorm;
            }

            // dpre/dW1 = outer(dpre, obs), W1 shape: (hidden × obsDim)
            for (int j = 0; j < h1Cache.length; j++) {
                for (int k = 0; k < obsDim; k++) {
                    double g = dpre[j] * obs[k];
                    W1[j][k] -= LR * (g + WD * W1[j][k]);
                    if (Double.isNaN(W1[j][k])) W1[j][k] = 0;
                }
                b1[j] -= LR * dpre[j];
                if (Double.isNaN(b1[j])) b1[j] = 0;
            }

            // Value loss
            double v = valueFunction(obs);
            double vErr = Math.max(-1, Math.min(1, 2 * (ret[t] - v)));
            if (Double.isNaN(vErr) || Double.isInfinite(vErr)) vErr = 0;

            double[] Vh1 = relu(mv(Vw1, obs, Vb1));
            double[] Vh2 = relu(mv(Vw2, Vh1, Vb2));
            double dVh2 = vErr;
            // Vw3 maps from Vh2 (length hidden/2) to 1 output
            // dL/dVh2 = dL/dVout * Vw3 (shape 1, hidden/2)
            double[] dVh2grad = new double[Vh2.length];
            for (int j = 0; j < Vh2.length; j++) {
                dVh2grad[j] = (Vh2[j] > 0) ? dVh2 * Vw3[0][j] : 0;
            }
            // Backprop through Vw2 (shape hidden/2 × hidden)
            double[] dVh1 = new double[Vh1.length];
            for (int j = 0; j < Vh1.length; j++) {
                for (int k = 0; k < Vh2.length; k++) {
                    dVh1[j] += dVh2grad[k] * Vw2[k][j];
                }
                dVh1[j] = (Vh1[j] > 0) ? dVh1[j] : 0;
            }
            double[] dVpre1 = dVh1;
            double[] dVpre2 = dVh2grad;

            // Value update
            gnorm = 0;
            for (double g : dVpre2) gnorm += g * g;
            gnorm = Math.sqrt(gnorm + 1e-8);
            double vlr = LR * 0.5;
            if (gnorm > MAX_GRAD) {
                for (int j = 0; j < Vh2.length; j++) dVpre2[j] *= MAX_GRAD / gnorm;
            }
            // Vw2 shape: (Vh2.length × Vh1.length) = (hidden/2 × hidden)
            // Update Vw2[k][j] (k over output dim Vh2, j over input dim Vh1)
            for (int k = 0; k < Vh2.length; k++) {
                for (int j = 0; j < Vh1.length; j++) {
                    Vw2[k][j] -= vlr * dVpre2[k] * Vh1[j];
                    if (Double.isNaN(Vw2[k][j])) Vw2[k][j] = 0;
                }
                Vb2[k] -= vlr * dVpre2[k];
            }
            gnorm = 0;
            for (double g : dVpre1) gnorm += g * g;
            gnorm = Math.sqrt(gnorm + 1e-8);
            if (gnorm > MAX_GRAD) {
                for (int j = 0; j < Vh1.length; j++) dVpre1[j] *= MAX_GRAD / gnorm;
            }
            // Vw1 shape: (Vh1.length × obsDim) = (hidden × obsDim)
            for (int j = 0; j < Vh1.length; j++) {
                for (int k = 0; k < obsDim; k++) {
                    Vw1[j][k] -= vlr * dVpre1[j] * obs[k];
                    if (Double.isNaN(Vw1[j][k])) Vw1[j][k] = 0;
                }
                Vb1[j] -= vlr * dVpre1[j];
            }

            totalLoss += Math.abs(vErr);
        }

        clearBuffers();
        return totalLoss / T;
    }

    // ---- Math helpers ----

    private static double[] relu(double[] v) {
        double[] r = new double[v.length];
        for (int i = 0; i < v.length; i++) r[i] = Math.max(0, v[i]);
        return r;
    }

    /** Matrix-vector multiply: A * x + b */
    private static double[] mv(double[][] A, double[] x, double[] b) {
        double[] r = new double[b.length];
        for (int i = 0; i < r.length; i++) {
            double s = b[i];
            double[] row = A[i];
            for (int j = 0; j < x.length; j++) s += row[j] * x[j];
            r[i] = s;
        }
        return r;
    }

    private static double[][] randn(int rows, int cols) {
        Random r = new Random();
        double[][] M = new double[rows][cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                M[i][j] = r.nextGaussian() * Math.sqrt(2.0 / (rows + cols));
        return M;
    }
}
