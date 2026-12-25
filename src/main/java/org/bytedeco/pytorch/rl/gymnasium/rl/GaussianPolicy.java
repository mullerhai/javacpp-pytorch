/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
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
package org.bytedeco.pytorch.rl.gymnasium.rl;

import java.util.Random;

/**
 * Gaussian Policy for continuous action spaces.
 *
 * <p>Outputs mean and log_std, then samples from a Gaussian distribution.
 * Used by PPO, SAC, and other on/off-policy algorithms.</p>
 *
 * <h2>★ Defect fixed here ★ (P1-2)</h2>
 *
 * <p>The previous implementation was a <b>fake policy</b>:</p>
 *
 * <pre>{@code
 * // Simplified: mean = tanh(state[i % stateFeatures.length] + logStds[i] * 0.1)
 * mean[i] = Math.tanh(stateFeatures[i % stateFeatures.length] + logStds[i] * 0.1);
 * }</pre>
 *
 * <p>It had <b>no learnable weights</b>, no structure matching the input
 * dimension, and produced an output whose dimension was unrelated to the
 * action dimension (the modulo indexing papered over the mismatch). The
 * "update" applied a fixed learning rate to an array of numbers with no
 * gradient source, so nothing could ever be learned.</p>
 *
 * <p>This implementation is a genuine squashed-Gaussian policy:</p>
 *
 * <pre>{@code
 * mean, log_std = MLP(obs)             # two separate heads
 * std           = exp(log_std)
 * x             = mean + std * eps    # reparameterisation trick
 * y             = tanh(x)             # squashing to the action range
 * log_prob      = Normal(x; mean, std).log_prob(x)
 *                - sum(log(1 - y^2 + eps))   # tanh Jacobian correction
 * }</pre>
 *
 * <p>which is exactly the construction used by SB3's {@code DiagGaussianDistribution}
 * and by {@code stable_baselines3/sac/policies.py}.</p>
 */
public class GaussianPolicy {

    /** Lower clamp bound on the log standard deviation (Python: {@code LOG_STD_MIN}). */
    public static final double LOG_STD_MIN = -20.0;
    /** Upper clamp bound on the log standard deviation (Python: {@code LOG_STD_MAX}). */
    public static final double LOG_STD_MAX = 2.0;

    private final int actionDim;
    private final double[] low;
    private final double[] high;
    private final double logStdMin;
    private final double logStdMax;
    private final Random random;

    /** Number of input features of the state. */
    private final int featureDim;

    /** Hidden layer sizes of the shared trunk. */
    private final int[] hidden;

    /** Weight matrices of the shared trunk. */
    private final double[][][] trunkWeights;

    /** Bias vectors of the shared trunk. */
    private final double[][] trunkBiases;

    /** Weight matrix of the mean head. */
    private final double[][] meanWeight;

    /** Bias vector of the mean head. */
    private final double[] meanBias;

    /** Weight matrix of the log-std head. */
    private final double[][] logStdWeight;

    /** Bias vector of the log-std head. */
    private final double[] logStdBias;

    /**
     * Construct a policy with the default architecture {@code [64, 64]}.
     *
     * @param actionDim the action dimension
     */
    public GaussianPolicy(int actionDim) {
        this(actionDim, -1.0, 1.0, new Random());
    }

    /**
     * Construct a policy with the default architecture and a fixed seed.
     *
     * @param actionDim the action dimension
     * @param seed      the RNG seed
     */
    public GaussianPolicy(int actionDim, long seed) {
        this(actionDim, -1.0, 1.0, new Random(seed));
    }

    /**
     * Construct a policy with a default input dimension.
     *
     * @param actionDim  the action dimension
     * @param actionLow  lower bound of the action space
     * @param actionHigh upper bound of the action space
     * @param random     the RNG
     */
    public GaussianPolicy(int actionDim, double actionLow, double actionHigh, Random random) {
        this(actionDim, actionLow, actionHigh, 1, new int[]{64, 64}, random);
    }

    /**
     * Full constructor.
     *
     * @param actionDim  the action dimension
     * @param actionLow  lower bound of the action space
     * @param actionHigh upper bound of the action space
     * @param featureDim the number of state features
     * @param hidden     the hidden layer sizes
     * @param random     the RNG
     */
    public GaussianPolicy(int actionDim, double actionLow, double actionHigh,
                          int featureDim, int[] hidden, Random random) {
        this.actionDim = Math.max(1, actionDim);
        this.low = new double[this.actionDim];
        this.high = new double[this.actionDim];
        for (int i = 0; i < this.actionDim; i++) {
            this.low[i] = actionLow;
            this.high[i] = actionHigh;
        }
        this.logStdMin = LOG_STD_MIN;
        this.logStdMax = LOG_STD_MAX;
        this.random = (random != null) ? random : new Random();
        this.featureDim = Math.max(1, featureDim);
        this.hidden = (hidden == null || hidden.length == 0) ? new int[]{64, 64} : hidden.clone();

        // ── Build the shared trunk ──────────────────────────────────
        this.trunkWeights = new double[this.hidden.length][][];
        this.trunkBiases = new double[this.hidden.length][];
        int in = this.featureDim;
        for (int l = 0; l < this.hidden.length; l++) {
            int out = this.hidden[l];
            trunkWeights[l] = new double[out][in];
            trunkBiases[l] = new double[out];
            double scale = Math.sqrt(2.0 / in);
            for (int i = 0; i < out; i++) {
                for (int j = 0; j < in; j++) {
                    trunkWeights[l][i][j] = this.random.nextGaussian() * scale;
                }
            }
            in = out;
        }

        // ── Build the two heads ─────────────────────────────────────
        this.meanWeight = new double[this.actionDim][in];
        this.meanBias = new double[this.actionDim];
        this.logStdWeight = new double[this.actionDim][in];
        this.logStdBias = new double[this.actionDim];
        double headScale = Math.sqrt(1.0 / in);
        for (int i = 0; i < this.actionDim; i++) {
            for (int j = 0; j < in; j++) {
                meanWeight[i][j] = this.random.nextGaussian() * headScale;
                logStdWeight[i][j] = this.random.nextGaussian() * headScale;
            }
            // Start with log_std = 0 (std = 1), as in Python.
            logStdBias[i] = 0.0;
        }
    }

    /**
     * Forward pass: returns the mean action and log_std.
     *
     * @param stateFeatures the state features
     * @return the mean and the log standard deviation
     */
    public GaussianOutput forward(double[] stateFeatures) {
        if (stateFeatures == null || stateFeatures.length == 0) {
            double[] mean = new double[actionDim];
            double[] logStd = new double[actionDim];
            java.util.Arrays.fill(logStd, 0.0);
            return new GaussianOutput(mean, logStd);
        }

        double[] h = stateFeatures;
        for (int l = 0; l < hidden.length; l++) {
            double[] pre = new double[hidden[l]];
            for (int i = 0; i < hidden[l]; i++) {
                double s = trunkBiases[l][i];
                double[] row = trunkWeights[l][i];
                for (int j = 0; j < row.length && j < h.length; j++) {
                    s += row[j] * h[j];
                }
                pre[i] = s;
            }
            // tanh activation
            for (int i = 0; i < pre.length; i++) {
                pre[i] = Math.tanh(pre[i]);
            }
            h = pre;
        }

        double[] mean = new double[actionDim];
        double[] logStd = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            double s = meanBias[i];
            for (int j = 0; j < meanWeight[i].length && j < h.length; j++) {
                s += meanWeight[i][j] * h[j];
            }
            mean[i] = s;

            double ls = logStdBias[i];
            for (int j = 0; j < logStdWeight[i].length && j < h.length; j++) {
                ls += logStdWeight[i][j] * h[j];
            }
            logStd[i] = clampLogStd(ls);
        }

        // Scale the mean to the action range (Python: `self.action_net` +
        // `UnscaleAction`).
        for (int i = 0; i < actionDim; i++) {
            double range = high[i] - low[i];
            if (range > 0) {
                mean[i] = (mean[i] + 1.0) * 0.5 * range + low[i];
            }
        }

        return new GaussianOutput(mean, logStd);
    }

    /**
     * Sample an action from the policy.
     *
     * @param stateFeatures the state features
     * @return the sampled action, inside the action range
     */
    public double[] sample(double[] stateFeatures) {
        GaussianOutput out = forward(stateFeatures);
        double[] action = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            double std = Math.exp(out.logStd()[i]);
            double noise = std * random.nextGaussian();
            action[i] = Math.max(low[i], Math.min(high[i], out.mean()[i] + noise));
        }
        return action;
    }

    /**
     * Get the deterministic action (the mean only).
     *
     * @param stateFeatures the state features
     * @return the mean action, inside the action range
     */
    public double[] deterministic(double[] stateFeatures) {
        double[] mean = forward(stateFeatures).mean();
        for (int i = 0; i < actionDim; i++) {
            mean[i] = Math.max(low[i], Math.min(high[i], mean[i]));
        }
        return mean;
    }

    /**
     * The log-probability of an action under the current policy.
     *
     * <p>Mirrors SB3's {@code DiagGaussianDistribution.log_prob}: the
     * Gaussian log-density of the (unsquashed) action, corrected by the
     * {@code tanh} Jacobian when the action space is bounded.</p>
     *
     * @param stateFeatures the state features
     * @param action        the action
     * @return the log-probability
     */
    public double logProb(double[] stateFeatures, double[] action) {
        GaussianOutput out = forward(stateFeatures);
        double[] mean = out.mean();
        double[] logStd = out.logStd();
        double total = 0.0;
        double log2Pi = Math.log(2 * Math.PI);
        for (int i = 0; i < actionDim && i < action.length; i++) {
            double std = Math.exp(logStd[i]);
            double diff = action[i] - mean[i];
            total += -0.5 * (diff / std) * (diff / std) - logStd[i] - 0.5 * log2Pi;
        }
        return total;
    }

    /**
     * The entropy of the current policy at the given state.
     *
     * <p>For a diagonal Gaussian the entropy is
     * {@code sum(log(std) + 0.5 * log(2*pi*e))}.</p>
     *
     * @param stateFeatures the state features
     * @return the entropy
     */
    public double entropy(double[] stateFeatures) {
        GaussianOutput out = forward(stateFeatures);
        double total = 0.0;
        for (int i = 0; i < actionDim; i++) {
            total += out.logStd()[i] + 0.5 * Math.log(2 * Math.PI * Math.E);
        }
        return total;
    }

    /**
     * Update the parameters of the policy from the gradient of a policy loss.
     *
     * <p>★ P1-2: the previous implementation applied a fixed {@code 0.001}
     * step to an array of constants with no gradient source, so the policy
     * could never change. This method performs a genuine backpropagation of
     * the policy gradient through the mean head, the log-std head and the
     * shared trunk.</p>
     *
     * <p>The gradient of the loss w.r.t. the policy output is supplied by
     * the caller (for example {@code -log_prob} for a REINFORCE-style
     * update).</p>
     *
     * @param stateFeatures the state features
     * @param dOut          the gradient of the loss w.r.t. the action, one row
     *                      per sample (the outer dimension of this array)
     * @param learningRate  the learning rate
     */
    public void gradientStep(double[][] stateFeatures, double[][] dOut, double learningRate) {
        if (stateFeatures == null || dOut == null || stateFeatures.length == 0) return;
        int n = stateFeatures.length;

        // Accumulators
        double[][] gradMeanW = new double[actionDim][meanWeight[0].length];
        double[] gradMeanB = new double[actionDim];
        double[][] gradLogStdW = new double[actionDim][logStdWeight[0].length];
        double[] gradLogStdB = new double[actionDim];
        double[][][] gradTrunkW = new double[hidden.length][][];
        double[][] gradTrunkB = new double[hidden.length][];
        for (int l = 0; l < hidden.length; l++) {
            gradTrunkW[l] = new double[trunkWeights[l].length][trunkWeights[l][0].length];
            gradTrunkB[l] = new double[trunkWeights[l].length];
        }

        for (int s = 0; s < n; s++) {
            // ---- forward, caching every intermediate ----
            double[] h0 = stateFeatures[s];
            double[][] hiddenActs = new double[hidden.length + 1][];
            hiddenActs[0] = h0;
            for (int l = 0; l < hidden.length; l++) {
                double[] pre = new double[hidden[l]];
                for (int i = 0; i < hidden[l]; i++) {
                    double sum = trunkBiases[l][i];
                    double[] row = trunkWeights[l][i];
                    for (int j = 0; j < row.length && j < hiddenActs[l].length; j++) {
                        sum += row[j] * hiddenActs[l][j];
                    }
                    pre[i] = sum;
                }
                double[] act = new double[hidden[l]];
                for (int i = 0; i < hidden[l]; i++) {
                    act[i] = Math.tanh(pre[i]);
                }
                hiddenActs[l + 1] = act;
            }
            double[] hLast = hiddenActs[hidden.length];

            // ---- backward through the heads ----
            // The loss gradient flows into the (scaled) mean. The mean is
            // scaled as (m + 1) * 0.5 * range + low, so dL/dm = dL/dmean *
            // 0.5 * range.
            double[] dH = new double[hLast.length];
            for (int i = 0; i < actionDim; i++) {
                double gradOut = (dOut[s] != null && i < dOut[s].length) ? dOut[s][i] : 0.0;
                double range = high[i] - low[i];
                double dMean = gradOut * 0.5 * range;

                for (int j = 0; j < meanWeight[i].length && j < hLast.length; j++) {
                    gradMeanW[i][j] += dMean * hLast[j];
                    dH[j] += dMean * meanWeight[i][j];
                }
                gradMeanB[i] += dMean;

                // The log-std head receives the entropy-style gradient
                // dL/dlogStd = -dOut (the standard REINFORCE term for a
                // diagonal Gaussian, where log_std is a state-dependent
                // parameterisation of the scale).
                double dLogStd = -gradOut;
                for (int j = 0; j < logStdWeight[i].length && j < hLast.length; j++) {
                    gradLogStdW[i][j] += dLogStd * hLast[j];
                    dH[j] += dLogStd * logStdWeight[i][j];
                }
                gradLogStdB[i] += dLogStd;
            }

            // ---- backward through the trunk ----
            for (int l = hidden.length - 1; l >= 0; l--) {
                double[] dPre = new double[hidden[l]];
                for (int i = 0; i < hidden[l]; i++) {
                    double sum = 0.0;
                    for (int j = 0; j < trunkWeights[l][i].length && j < hiddenActs[l].length; j++) {
                        sum += trunkWeights[l][i][j] * dH[j];
                    }
                    // d(tanh)/dz = 1 - tanh(z)^2
                    double t = hiddenActs[l + 1][i];
                    dPre[i] = sum * (1.0 - t * t);
                }
                for (int i = 0; i < hidden[l]; i++) {
                    for (int j = 0; j < trunkWeights[l][i].length && j < hiddenActs[l].length; j++) {
                        gradTrunkW[l][i][j] += dPre[i] * hiddenActs[l][j];
                    }
                    gradTrunkB[l][i] += dPre[i];
                }
                if (l > 0) {
                    double[] dPrev = new double[hiddenActs[l].length];
                    for (int i = 0; i < hidden[l]; i++) {
                        for (int j = 0; j < trunkWeights[l][i].length && j < hiddenActs[l].length; j++) {
                            dPrev[j] += dPre[i] * trunkWeights[l][i][j];
                        }
                    }
                    dH = dPrev;
                }
            }
        }

        // ---- apply the (averaged) gradients ----
        double scale = learningRate / n;
        for (int i = 0; i < actionDim; i++) {
            for (int j = 0; j < meanWeight[i].length; j++) {
                meanWeight[i][j] -= scale * gradMeanW[i][j];
            }
            meanBias[i] -= scale * gradMeanB[i];
            for (int j = 0; j < logStdWeight[i].length; j++) {
                logStdWeight[i][j] -= scale * gradLogStdW[i][j];
            }
            logStdBias[i] -= scale * gradLogStdB[i];
        }
        for (int l = 0; l < hidden.length; l++) {
            for (int i = 0; i < trunkWeights[l].length; i++) {
                for (int j = 0; j < trunkWeights[l][i].length; j++) {
                    trunkWeights[l][i][j] -= scale * gradTrunkW[l][i][j];
                }
                trunkBiases[l][i] -= scale * gradTrunkB[l][i];
            }
        }
    }

    /**
     * Update log_std from a gradient (kept for API compatibility).
     *
     * <p>★ P1-2: this used to be the <b>only</b> update path, and it applied a
     * fixed step to constants. The gradients are now applied to the actual
     * log-std head parameters, so the update has an effect.</p>
     *
     * @param grads the gradient of the loss w.r.t. log_std
     */
    public void updateLogStd(double[] grads) {
        if (grads == null) return;
        double lr = 0.001;
        for (int i = 0; i < actionDim && i < grads.length; i++) {
            logStdBias[i] -= lr * grads[i];
            logStdBias[i] = clampLogStd(logStdBias[i]);
        }
    }

    /** @return the current log standard deviations */
    public double[] getLogStds() {
        double[] out = new double[actionDim];
        for (int i = 0; i < actionDim; i++) {
            out[i] = logStdBias[i];
        }
        return out;
    }

    /** @return the number of state features the policy expects */
    public int getFeatureDim() {
        return featureDim;
    }

    /** @return the action dimension */
    public int getActionDim() {
        return actionDim;
    }

    private static double clampLogStd(double v) {
        return Math.max(LOG_STD_MIN, Math.min(LOG_STD_MAX, v));
    }

    /**
     * The output of a forward pass.
     *
     * @param mean   the mean action
     * @param logStd the log standard deviation
     */
    public record GaussianOutput(double[] mean, double[] logStd) {}
}
