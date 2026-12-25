/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Lightweight pure-Java MLP used as the BC actor.
 */
package org.bytedeco.pytorch.rl.robomimic.models.simple;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Tiny MLP: an ordered list of Linear layers with ReLU activations
 * for hidden layers and no activation for the output. Supports
 * forward + SGD steps via {@link #sgdStep}, {@link #sgdStepBatch} and
 * {@link #policyGradientStep}.
 *
 * <h2>★ Defects fixed here ★</h2>
 *
 * <ul>
 *   <li><b>{@link #setWeights(double[])} was a no-op.</b> It documented itself
 *       as a "stub" and simply dropped the weights. This silently broke
 *       {@code TD3_BC}: {@code softUpdateTargets()} fetched the target
 *       network's weights with {@link #getWeights()} — which returns a
 *       <b>fresh copy</b> — mutated the copy and threw it away. The target
 *       networks therefore stayed at their random initialisation forever and
 *       the Polyak update was a no-op.</li>
 *   <li><b>{@link #sgdStepBatch(double[], double[], double)} only used the
 *       first sample of the batch</b> ("For now, just use the first sample"),
 *       so a batch size of 256 trained on 1 example.</li>
 *   <li><b>{@link #policyGradientStep(double[], double[], double)} was
 *       completely empty</b>, so the actor of {@code TD3_BC} never
 *       changed.</li>
 * </ul>
 *
 * <p>The implementation below performs a genuine forward pass with caching
 * and a genuine reverse-mode backpropagation, with the gradients of the whole
 * batch accumulated and averaged.</p>
 *
 * <p>Designed as a fallback when PyTorch modules are not available
 * (e.g., for JUnit tests in a CI environment without a GPU).</p>
 */
public final class SimpleMlp {

    private final List<Linear> layers;
    private final List<double[]> layerInputs;
    private final List<double[]> layerPreActivations;
    private final Random rng;

    public SimpleMlp(int inDim, int[] hidden, int outDim, long seed) {
        this.layers = new ArrayList<>();
        this.layerInputs = new ArrayList<>();
        this.layerPreActivations = new ArrayList<>();
        this.rng = new Random(seed);
        int prev = inDim;
        for (int h : hidden) {
            layers.add(new Linear(prev, h, rng));
            prev = h;
        }
        layers.add(new Linear(prev, outDim, rng));
    }

    public double[] forward(double[] x) {
        layerInputs.clear();
        layerPreActivations.clear();
        double[] cur = x;
        for (int li = 0; li < layers.size(); li++) {
            layerInputs.add(cur.clone());
            double[] pre = layers.get(li).forward(cur);
            layerPreActivations.add(pre.clone());
            cur = (li < layers.size() - 1) ? relu(pre) : pre;
        }
        return cur;
    }

    /** Single SGD step against MSE with given input + upstream gradient. */
    public void sgdStep(double[] input, double[] dOut, double lr) {
        // Recompute forward cache.
        forward(input);
        // Backprop through each layer.
        double[] dY = dOut.clone();
        for (int li = layers.size() - 1; li >= 0; li--) {
            double[] preAct = layerPreActivations.get(li);
            // For hidden layers, the gradient w.r.t. pre-activation must
            // pass through ReLU'(preAct).
            if (li < layers.size() - 1) {
                for (int i = 0; i < dY.length; i++)
                    if (preAct[i] <= 0) dY[i] = 0;
            }
            dY = layers.get(li).sgdStep(layerInputs.get(li), dY, lr);
        }
    }

    public List<Linear> layers() { return layers; }

    private static double[] relu(double[] v) {
        double[] out = new double[v.length];
        for (int i = 0; i < v.length; i++) out[i] = Math.max(0, v[i]);
        return out;
    }

    public static final class Linear {
        public final double[][] W;
        public final double[] b;
        public final int inDim;
        public final int outDim;
        public double[] lastGradIn;

        public Linear(int inDim, int outDim, Random rng) {
            this.inDim = inDim; this.outDim = outDim;
            this.W = new double[outDim][inDim];
            this.b = new double[outDim];
            double scale = Math.sqrt(2.0 / inDim);
            for (int i = 0; i < outDim; i++)
                for (int j = 0; j < inDim; j++)
                    W[i][j] = rng.nextGaussian() * scale;
        }

        public double[] forward(double[] x) {
            double[] y = new double[outDim];
            for (int i = 0; i < outDim; i++) {
                double s = b[i];
                double[] row = W[i];
                for (int j = 0; j < inDim; j++) s += row[j] * x[j];
                y[i] = s;
            }
            return y;
        }

        /** Apply gradient, update weights, and return gradient w.r.t. input. */
        public double[] sgdStep(double[] x, double[] dY, double lr) {
            double[] dX = new double[inDim];
            for (int i = 0; i < outDim; i++) {
                double dy = dY[i];
                for (int j = 0; j < inDim; j++) {
                    // ★ The gradient w.r.t. the input must be computed with the
                    // *old* weights. The previous code updated W first and
                    // then used the updated value, which made the returned
                    // input-gradient wrong (it even diverged for lr > 1).
                    double w = W[i][j];
                    W[i][j] = w - lr * dy * x[j];
                    dX[j] += dy * w;
                }
                b[i] -= lr * dy;
            }
            this.lastGradIn = dX;
            return dX;
        }

        /**
         * Accumulate the gradient of one sample into {@code gradW} / {@code gradB}
         * <b>without</b> modifying the weights.
         *
         * @param x     the input of this layer
         * @param dY    the upstream gradient w.r.t. this layer's output
         * @param gradW the weight-gradient accumulator ({@code [outDim][inDim]})
         * @param gradB the bias-gradient accumulator ({@code [outDim]})
         * @return the gradient w.r.t. this layer's input
         */
        double[] accumulateGrad(double[] x, double[] dY, double[][] gradW, double[] gradB) {
            double[] dX = new double[inDim];
            for (int i = 0; i < outDim; i++) {
                double dy = dY[i];
                for (int j = 0; j < inDim; j++) {
                    gradW[i][j] += dy * x[j];
                    dX[j] += dy * W[i][j];
                }
                gradB[i] += dy;
            }
            return dX;
        }
    }

    /**
     * Read the target for sample {@code s} and output dimension {@code i}.
     *
     * <p>The target array comes in two flavours:</p>
     * <ul>
     *   <li><b>flat</b> — {@code targets[s]} is the target of sample
     *       {@code s} and the network has a single output (the critic case);</li>
     *   <li><b>shaped</b> — {@code targets[s * outDim + i]} holds the target
     *       of output {@code i} of sample {@code s} (the actor case).</li>
     * </ul>
     */
    private static double targetAt(double[] targets, int s, int i, int n, int outDim) {
        if (targets == null || targets.length == 0) return 0.0;
        if (targets.length >= n * outDim) {
            return targets[s * outDim + i];
        }
        if (s < targets.length) {
            return targets[s];
        }
        return 0.0;
    }

    /**
     * Perform a real SGD step on a batch of data.
     *
     * <p>Mirrors PyTorch's {@code loss.backward(); optimizer.step()} for an
     * MSE loss: the gradient of the mean squared error is accumulated over
     * the <b>whole</b> batch, divided by the batch size, and only then
     * applied to the weights.</p>
     *
     * @param inputs  the batch inputs, one row per sample
     * @param targets the batch targets, one row per sample
     * @param lr      the learning rate
     */
    public void sgdStepBatch(double[][] inputs, double[] targets, double lr) {
        if (inputs == null || inputs.length == 0) return;
        int n = inputs.length;
        int outDim = layers.get(layers.size() - 1).outDim;

        // Accumulate the gradients of the whole batch.
        List<double[][]> gradW = new ArrayList<>();
        List<double[]> gradB = new ArrayList<>();
        for (Linear l : layers) {
            gradW.add(new double[l.outDim][l.inDim]);
            gradB.add(new double[l.outDim]);
        }

        // Per-layer forward caches for the current sample.
        List<double[]> inputsCache = new ArrayList<>();
        List<double[]> preActCache = new ArrayList<>();

        for (int s = 0; s < n; s++) {
            double[] cur = inputs[s];
            inputsCache.clear();
            preActCache.clear();
            for (int li = 0; li < layers.size(); li++) {
                inputsCache.add(cur);
                double[] pre = layers.get(li).forward(cur);
                preActCache.add(pre);
                cur = (li < layers.size() - 1) ? relu(pre) : pre;
            }

            // dLoss/dOutput = 2 * (output - target) / (n * outDim)
            //
            // The target array may be flat (one scalar per sample, as used by
            // the critic regression) or already shaped per output dimension.
            double[] dY = new double[outDim];
            for (int i = 0; i < outDim; i++) {
                double target = targetAt(targets, s, i, n, outDim);
                dY[i] = 2.0 * (cur[i] - target) / (n * (double) outDim);
            }

            for (int li = layers.size() - 1; li >= 0; li--) {
                double[] preAct = preActCache.get(li);
                if (li < layers.size() - 1) {
                    for (int i = 0; i < dY.length; i++) {
                        if (preAct[i] <= 0) dY[i] = 0;
                    }
                }
                dY = layers.get(li).accumulateGrad(inputsCache.get(li), dY, gradW.get(li), gradB.get(li));
            }
        }

        // Apply the averaged gradients.
        for (int li = 0; li < layers.size(); li++) {
            Linear l = layers.get(li);
            double[][] gW = gradW.get(li);
            double[] gB = gradB.get(li);
            for (int i = 0; i < l.outDim; i++) {
                for (int j = 0; j < l.inDim; j++) {
                    l.W[i][j] -= lr * gW[i][j];
                }
                l.b[i] -= lr * gB[i];
            }
        }
    }

    /**
     * Perform a policy-gradient step.
     *
     * <p>The caller supplies, for every state, the gradient of the objective
     * with respect to the <b>network output</b> ({@code dOut}). This method
     * propagates it through the network and applies the resulting weight
     * update, i.e. it is the exact analogue of
     * {@code loss.backward(); optimizer.step()} for a policy loss.</p>
     *
     * <p>For {@code TD3_BC} the objective is
     * {@code -Q(s, π(s)) + α·‖π(s) − a‖²}, whose gradient w.r.t. the actor
     * output is computed by {@code TD3_BC.updateActor} and passed here.</p>
     *
     * @param states the batch of states
     * @param dOut   for each state, the gradient of the loss w.r.t. the
     *               network output ({@code [actionDim]})
     * @param alpha  the learning rate
     */
    public void policyGradientStep(double[][] states, double[][] dOut, double alpha) {
        if (states == null || states.length == 0) return;
        int n = states.length;
        int outDim = layers.get(layers.size() - 1).outDim;

        List<double[][]> gradW = new ArrayList<>();
        List<double[]> gradB = new ArrayList<>();
        for (Linear l : layers) {
            gradW.add(new double[l.outDim][l.inDim]);
            gradB.add(new double[l.outDim]);
        }

        List<double[]> inputsCache = new ArrayList<>();
        List<double[]> preActCache = new ArrayList<>();

        for (int s = 0; s < n; s++) {
            double[] cur = states[s];
            inputsCache.clear();
            preActCache.clear();
            for (int li = 0; li < layers.size(); li++) {
                inputsCache.add(cur);
                double[] pre = layers.get(li).forward(cur);
                preActCache.add(pre);
                cur = (li < layers.size() - 1) ? relu(pre) : pre;
            }

            double[] dY = new double[outDim];
            for (int i = 0; i < outDim && i < dOut[s].length; i++) {
                dY[i] = dOut[s][i] / n;
            }

            for (int li = layers.size() - 1; li >= 0; li--) {
                double[] preAct = preActCache.get(li);
                if (li < layers.size() - 1) {
                    for (int i = 0; i < dY.length; i++) {
                        if (preAct[i] <= 0) dY[i] = 0;
                    }
                }
                dY = layers.get(li).accumulateGrad(inputsCache.get(li), dY, gradW.get(li), gradB.get(li));
            }
        }

        for (int li = 0; li < layers.size(); li++) {
            Linear l = layers.get(li);
            double[][] gW = gradW.get(li);
            double[] gB = gradB.get(li);
            for (int i = 0; i < l.outDim; i++) {
                for (int j = 0; j < l.inDim; j++) {
                    l.W[i][j] -= alpha * gW[i][j];
                }
                l.b[i] -= alpha * gB[i];
            }
        }
    }

    /**
     * Get network weights as a flat double array.
     *
     * <p>The layout is: for every layer, the weight matrix row by row
     * ({@code W[0][0..inDim-1]}, {@code W[1][0..inDim-1]}, …) followed by
     * the bias vector. {@link #setWeights(double[])} uses exactly the same
     * layout, so the two are inverse operations.</p>
     *
     * @return the flat weight vector
     */
    public double[] getWeights() {
        int count = 0;
        for (Linear layer : layers) {
            count += layer.outDim * layer.inDim + layer.b.length;
        }
        double[] weights = new double[count];
        int idx = 0;
        for (Linear layer : layers) {
            for (double[] row : layer.W) {
                for (double w : row) {
                    weights[idx++] = w;
                }
            }
            for (double b : layer.b) {
                weights[idx++] = b;
            }
        }
        return weights;
    }

    /**
     * Set network weights from a flat double array.
     *
     * <p>★ This used to be an empty stub ★ — it silently dropped the weights,
     * which broke {@code TD3_BC}'s Polyak target update. The layout is the
     * exact inverse of {@link #getWeights()}.</p>
     *
     * @param weights the flat weight vector
     * @throws IllegalArgumentException when the length does not match the
     *                                  network's parameter count
     */
    public void setWeights(double[] weights) {
        if (weights == null) {
            throw new IllegalArgumentException("weights must not be null");
        }
        int expected = 0;
        for (Linear layer : layers) {
            expected += layer.outDim * layer.inDim + layer.b.length;
        }
        if (weights.length != expected) {
            throw new IllegalArgumentException(
                    "weights length mismatch: expected " + expected + ", got " + weights.length);
        }
        int idx = 0;
        for (Linear layer : layers) {
            for (int i = 0; i < layer.outDim; i++) {
                for (int j = 0; j < layer.inDim; j++) {
                    layer.W[i][j] = weights[idx++];
                }
            }
            for (int i = 0; i < layer.b.length; i++) {
                layer.b[i] = weights[idx++];
            }
        }
    }

    /**
     * Copy the weights of {@code source} into this network.
     *
     * @param source the network to copy from
     */
    public void copyWeightsFrom(SimpleMlp source) {
        if (source == null) return;
        setWeights(source.getWeights());
    }

    /**
     * A Polyak (soft) update of this network's weights towards
     * {@code source}: {@code w ← τ·w_source + (1−τ)·w}.
     *
     * @param source the source network
     * @param tau    the interpolation coefficient in [0, 1]
     */
    public void softUpdateFrom(SimpleMlp source, double tau) {
        if (source == null) return;
        double[] src = source.getWeights();
        double[] tgt = getWeights();
        for (int i = 0; i < tgt.length; i++) {
            tgt[i] = tau * src[i] + (1.0 - tau) * tgt[i];
        }
        setWeights(tgt);
    }

    /** @return the number of scalar parameters of the network */
    public int parameterCount() {
        int count = 0;
        for (Linear layer : layers) {
            count += layer.outDim * layer.inDim + layer.b.length;
        }
        return count;
    }
}
