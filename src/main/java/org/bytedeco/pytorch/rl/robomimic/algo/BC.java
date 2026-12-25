/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Pure-Java port of robomimic.algo.bc.BC.
 *
 * Trains a tiny MLP actor via Behaviour Cloning over a fixed dataset.
 * The actor is implemented in pure Java (random init + manual
 * gradient descent). For production use, swap in a PyTorch Module
 * from the robomimic.models package.
 */
package org.bytedeco.pytorch.rl.robomimic.algo;

import java.util.HashMap;
import java.util.Map;

import org.bytedeco.pytorch.rl.robomimic.config.BCConfig;
import org.bytedeco.pytorch.rl.robomimic.data.SequenceDataset;
import org.bytedeco.pytorch.rl.robomimic.models.normalizer.Normalizer;
import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;

/**
 * Pure-Java port of robomimic.algo.bc.BC. Provides a high-level
 * training loop and inference method. The actor is a {@link SimpleMlp}
 * for portability and ease of testing.
 */
public class BC {

    private final BCConfig config;
    private final Normalizer obsNormalizer;
    private final int obsDim;
    private final int actionDim;
    private final SimpleMlp actor;
    private int step = 0;
    private double lr;

    public BC(BCConfig config, Normalizer obsNormalizer,
              int obsDim, int actionDim) {
        this.config = config;
        this.obsNormalizer = obsNormalizer;
        this.obsDim = obsDim;
        this.actionDim = actionDim;
        this.lr = config.optim_lr;
        int[] arch = (config.network_arch != null && config.network_arch.length > 0)
            ? config.network_arch : new int[]{64, 64};
        this.actor = new SimpleMlp(obsDim, arch, actionDim,
                                   /*seed*/ config.seed);
    }

    /** Train on a single batch (B, T, ...). Returns loss metrics. */
    public Map<String, Double> trainOnBatch(SequenceDataset.Batch batch) {
        double totalLoss = 0.0;
        int count = 0;
        for (int bi = 0; bi < batch.actions.length; bi++) {
            for (int ti = 0; ti < batch.actions[bi].length; ti++) {
                double[] obs = batch.obs[bi][ti];
                if (obsNormalizer != null && obsNormalizer.has("obs"))
                    obs = obsNormalizer.normalize("obs", obs);
                double[] target = batch.actions[bi][ti];
                double[] pred = actor.forward(obs);
                double[] grad = new double[actionDim];
                for (int i = 0; i < actionDim; i++) {
                    double diff = pred[i] - target[i];
                    totalLoss += diff * diff;
                    grad[i] = 2.0 * diff;
                    count++;
                }
                actor.sgdStep(obs, grad, lr);
                step++;
            }
        }
        double mse = totalLoss / Math.max(1, count);
        Map<String, Double> out = new HashMap<>();
        out.put("bc_loss", mse);
        return out;
    }

    public double[] predict(double[] obs) {
        if (obsNormalizer != null && obsNormalizer.has("obs"))
            obs = obsNormalizer.normalize("obs", obs);
        return actor.forward(obs);
    }

    public void onEpochEnd(int epoch) {
        if ("linear_decay".equals(config.lr_schedule)) {
            double frac = 1.0 - (epoch + 1) / (double) config.n_epochs;
            lr = config.optim_lr * Math.max(0.0, frac);
        }
    }

    public void onTrainEnd() {}

    public int getStep() { return step; }
    public SimpleMlp getActor() { return actor; }
}