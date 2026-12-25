/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Simple BC training example that synthesizes a tiny dataset and
 * trains the actor to imitate a linear policy.
 */
package org.bytedeco.pytorch.rl.robomimic.examples;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.bytedeco.pytorch.rl.robomimic.algo.BC;
import org.bytedeco.pytorch.rl.robomimic.config.BCConfig;
import org.bytedeco.pytorch.rl.robomimic.data.SequenceDataset;
import org.bytedeco.pytorch.rl.robomimic.models.normalizer.Normalizer;

/**
 * BC training example. Builds a small synthetic dataset that maps
 * observation -> action via a fixed linear function and shows that
 * the BC actor converges to a small MSE.
 */
public final class RobomimicExample01BCBasic {

    public static void main(String[] args) {
        int obsDim = 8;
        int actionDim = 4;
        Random rng = new Random(42);

        // Synthesize 20 episodes of length 20.
        List<SequenceDataset.Episode> episodes = new ArrayList<>();
        for (int e = 0; e < 20; e++) {
            SequenceDataset.Episode ep = new SequenceDataset.Episode(new ArrayList<>());
            for (int t = 0; t < 20; t++) {
                double[] obs = new double[obsDim];
                for (int i = 0; i < obsDim; i++) obs[i] = rng.nextGaussian();
                double[] action = new double[actionDim];
                for (int i = 0; i < actionDim; i++) action[i] = obs[i % obsDim] * 0.5;
                ep.add(new SequenceDataset.Step(obs, action, 0.0, t == 19));
            }
            episodes.add(ep);
        }

        Normalizer normalizer = new Normalizer();
        // Pre-fill the normalizer with episode statistics.
        for (SequenceDataset.Episode ep : episodes)
            for (int t = 0; t < ep.steps(); t++)
                normalizer.record("obs", ep.step(t).obs);

        BCConfig config = new BCConfig();
        config.obs_keys = new String[]{"obs"};
        config.action_keys = new String[]{"action"};
        config.n_epochs = 30;
        config.batch_size = 4;

        SequenceDataset dataset = new SequenceDataset(episodes, 10, 4, 42L);
        BC algo = new BC(config, normalizer, obsDim, actionDim);

        for (int epoch = 0; epoch < config.n_epochs; epoch++) {
            dataset.reshuffle();
            double totalLoss = 0.0;
            int batches = 0;
            while (dataset.hasNext()) {
                SequenceDataset.Batch b = dataset.next();
                totalLoss += algo.trainOnBatch(b).get("bc_loss");
                batches++;
            }
            algo.onEpochEnd(epoch);
            System.out.printf("Epoch %2d  bc_loss=%.4f%n", epoch, totalLoss / Math.max(1, batches));
        }
        algo.onTrainEnd();

        // Eval MSE on training data.
        double mseSum = 0; int cnt = 0;
        for (SequenceDataset.Episode ep : episodes)
            for (int t = 0; t < ep.steps(); t++) {
                double[] obs = ep.step(t).obs;
                double[] a   = ep.step(t).action;
                double[] p   = algo.predict(obs);
                for (int i = 0; i < actionDim; i++) {
                    double d = p[i] - a[i]; mseSum += d * d; cnt++;
                }
            }
        System.out.printf("Final MSE: %.4f%n", mseSum / cnt);
    }
}