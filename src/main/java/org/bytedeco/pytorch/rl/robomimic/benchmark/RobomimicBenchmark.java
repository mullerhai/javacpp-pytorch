/*
 * Copyright (C) 2024 torchMuller Project
 *
 * Micro-benchmark suite for the robomimic Java port.
 */
package org.bytedeco.pytorch.rl.robomimic.benchmark;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.bytedeco.pytorch.rl.robomimic.models.simple.SimpleMlp;
import org.bytedeco.pytorch.rl.robomimic.algo.BC;
import org.bytedeco.pytorch.rl.robomimic.config.BCConfig;
import org.bytedeco.pytorch.rl.robomimic.data.SequenceDataset;
import org.bytedeco.pytorch.rl.robomimic.models.normalizer.Normalizer;

/**
 * Micro-benchmarks for the robomimic Java port. Reports timing for
 * synthetic BC training &amp; inference.
 */
public final class RobomimicBenchmark {

    private RobomimicBenchmark() {}

    public static void main(String[] args) {
        benchmarkNormalizer();
        benchmarkSimpleMlpForward();
        benchmarkBCTraining();
    }

    public static void benchmarkNormalizer() {
        Normalizer n = new Normalizer();
        Random r = new Random(0);
        for (int i = 0; i < 10_000; i++) {
            double[] v = new double[] { r.nextGaussian(), r.nextGaussian() };
            n.record("obs", v);
        }
        double[] test = { 1.0, 2.0 };
        long t0 = System.nanoTime();
        for (int i = 0; i < 100_000; i++) n.normalize("obs", test);
        long elapsed = System.nanoTime() - t0;
        System.out.printf("Normalizer.normalize: %d ns/call%n",
            elapsed / 100_000);
    }

    public static void benchmarkSimpleMlpForward() {
        SimpleMlp mlp
            = new SimpleMlp(
                64, new int[]{128, 128}, 16, 0L);
        Random r = new Random(0);
        double[] x = new double[64];
        for (int i = 0; i < 64; i++) x[i] = r.nextGaussian();

        for (int i = 0; i < 50; i++) mlp.forward(x);
        long t0 = System.nanoTime();
        int N = 10_000;
        for (int i = 0; i < N; i++) mlp.forward(x);
        long elapsed = System.nanoTime() - t0;
        System.out.printf("SimpleMlp.forward: %.0f us/call%n",
            elapsed / 1000.0 / N);
    }

    public static void benchmarkBCTraining() {
        int obsDim = 16, actionDim = 8;
        Random r = new Random(0);
        List<SequenceDataset.Episode> eps = new ArrayList<>();
        for (int e = 0; e < 50; e++) {
            SequenceDataset.Episode ep = new SequenceDataset.Episode(new ArrayList<>());
            for (int t = 0; t < 20; t++) {
                double[] obs = new double[obsDim];
                for (int i = 0; i < obsDim; i++) obs[i] = r.nextGaussian();
                double[] act = new double[actionDim];
                for (int i = 0; i < actionDim; i++) act[i] = r.nextGaussian();
                ep.add(new SequenceDataset.Step(obs, act, 0.0, t == 19));
            }
            eps.add(ep);
        }
        Normalizer n = new Normalizer();
        for (SequenceDataset.Episode ep : eps)
            for (int t = 0; t < ep.steps(); t++) n.record("obs", ep.step(t).obs);

        BCConfig cfg = new BCConfig();
        cfg.obs_keys = new String[]{"obs"};
        cfg.action_keys = new String[]{"action"};
        cfg.network_arch = new int[]{64, 64};

        SequenceDataset ds = new SequenceDataset(eps, 10, 4, 0L);
        BC algo = new BC(cfg, n, obsDim, actionDim);

        // Warmup
        for (int i = 0; i < 5; i++) {
            ds.reshuffle();
            while (ds.hasNext()) algo.trainOnBatch(ds.next());
        }
        long t0 = System.nanoTime();
        int epochs = 20;
        for (int i = 0; i < epochs; i++) {
            ds.reshuffle();
            while (ds.hasNext()) algo.trainOnBatch(ds.next());
        }
        double elapsedMs = (System.nanoTime() - t0) / 1e6;
        System.out.printf("BC training: %d epochs in %.2f ms (%.2f ms/epoch)%n",
            epochs, elapsedMs, elapsedMs / epochs);
    }
}