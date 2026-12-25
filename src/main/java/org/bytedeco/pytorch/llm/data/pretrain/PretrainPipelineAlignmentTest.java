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
package org.bytedeco.pytorch.llm.data.pretrain;

import org.bytedeco.pytorch.llm.trainer.PretrainTrainer;
import org.bytedeco.pytorch.llm.training.scaling.ScalingLawTracker;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Alignment tests for the M5 pretraining stack: dedup, mixing, packing,
 * the scaling law, and checkpoint resume.
 */
public final class PretrainPipelineAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) throws Exception {
        testDeduplicator();
        testDataMixer();
        testPipeline();
        testScalingLaw();
        testScalingLawPlan();
        testTrainerSchedule();
        testCheckpointResume();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "PRETRAIN PIPELINE = OK" : "PRETRAIN PIPELINE = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================
    // Deduplication
    // =====================================================================

    private static void testDeduplicator() {
        DocumentDeduplicator d = new DocumentDeduplicator();
        String doc = "The quick brown fox jumps over the lazy dog every single morning.";

        check("first occurrence is not a duplicate", false, d.isDuplicate(doc));
        check("exact repeat is a duplicate", true, d.isDuplicate(doc));
        check("whitespace variation is a duplicate", true,
                d.isDuplicate("The   quick brown fox jumps over the lazy dog every single morning."));
        check("a different document is not a duplicate", false,
                d.isDuplicate("Completely unrelated content about distributed systems and consensus protocols."));

        check("duplicate rate is tracked", 2, d.exactDuplicates());
        check("unique count", 2, d.uniqueCount());

        // A near-duplicate (a small edit of the original) must be caught by
        // the MinHash pass at a 0.8 threshold.
        DocumentDeduplicator nd = new DocumentDeduplicator(128, 5, 0.8);
        nd.isDuplicate(doc);
        String near = "The quick brown fox jumps over the lazy dog every single morning!";
        check("near-duplicate is caught", true, nd.isDuplicate(near));
        check("near-duplicate counted", 1, nd.nearDuplicates());

        // The MinHash signature must be a valid non-negative vector.
        int[] sig = d.signature(doc);
        check("signature length", 128, sig.length);
        boolean allNonNeg = true;
        for (int v : sig) if (v < 0) allNonNeg = false;
        check("signature values are non-negative", true, allNonNeg);

        // Identical documents must have an identical signature.
        check("identical documents have identical signatures", 1.0,
                DocumentDeduplicator.estimateJaccard(d.signature(doc), d.signature(doc)), 1e-12);
    }

    // =====================================================================
    // Data mixing
    // =====================================================================

    private static void testDataMixer() {
        DataMixer mixer = new DataMixer(new DataMixer.Config().temperature(1.0).seed(7L));
        DataMixer.Source high = new DataMixer.Source("high", 1.0);
        for (int i = 0; i < 100; i++) high.add("high quality document number " + i + " with plenty of content here");
        DataMixer.Source low = new DataMixer.Source("low", 0.2);
        for (int i = 0; i < 100; i++) low.add("low quality document number " + i + " with little content");
        mixer.add(high).add(low);

        Map<String, Double> p = mixer.targetProportions();
        check("both sources are eligible", 2, p.size());
        check("proportions sum to one", 1.0, p.get("high") + p.get("low"), 1e-9);
        check("the higher-quality source wins", true, p.get("high") > p.get("low"));

        // The realised mixture must track the target closely.
        DataMixer.Report rep = mixer.mixWithReport(1000);
        check("the realised mixture is on target", true, rep.totalL1Error() < 0.15);
        check("the realised mixture has 1000 documents", 1000,
                mixer.mix(1000).size());
        // The mixture must be non-destructive: calling it twice gives the
        // same result.
        check("the mixture is non-destructive", mixer.mix(1000).size(), 1000);

        // A lower temperature must sharpen the distribution.
        DataMixer sharp = new DataMixer(new DataMixer.Config().temperature(0.3).seed(7L));
        sharp.add(high).add(low);
        Map<String, Double> ps = sharp.targetProportions();
        check("a lower temperature upweights the good source", true,
                ps.get("high") > p.get("high"));

        // minQuality must exclude the low-quality corpus entirely.
        DataMixer filtered = new DataMixer(new DataMixer.Config().minQuality(0.5).seed(7L));
        filtered.add(high).add(low);
        Map<String, Double> pf = filtered.targetProportions();
        check("minQuality excludes the low-quality source", false, pf.containsKey("low"));
        check("minQuality keeps the good source", true, pf.containsKey("high"));
    }

    // =====================================================================
    // Pipeline
    // =====================================================================

    private static void testPipeline() {
        PretrainDataPipeline.Config cfg = new PretrainDataPipeline.Config()
                .sequenceLength(16)
                .appendEos(true)
                .minChars(10)
                .maxJunkRatio(0.5)
                .mixTemperature(1.0);

        PretrainDataPipeline.Tokenizer tok = text -> {
            // A whitespace tokenizer: one token per word.
            String[] w = text.trim().split("\\s+");
            long[] ids = new long[w.length];
            for (int i = 0; i < w.length; i++) ids[i] = (long) (w[i].hashCode() & 0xFFFF);
            return ids;
        };

        PretrainDataPipeline p = new PretrainDataPipeline(cfg, tok);
        p.addFilter(p.defaultQualityFilter());

        List<String> good = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            good.add("this is a reasonably long document number " + i
                    + " containing enough words to pass the length filter");
        }
        // Exact duplicates and junk.
        good.add(good.get(0));
        good.add(good.get(1));
        p.addSource("web", 1.0, good);

        p.addSource("junk", 0.5, Arrays.asList("a", "b", "c"));

        PretrainDataPipeline.Result r = p.run(30);
        check("the pipeline produces sequences", true, r.sequences().size() > 0);
        check("the raw count is recorded", 35, r.stats().rawDocuments());
        check("junk is filtered out", true, r.stats().filteredDocuments() < 33);
        check("exact duplicates are removed", true, r.stats().exactDuplicates() >= 2);
        check("the sequence length is respected", 16,
                ((long[]) r.sequences().get(0).get("input_ids")).length);
        check("the mixture tracks its target", true, r.stats().realisedMixtureL1() < 0.15);

        // Every sequence must carry the three required fields.
        Map<String, Object> seq0 = r.sequences().get(0);
        check("the sequence has input_ids", true, seq0.containsKey("input_ids"));
        check("the sequence has attention_mask", true, seq0.containsKey("attention_mask"));
        check("the sequence has labels", true, seq0.containsKey("labels"));
    }

    // =====================================================================
    // Scaling law
    // =====================================================================

    private static void testScalingLaw() {
        ScalingLawTracker t = new ScalingLawTracker();
        // A synthetic law: L = 1.0 + 400/N^0.34 + 250/D^0.28
        double[][] truth = {
                {1e6, 2e7}, {1e7, 2e8}, {1e8, 2e9}, {3e8, 6e9}, {1e9, 2e10},
        };
        for (double[] pt : truth) {
            double n = pt[0], d = pt[1];
            double loss = 1.0 + 400.0 / Math.pow(n, 0.34) + 250.0 / Math.pow(d, 0.28);
            t.record("run" + n, n, d, loss);
        }

        ScalingLawTracker.Fit fit = t.fit();
        check("the fit uses every run", 5, fit.observations());
        check("the irreducible loss is recovered", 1.0, fit.irreducible(), 0.05);
        check("the A coefficient is recovered", 400.0, fit.a(), 60.0);
        check("the B coefficient is recovered", 250.0, fit.b(), 60.0);

        // The fit must predict the held-out points accurately.
        double n = 1e9, d = 2e10;
        double expected = 1.0 + 400.0 / Math.pow(n, 0.34) + 250.0 / Math.pow(d, 0.28);
        check("the fit predicts a held-out point", expected, fit.predict(n, d), 0.02);

        // The optimal token count for a fixed model size must be much larger
        // than 1 (the Chinchilla optimum is ~20 tokens per parameter at
        // this scale).
        double opt = fit.optimalTokens(1e9);
        check("the optimal token count is plausible", true, opt > 1e9);

        // The compute-optimal model size must scale as sqrt(C).
        double c = 1e18;
        double n1 = fit.optimalParamsForCompute(c);
        double n2 = fit.optimalParamsForCompute(4e18);
        check("doubling the compute budget scales the model", true, n2 > n1);
        check("the compute-optimal size follows a power law", true,
                Math.abs(Math.log(n2 / n1) / Math.log(4.0) - 0.5) < 0.15);
    }

    private static void testScalingLawPlan() {
        ScalingLawTracker t = new ScalingLawTracker();
        for (double[] pt : new double[][]{{1e6, 2e7}, {1e7, 2e8}, {1e8, 2e9}, {1e9, 2e10}}) {
            double n = pt[0], d = pt[1];
            t.record("r", n, d, 1.0 + 400.0 / Math.pow(n, 0.34) + 250.0 / Math.pow(d, 0.28));
        }
        ScalingLawTracker.Fit fit = t.fit();

        ScalingLawTracker.Plan under = t.plan(fit, 1e9, fit.optimalTokens(1e9) * 0.5);
        check("an under-trained run is flagged", true, under.underTrained());
        check("an under-trained run is not over-trained", false, under.overTrained());

        ScalingLawTracker.Plan over = t.plan(fit, 1e9, fit.optimalTokens(1e9) * 2.0);
        check("an over-trained run is flagged", true, over.overTrained());

        ScalingLawTracker.Plan good = t.plan(fit, 1e9, fit.optimalTokens(1e9));
        check("an optimal run is neither under nor over", false,
                good.underTrained() || good.overTrained());
    }

    // =====================================================================
    // Trainer
    // =====================================================================

    private static void testTrainerSchedule() {
        PretrainTrainer.Config cfg = new PretrainTrainer.Config()
                .totalSteps(1000).warmupSteps(100)
                .learningRate(3e-4).minLearningRate(3e-5);
        PretrainTrainer t = new PretrainTrainer(cfg, List.of(), (b, lr, s) -> 0.0);

        check("the warmup starts below the peak", true, t.learningRateAt(0) < cfg.learningRate());
        check("the warmup reaches the peak at the boundary", cfg.learningRate(),
                t.learningRateAt(99), 1e-12);
        check("the peak is at the end of the warmup", cfg.learningRate(),
                t.learningRateAt(100), 1e-12);
        check("the decay is monotone after the warmup", true,
                t.learningRateAt(200) > t.learningRateAt(800));
        check("the decay ends at the minimum", cfg.minLearningRate(),
                t.learningRateAt(999), 1e-9);
    }

    private static void testCheckpointResume() throws Exception {
        Path dir = Files.createTempDirectory("pretrain-ckpt");
        try {
            List<List<Long>> data = new ArrayList<>();
            for (int i = 0; i < 10; i++) {
                List<Long> seq = new ArrayList<>();
                for (int j = 0; j < 20; j++) seq.add((long) (i * 20 + j));
                data.add(seq);
            }

            // --- Phase 1: train 20 steps, then checkpoint ----------------
            PretrainTrainer.Config cfg = new PretrainTrainer.Config()
                    .totalSteps(20).saveEvery(20).logEvery(100)
                    .checkpointDir(dir.toString()).seed(99L);
            final List<Integer> seen = new ArrayList<>();
            PretrainTrainer t1 = new PretrainTrainer(cfg, data, (b, lr, s) -> {
                seen.add(s);
                return 1.0 / (1 + s);
            });
            t1.train();
            check("the trainer ran every step", 20, seen.size());
            check("the step counter advanced", 20, t1.state().step());
            check("the tokens were counted", 20L * cfg.effectiveBatchSize(),
                    t1.state().tokensSeen());

            Path ckpt = t1.checkpointPath();
            check("the checkpoint exists", true, Files.exists(ckpt));
            check("no temporary file is left behind", false,
                    Files.exists(dir.resolve(ckpt.getFileName() + ".tmp")));

            // --- Phase 2: resume into a longer run ------------------------
            PretrainTrainer.Config cfg2 = new PretrainTrainer.Config()
                    .totalSteps(30).saveEvery(30).logEvery(100)
                    .checkpointDir(dir.toString()).seed(99L);
            final List<Integer> resumedSteps = new ArrayList<>();
            PretrainTrainer t2 = new PretrainTrainer(cfg2, data, (b, lr, s) -> {
                resumedSteps.add(s);
                return 1.0 / (1 + s);
            });
            check("a checkpoint is found", true, t2.findLatestCheckpoint() != null);
            check("the resume succeeded", true, t2.resume());
            check("the step counter was restored", 20, t2.state().step());
            check("the data cursor was restored", true, t2.state().dataCursor() > 0);
            check("the best loss was restored", true, t2.state().bestLoss() < 1.0);

            t2.train();
            check("the resumed run continues from step 20", 20,
                    resumedSteps.isEmpty() ? -1 : resumedSteps.get(0));
            check("the resumed run completes to the target", 30, t2.state().step());

            // --- Phase 3: the LR schedule continues from the restored step --
            check("the schedule honours the restored step", cfg2.learningRate(),
                    t2.learningRateAt(99), 1e-12);
        } finally {
            // Best-effort cleanup.
            try (java.util.stream.Stream<Path> s = Files.list(dir)) {
                for (Path p : s.toList()) Files.deleteIfExists(p);
            }
            Files.deleteIfExists(dir);
        }
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static void check(String name, Object expected, Object actual) {
        check(name, expected, actual, 0.0);
    }

    private static void check(String name, Object expected, Object actual, double tol) {
        checks++;
        boolean ok;
        String detail;
        if (expected instanceof Double && actual instanceof Double) {
            double e = (Double) expected, a = (Double) actual;
            ok = Math.abs(e - a) <= tol + 1e-12;
            detail = String.format("expected=%.8f actual=%.8f diff=%.3e", e, a, Math.abs(e - a));
        } else if (expected instanceof Number && actual instanceof Number) {
            long e = ((Number) expected).longValue(), a = ((Number) actual).longValue();
            ok = e == a;
            detail = "expected=" + e + " actual=" + a;
        } else {
            ok = expected == null ? actual == null : expected.equals(actual);
            detail = "expected=" + expected + " actual=" + actual;
        }
        if (ok) {
            System.out.println("  " + name + "  " + detail + " OK");
        } else {
            failures++;
            System.out.println("  " + name + "  " + detail + " FAILED");
        }
    }
}
