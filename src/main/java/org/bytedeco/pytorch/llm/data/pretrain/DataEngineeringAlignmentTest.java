/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License").
 */
package org.bytedeco.pytorch.llm.data.pretrain;

import org.bytedeco.pytorch.llm.training.scaling.ChinchillaScaling;
import org.bytedeco.pytorch.llm.training.scaling.ComputeOptimalRatio;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Alignment tests for the M7 data-engineering and scaling-law components.
 *
 * <p>Deterministic, model-free tests: the packing / curriculum / cache /
 * shard logic and the scaling-law derivations are checked against
 * hand-computed expectations.</p>
 */
public final class DataEngineeringAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) throws Exception {
        testPackerBasics();
        testPackerBfdTraceability();
        testPackerPositionReset();
        testPackerLabels();
        testPackerIsolationModes();
        testPackerToRows();
        testCurriculumBucketize();
        testCurriculumWeights();
        testCurriculumSelect();
        testCurriculumAdaptiveFrontier();
        testCurriculumEpochReport();
        testTokenizeCacheMemory();
        testTokenizeCachePersistent();
        testTokenizeCacheInvalidation();
        testShardWriterRoundTrip();
        testShardWriterSharding();
        testChinchillaFit();
        testChinchillaGuard();
        testComputeOptimalRatio();

        System.out.println();
        System.out.println(checks + " checks, " + failures + " failures");
        System.out.println(failures == 0 ? "DATA ENGINEERING = OK" : "DATA ENGINEERING = FAILED");
        if (failures != 0) System.exit(1);
    }

    // =====================================================================
    // DataPacker
    // =====================================================================

    private static void testPackerBasics() {
        // The first_fit strategy preserves the document order, which makes
        // the expectations easy to read. The BFD strategy reorders (that
        // is its purpose) — the traceability is checked separately.
        DataPacker packer = new DataPacker(new DataPacker.Config()
                .sequenceLength(16).padTokenId(0).eosTokenId(2)
                .strategy("first_fit")
                .isolation(DataPacker.Isolation.BOTH));
        List<long[]> docs = Arrays.asList(
                new long[]{10, 11, 12, 13},
                new long[]{20, 21},
                new long[]{30, 31, 32});
        List<DataPacker.PackedSequence> out = packer.pack(docs);
        check("packer: one window", 1, out.size());
        DataPacker.PackedSequence s = out.get(0);
        check("packer: three documents", 3, s.documentCount());
        check("packer: valid length", 9, s.validLength());
        check("packer: window length", 16, s.inputIds().length);
        // The tokens are in the order of the documents.
        check("packer: first token", 10L, s.inputIds()[0]);
        check("packer: doc2 first token", 20L, s.inputIds()[4]);
        check("packer: doc3 first token", 30L, s.inputIds()[6]);
        // The padding is the pad token, and the mask is 0 there.
        check("packer: padding token", 0L, s.inputIds()[9]);
        check("packer: padding mask", 0L, s.attentionMask()[9]);
        check("packer: valid mask", 1L, s.attentionMask()[8]);
        // The cu_seqlens are the cumulative document ends.
        check("packer: cu_seqlens[0]", 0, s.cuSeqlens()[0]);
        check("packer: cu_seqlens[1]", 4, s.cuSeqlens()[1]);
        check("packer: cu_seqlens[2]", 6, s.cuSeqlens()[2]);
        check("packer: cu_seqlens[3]", 9, s.cuSeqlens()[3]);
        // The source indices map the segments back to the documents.
        check("packer: the source indices", 0, s.sourceDocumentIndices()[0]);
        check("packer: the source indices 2", 2, s.sourceDocumentIndices()[2]);
    }

    private static void testPackerBfdTraceability() {
        // The BFD strategy sorts the documents by decreasing length, so
        // the order inside the window differs from the input order — but
        // the source indices restore the traceability.
        DataPacker packer = new DataPacker(new DataPacker.Config()
                .sequenceLength(16).strategy("bfd")
                .isolation(DataPacker.Isolation.BOTH));
        List<long[]> docs = Arrays.asList(
                new long[]{10, 11},          // 2 tokens
                new long[]{20, 21, 22, 23},  // 4 tokens
                new long[]{30, 31, 32});     // 3 tokens
        DataPacker.PackedSequence s = packer.pack(docs).get(0);
        check("packer: three documents", 3, s.documentCount());
        // The longest document comes first under BFD.
        check("packer: BFD puts the longest first", 1, s.sourceDocumentIndices()[0]);
        check("packer: BFD first token", 20L, s.inputIds()[0]);
        // Every source document appears exactly once.
        boolean[] seen = new boolean[3];
        for (int idx : s.sourceDocumentIndices()) seen[idx] = true;
        check("packer: every document is packed", true, seen[0] && seen[1] && seen[2]);
        // The total token count is preserved.
        check("packer: the token count", 9, s.validLength());
    }

    private static void testPackerPositionReset() {
        DataPacker packer = new DataPacker(new DataPacker.Config()
                .sequenceLength(16).strategy("first_fit")
                .isolation(DataPacker.Isolation.BOTH));
        List<long[]> docs = Arrays.asList(
                new long[]{10, 11, 12, 13},
                new long[]{20, 21},
                new long[]{30, 31, 32});
        DataPacker.PackedSequence s = packer.pack(docs).get(0);
        // The position ids restart at 0 at each document boundary.
        check("packer: doc1 position[0]", 0L, s.positionIds()[0]);
        check("packer: doc1 position[3]", 3L, s.positionIds()[3]);
        check("packer: doc2 positions reset", 0L, s.positionIds()[4]);
        check("packer: doc2 position[1]", 1L, s.positionIds()[5]);
        check("packer: doc3 positions reset", 0L, s.positionIds()[6]);
        check("packer: doc3 position[2]", 2L, s.positionIds()[8]);
        // The document ids are 0, 0, 0, 0, 1, 1, 2, 2, 2.
        check("packer: doc id of token 4", 1L, s.documentIds()[4]);
        check("packer: doc id of token 6", 2L, s.documentIds()[6]);
        check("packer: padding doc id", -1L, s.documentIds()[9]);
    }

    private static void testPackerLabels() {
        DataPacker packer = new DataPacker(new DataPacker.Config()
                .sequenceLength(16).strategy("first_fit")
                .isolation(DataPacker.Isolation.BOTH));
        List<long[]> docs = Arrays.asList(
                new long[]{10, 11, 12, 13},
                new long[]{20, 21},
                new long[]{30, 31, 32});
        DataPacker.PackedSequence s = packer.pack(docs).get(0);
        // The label of a token is the next token, shifted by one.
        check("packer: label[0]", 11L, s.labels()[0]);
        check("packer: label[2]", 13L, s.labels()[2]);
        // The last token of a document has NO label: its target would be
        // the first token of the next document — a cross-document target.
        check("packer: label[3] is masked", -100L, s.labels()[3]);
        check("packer: label[5] is masked", -100L, s.labels()[5]);
        check("packer: label[8] is masked", -100L, s.labels()[8]);
        // The padding is masked.
        check("packer: label[9] is masked", -100L, s.labels()[9]);
    }

    private static void testPackerIsolationModes() {
        // With no isolation, the position ids count continuously.
        DataPacker none = new DataPacker(new DataPacker.Config()
                .sequenceLength(16).strategy("first_fit")
                .isolation(DataPacker.Isolation.NONE));
        List<long[]> docs = Arrays.asList(new long[]{10, 11, 12, 13}, new long[]{20, 21});
        DataPacker.PackedSequence s = none.pack(docs).get(0);
        check("packer: NONE keeps the continuous positions", 4L, s.positionIds()[4]);
        check("packer: NONE keeps the continuous positions 2", 5L, s.positionIds()[5]);

        // With the mask-only isolation, the positions are continuous but
        // the document ids are still computed.
        DataPacker maskOnly = new DataPacker(new DataPacker.Config()
                .sequenceLength(16).strategy("first_fit")
                .isolation(DataPacker.Isolation.BLOCK_MASK));
        DataPacker.PackedSequence s2 = maskOnly.pack(docs).get(0);
        check("packer: BLOCK_MASK keeps the continuous positions", 4L, s2.positionIds()[4]);
        check("packer: BLOCK_MASK still computes the doc ids", 1L, s2.documentIds()[4]);
    }

    private static void testPackerToRows() {
        DataPacker packer = new DataPacker(new DataPacker.Config().sequenceLength(16));
        List<long[]> docs = Arrays.asList(new long[]{10, 11}, new long[]{20, 21});
        List<java.util.Map<String, Object>> rows = packer.toRows(packer.pack(docs));
        check("packer: one row", 1, rows.size());
        java.util.Map<String, Object> r = rows.get(0);
        check("packer: the row has input_ids", true, r.containsKey("input_ids"));
        check("packer: the row has attention_mask", true, r.containsKey("attention_mask"));
        check("packer: the row has labels", true, r.containsKey("labels"));
        check("packer: the row has position_ids", true, r.containsKey("position_ids"));
    }

    // =====================================================================
    // CurriculumScheduler
    // =====================================================================

    private static void testCurriculumBucketize() {
        CurriculumScheduler cs = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4).seed(7));
        double[] d = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        List<CurriculumScheduler.Bucket> buckets = cs.bucketize(d);
        check("curriculum: four buckets", 4, buckets.size());
        int total = 0;
        for (CurriculumScheduler.Bucket b : buckets) total += b.size();
        check("curriculum: every example is bucketed", 8, total);
        // The buckets are ordered by difficulty.
        check("curriculum: bucket 0 is the easiest", true,
                buckets.get(0).upperBound() <= buckets.get(1).lowerBound() + 1e-9);
        check("curriculum: bucket 3 is the hardest", true,
                buckets.get(2).upperBound() <= buckets.get(3).upperBound());
    }

    private static void testCurriculumWeights() {
        CurriculumScheduler cs = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4).seed(7));
        // At the very start, the warmup stage dominates: only the easiest
        // half of the buckets have a non-zero weight.
        double[] w0 = cs.weightsAt(0.0);
        check("curriculum: warmup weights the easy buckets", 1.0, w0[0]);
        check("curriculum: warmup zeroes the hard buckets", 0.0, w0[3]);
        // At the end, the hard stage dominates.
        double[] w1 = cs.weightsAt(1.0);
        check("curriculum: hard weights the hard bucket", 1.0, w1[3]);
        check("curriculum: hard down-weights the easy bucket", 0.3, w1[0]);
        // In the middle of the main stage, every bucket is weighted.
        double[] wm = cs.weightsAt(0.5);
        check("curriculum: main weights every bucket", 1.0, wm[2]);
    }

    private static void testCurriculumSelect() {
        CurriculumScheduler cs = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4).seed(11));
        double[] d = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        List<CurriculumScheduler.Bucket> buckets = cs.bucketize(d);
        int[] idx = cs.select(buckets, 0.0, 200);
        check("curriculum: the selection size", 200, idx.length);
        // At progress 0, only the easiest buckets are reachable.
        int maxIdx = 0;
        for (int i : idx) maxIdx = Math.max(maxIdx, i);
        check("curriculum: the warmup selection stays in the easy half", true, maxIdx <= 3);

        // At progress 1, the hard buckets are reachable.
        CurriculumScheduler cs2 = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4).seed(11));
        int[] idx2 = cs2.select(buckets, 1.0, 400);
        int maxIdx2 = 0;
        for (int i : idx2) maxIdx2 = Math.max(maxIdx2, i);
        check("curriculum: the hard selection reaches the hard examples", true, maxIdx2 >= 6);
    }

    private static void testCurriculumAdaptiveFrontier() {
        CurriculumScheduler cs = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4)
                        .mode(CurriculumScheduler.Mode.ADAPTIVE)
                        .frontierStep(0.25).plateauTolerance(1e-3)
                        .plateauPatience(2).seed(3));
        check("curriculum: the frontier starts at 0", 0.0, cs.frontier());
        // A decreasing loss advances the frontier.
        cs.updateFrontier(2.0);
        check("curriculum: the frontier advances on progress", 0.0, cs.frontier());
        cs.updateFrontier(1.0);
        check("curriculum: the frontier advances once the baseline is known",
                0.25, cs.frontier());
        // A plateau: the first stalled epoch does not move the frontier.
        cs.updateFrontier(1.0);
        check("curriculum: the frontier holds during a plateau", 0.25, cs.frontier());
        // The second stalled epoch triggers the retreat.
        cs.updateFrontier(1.0);
        check("curriculum: the frontier retreats after the patience", 0.0, cs.frontier());
    }

    private static void testCurriculumEpochReport() {
        CurriculumScheduler cs = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4).seed(5));
        double[] d = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        List<CurriculumScheduler.Bucket> buckets = cs.bucketize(d);
        CurriculumScheduler.EpochReport r = cs.epoch(buckets, d, 0.0, 100);
        check("curriculum: the epoch selected", 100, r.selected());
        check("curriculum: the bucket fractions sum to 1", 1.0, sum(r.bucketFractions()));
        // The warmup epoch's mean difficulty is lower than the hard epoch's.
        CurriculumScheduler cs2 = new CurriculumScheduler(
                new CurriculumScheduler.Config().numBuckets(4).seed(5));
        CurriculumScheduler.EpochReport r2 = cs2.epoch(buckets, d, 1.0, 100);
        check("curriculum: the hard epoch has a higher mean difficulty", true,
                r2.meanDifficulty() > r.meanDifficulty());
    }

    private static double sum(double[] a) {
        double s = 0;
        for (double x : a) s += x;
        return s;
    }

    // =====================================================================
    // TokenizeCache
    // =====================================================================

    private static void testTokenizeCacheMemory() {
        TokenizeCache cache = TokenizeCache.inMemory(100);
        check("cache: a miss", null, cache.get("hello", 128));
        cache.put("hello", 128, new long[]{1, 2, 3});
        check("cache: a hit", 3L, (long) cache.get("hello", 128).length);
        check("cache: the value", 2L, cache.get("hello", 128)[1]);
        check("cache: contains", true, cache.contains("hello", 128));
        // The statistics: one miss (the first get) and two hits (the two
        // successful gets); `contains` does not count as a lookup.
        check("cache: the miss count", 1L, cache.stats().misses());
        check("cache: the hit count", 2L, cache.stats().hits());
    }

    private static void testTokenizeCachePersistent() throws IOException {
        Path dir = Files.createTempDirectory("tokcache");
        try {
            TokenizeCache c1 = new TokenizeCache(new TokenizeCache.Config()
                    .directory(dir).numShards(4).tokenizerHash(42L));
            c1.put("doc alpha", 128, new long[]{7, 8, 9});
            c1.put("doc beta", 128, new long[]{10, 11});
            c1.close();

            // Re-open: the disk index must be rebuilt by scanning the shards.
            TokenizeCache c2 = new TokenizeCache(new TokenizeCache.Config()
                    .directory(dir).numShards(4).tokenizerHash(42L));
            check("cache: the disk index was rebuilt", 2, c2.diskEntryCount());
            check("cache: the disk hit", 3L, (long) c2.get("doc alpha", 128).length);
            check("cache: the disk value", 9L, c2.get("doc alpha", 128)[2]);
            check("cache: the second disk hit", 2L, (long) c2.get("doc beta", 128).length);
            // A miss on a re-opened cache.
            check("cache: the disk miss", null, c2.get("doc gamma", 128));
            c2.close();
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testTokenizeCacheInvalidation() throws IOException {
        Path dir = Files.createTempDirectory("tokcache2");
        try {
            TokenizeCache c1 = new TokenizeCache(new TokenizeCache.Config()
                    .directory(dir).numShards(2).tokenizerHash(1L));
            c1.put("text", 128, new long[]{1, 2, 3});
            c1.close();

            // A different tokenizer hash must not serve the stale entry.
            TokenizeCache c2 = new TokenizeCache(new TokenizeCache.Config()
                    .directory(dir).numShards(2).tokenizerHash(2L));
            check("cache: the tokenizer hash invalidates", null, c2.get("text", 128));
            // A different max length must not serve the stale entry.
            TokenizeCache c3 = new TokenizeCache(new TokenizeCache.Config()
                    .directory(dir).numShards(2).tokenizerHash(1L));
            check("cache: the max length invalidates", null, c3.get("text", 256));
            check("cache: the original still hits", 3L, (long) c3.get("text", 128).length);
            c3.close();
        } finally {
            deleteRecursively(dir);
        }
    }

    // =====================================================================
    // ShardWriter
    // =====================================================================

    private static void testShardWriterRoundTrip() throws IOException {
        Path dir = Files.createTempDirectory("shards");
        try {
            ShardWriter w = new ShardWriter(new ShardWriter.Config()
                    .outputDirectory(dir).tokensPerShard(1000).tokenizerHash(99L));
            w.write(new long[]{1, 2, 3});
            w.write(new long[]{4, 5});
            w.write(new long[]{6, 7, 8, 9});
            w.close();
            check("shard: the total tokens", 9L, w.totalTokens());
            check("shard: the total documents", 3, w.totalDocuments());
            check("shard: one shard", 1, w.shards().size());

            ShardWriter.ShardReader r = new ShardWriter.ShardReader(dir);
            check("shard: the reader sees the documents", 3, r.documents().size());
            check("shard: the reader sees the shards", 1, r.shards().size());
            long[] d0 = r.readDocument(0);
            check("shard: the first document", 3, d0.length);
            check("shard: the first document[2]", 3L, d0[2]);
            long[] d2 = r.readDocument(2);
            check("shard: the last document", 4, d2.length);
            check("shard: the last document[3]", 9L, d2[3]);
            // The metadata file exists and records the tokenizer hash.
            String meta = new String(Files.readAllBytes(dir.resolve("meta.json")));
            check("shard: the meta records the tokenizer hash", true,
                    meta.contains("\"tokenizer_hash\": 99"));
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testShardWriterSharding() throws IOException {
        Path dir = Files.createTempDirectory("shards2");
        try {
            ShardWriter w = new ShardWriter(new ShardWriter.Config()
                    .outputDirectory(dir).tokensPerShard(4));
            // 3 documents of 3 tokens each: the first shard takes 3, the
            // second would take 3 more (6 > 4), so each shard gets one.
            w.write(new long[]{1, 2, 3});
            w.write(new long[]{4, 5, 6});
            w.write(new long[]{7, 8, 9});
            w.close();
            check("shard: three shards", 3, w.shards().size());
            check("shard: the total tokens", 9L, w.totalTokens());
            check("shard: the shard offsets", 0L, w.shards().get(0).tokenOffset());
            check("shard: the second shard offset", 3L, w.shards().get(1).tokenOffset());

            ShardWriter.ShardReader r = new ShardWriter.ShardReader(dir);
            check("shard: the reader sees the documents", 3, r.documents().size());
            check("shard: the reader sees the shards", 3, r.shards().size());
            long[] d1 = r.readDocument(1);
            check("shard: the second document[0]", 4L, d1[0]);
            long[] d2 = r.readDocument(2);
            check("shard: the third document[2]", 9L, d2[2]);
        } finally {
            deleteRecursively(dir);
        }
    }

    // =====================================================================
    // Scaling laws
    // =====================================================================

    private static void testChinchillaFit() {
        // A synthetic law: L(N) = 1.0 + 100 * N^-0.34.
        ChinchillaScaling cs = new ChinchillaScaling();
        double[] ns = {1e6, 3e6, 1e7, 3e7, 1e8};
        for (double n : ns) {
            cs.record("m" + (long) n, n, 1.0 + 100.0 * Math.pow(n, -0.34));
        }
        ChinchillaScaling.Fit fit = cs.fit();
        check("chinchilla: the alpha is the default", 0.34, fit.alpha());
        check("chinchilla: the irreducible loss", 1.0, fit.irreducible(), 1e-9);
        check("chinchilla: the coefficient A", 100.0, fit.a(), 1e-9);
        check("chinchilla: the R² is 1", 1.0, fit.rSquared());
        // The prediction at an unseen size.
        check("chinchilla: the prediction", 1.0 + 100.0 * Math.pow(1e9, -0.34),
                fit.predict(1e9), 1e-9);
        // The "halve the excess loss" size.
        double target = 1.0 + 100.0 * Math.pow(1e7, -0.34);
        double needed = fit.paramsForExcessFraction(0.5, target);
        check("chinchilla: the excess-halving size", 1e7 * Math.pow(2, 1 / 0.34), needed, 1e-3);
    }

    private static void testChinchillaGuard() {
        // Fewer than 2 observations must fail loudly.
        ChinchillaScaling cs = new ChinchillaScaling();
        cs.record("a", 1e6, 3.0);
        boolean threw = false;
        try {
            cs.fit();
        } catch (IllegalStateException e) {
            threw = true;
        }
        check("chinchilla: a single observation is rejected", true, threw);

        // A fitted alpha on data that does not follow a power law must be
        // guarded to the plausible range.
        ChinchillaScaling cs2 = new ChinchillaScaling().fitAlpha(true);
        cs2.record("a", 1e6, 3.0);
        cs2.record("b", 2e6, 3.0);
        cs2.record("c", 4e6, 3.0);
        ChinchillaScaling.Fit fit = cs2.fit();
        check("chinchilla: the alpha is guarded", true,
                fit.alpha() >= ChinchillaScaling.MIN_ALPHA
                        && fit.alpha() <= ChinchillaScaling.MAX_ALPHA);
    }

    private static void testComputeOptimalRatio() {
        // With A = B = 1 and alpha = 0.34, beta = 0.28:
        // the budget-free ratio is ((1-alpha)/(alpha))^(1/(1-alpha)).
        ComputeOptimalRatio cor = new ComputeOptimalRatio(new ComputeOptimalRatio.Config()
                .a(1.0).alpha(0.34).b(1.0).beta(0.28));
        double expected = Math.pow((1.0 - 0.34) / 0.34, 1.0 / (1.0 - 0.34));
        check("scaling: the budget-free ratio", expected, cor.computeOptimalRatio(), 1e-9);

        // The compute-optimal plan must satisfy C = 6 N D.
        double flops = 1e18;
        ComputeOptimalRatio.Plan plan = cor.plan(flops);
        check("scaling: the plan satisfies C = 6ND", flops,
                6.0 * plan.params() * plan.tokens(), flops * 1e-9);
        check("scaling: the plan ratio matches", plan.tokens() / plan.params(),
                cor.computeOptimalRatio(flops), 1e-9);
        // The plan's loss must be lower than a badly-balanced one.
        double badLoss = cor.predictLoss(plan.params(), plan.params());
        check("scaling: the balanced plan beats the unbalanced one", true,
                plan.predictedLoss() < badLoss);

        // With a large inference weight the deployment-optimal ratio must
        // be larger than the compute-optimal one (a smaller model wins).
        ComputeOptimalRatio dep = new ComputeOptimalRatio(new ComputeOptimalRatio.Config()
                .a(1.0).alpha(0.34).b(1.0).beta(0.28)
                .inferenceWeight(10.0).inferenceScale(1e6));
        double depRatio = dep.deploymentOptimalRatio(flops);
        check("scaling: the deployment ratio is above the compute one", true,
                depRatio > cor.computeOptimalRatio(flops));
    }

    // =====================================================================
    // Helpers
    // =====================================================================

    private static void deleteRecursively(Path dir) throws IOException {
        if (!Files.exists(dir)) return;
        Files.walk(dir).sorted((a, b) -> b.compareTo(a)).forEach(p -> {
            try {
                Files.deleteIfExists(p);
            } catch (IOException e) { /* ignore */ }
        });
    }

    private static void check(String name, Object expected, Object actual) {
        checks++;
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        if (!ok) {
            failures++;
            System.out.println("FAIL  " + name + ": expected " + expected + " but got " + actual);
        } else {
            System.out.println("ok    " + name);
        }
    }

    private static void check(String name, double expected, double actual, double tol) {
        checks++;
        if (Math.abs(expected - actual) > tol * Math.max(1.0, Math.abs(expected))) {
            failures++;
            System.out.println("FAIL  " + name + ": expected " + expected + " but got " + actual);
        } else {
            System.out.println("ok    " + name);
        }
    }
}
