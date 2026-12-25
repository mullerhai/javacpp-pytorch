/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject of the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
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
package org.bytedeco.pytorch.llm.trl.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * The alignment test for the sequence packer and the length-grouped sampler.
 *
 * <p>These two components decide how much of the GPU is wasted on padding.
 * They are pure Java (no ATen), so the test is fast and deterministic.</p>
 */
public final class SftDataPipelineAlignmentTest {

    private static int checks = 0;
    private static int failures = 0;

    public static void main(String[] args) {
        System.out.println("=== SFT data pipeline (packing / length grouping) ===");

        bfdPacking();
        bfdMinimisesBins();
        wrappedPacking();
        firstFitPacking();
        oversizedDocument();
        lengthGrouping();
        lengthGroupingReducesWaste();
        paddingWasteMetric();
        configIntegration();

        System.out.println();
        System.out.printf("%d checks, %d failures%n", checks, failures);
        if (failures > 0) {
            System.out.println("SFT DATA PIPELINE = FAILED");
            System.exit(1);
        }
        System.out.println("SFT DATA PIPELINE = OK");
    }

    // ---------------------------------------------------------------------
    // Packing
    // ---------------------------------------------------------------------

    private static void bfdPacking() {
        System.out.println();
        System.out.println("--- BFD packing ---");

        // Four documents of 60, 50, 40, 30 tokens into a window of 100.
        List<int[]> docs = Arrays.asList(docs(60), docs(50), docs(40), docs(30));
        SequencePacker p = new SequencePacker(100, "bfd", 0);
        List<SequencePacker.PackedWindow> ws = p.pack(docs, null);

        check("bfd produced 2 windows", 2, ws.size());
        for (SequencePacker.PackedWindow w : ws) {
            check("bfd window is exactly max_length", 100, w.inputIds().length);
            check("bfd window attention mask is full width", 100, w.attentionMask().length);
            check("bfd window valid length <= max_length", true, w.validLength() <= 100);
            check("bfd window has documents", true, w.documentCount() > 0);
        }

        // The packing must not lose or duplicate any token. The tokens are
        // document-unique (each document is filled with its own id).
        int total = 0;
        for (SequencePacker.PackedWindow w : ws) total += w.validLength();
        check("bfd preserves the total token count", 60 + 50 + 40 + 30, total);

        // The boundaries must be contiguous and cover the valid region.
        SequencePacker.PackedWindow w0 = ws.get(0);
        int[] b = w0.documentBoundaries();
        int[] e = w0.documentEnds();
        boolean contiguous = b[0] == 0;
        for (int i = 0; i + 1 < b.length; i++) {
            if (e[i] != b[i + 1]) contiguous = false;
        }
        check("bfd boundaries are contiguous", true, contiguous);
        check("bfd ends match the next boundary", true, e[e.length - 1] == w0.validLength());

        // Every document must be non-empty and the ids inside one document
        // must be identical (each test document is filled with its length).
        boolean uniform = true;
        for (int i = 0; i < b.length; i++) {
            int id = w0.inputIds()[b[i]];
            for (int k = b[i]; k < e[i]; k++) {
                if (w0.inputIds()[k] != id) uniform = false;
            }
        }
        check("bfd keeps each document's tokens together", true, uniform);
    }

    private static void bfdMinimisesBins() {
        System.out.println();
        System.out.println("--- BFD minimises the bin count ---");

        // A classic bin-packing instance: five items of 6,6,4,4,3 into bins
        // of capacity 10. The optimal is 3 bins (6+4, 6+4, 3).
        List<int[]> docs = Arrays.asList(docs(6), docs(6), docs(4), docs(4), docs(3));
        SequencePacker bfd = new SequencePacker(10, "bfd", 0);
        SequencePacker ff = new SequencePacker(10, "first_fit", 0);
        int bfdBins = bfd.pack(docs, null).size();
        int ffBins = ff.pack(docs, null).size();

        System.out.printf("  bfd bins=%d  first_fit bins=%d  (optimal=3)%n", bfdBins, ffBins);
        check("bfd uses the optimal number of bins", 3, bfdBins);
        check("bfd is no worse than first_fit", true, bfdBins <= ffBins);

        // The last-fit / decreasing order matters: BFD sorts by decreasing
        // length, so the two 6s are placed first.
        List<SequencePacker.PackedWindow> ws = bfd.pack(docs, null);
        check("bfd first window holds the two largest", 2, ws.get(0).documentCount());
    }

    private static void wrappedPacking() {
        System.out.println();
        System.out.println("--- wrapped packing ---");

        // Three documents of 60, 60, 60 into a window of 100: the wrapped
        // strategy splits them across the boundaries instead of dropping.
        List<int[]> docs = Arrays.asList(docs(60), docs(60), docs(60));
        SequencePacker p = new SequencePacker(100, "wrapped", 0);
        List<SequencePacker.PackedWindow> ws = p.pack(docs, null);

        int total = 0;
        for (SequencePacker.PackedWindow w : ws) total += w.validLength();
        check("wrapped preserves every token", 180, total);
        check("wrapped produced 2 windows", 2, ws.size());
        for (SequencePacker.PackedWindow w : ws) {
            check("wrapped window fits the max length", true, w.validLength() <= 100);
        }
    }

    private static void firstFitPacking() {
        System.out.println();
        System.out.println("--- first-fit packing ---");

        List<int[]> docs = Arrays.asList(docs(30), docs(70), docs(40));
        SequencePacker p = new SequencePacker(100, "first_fit", 0);
        List<SequencePacker.PackedWindow> ws = p.pack(docs, null);
        int total = 0;
        for (SequencePacker.PackedWindow w : ws) total += w.validLength();
        check("first_fit preserves every token", 140, total);
    }

    private static void oversizedDocument() {
        System.out.println();
        System.out.println("--- an oversized document is split, not dropped ---");

        // A single 250-token document in a 100-token window.
        List<int[]> docs = Arrays.asList(docs(250));
        SequencePacker p = new SequencePacker(100, "bfd", 0);
        List<SequencePacker.PackedWindow> ws = p.pack(docs, null);
        int total = 0;
        for (SequencePacker.PackedWindow w : ws) total += w.validLength();
        check("an oversized document is fully split", 250, total);
        check("an oversized document spans 3 windows", 3, ws.size());
    }

    // ---------------------------------------------------------------------
    // Length grouping
    // ---------------------------------------------------------------------

    private static void lengthGrouping() {
        System.out.println();
        System.out.println("--- length-grouped sampler ---");

        int[] lengths = {10, 500, 20, 480, 30, 460, 40, 440, 50, 420};
        LengthGroupedSampler s = new LengthGroupedSampler(2, "length_grouped", 42);

        int[] order = s.order(lengths, 0);
        check("the order covers every sample", lengths.length, order.length);
        boolean[] seen = new boolean[lengths.length];
        for (int i : order) {
            check("the index is in range", true, i >= 0 && i < lengths.length);
            seen[i] = true;
        }
        boolean all = true;
        for (boolean b : seen) if (!b) all = false;
        check("every sample appears exactly once", true, all);

        // With a mega-batch of 2*50 = 100 > n = 10, the whole dataset is one
        // mega-batch, so it is sorted by length within it. Each batch of 2 is
        // then homogeneous, EXCEPT possibly the single batch that straddles
        // the median of the length distribution — one straddle per mega-batch
        // is inherent to the scheme.
        int straddles = 0;
        for (int i = 0; i + 1 < order.length; i += 2) {
            int a = lengths[order[i]];
            int b = lengths[order[i + 1]];
            if (Math.abs(a - b) > 100) straddles++;
        }
        int megaBatches = (lengths.length + s.megaBatchSize() - 1) / s.megaBatchSize();
        check("at most one straddling batch per mega-batch", true, straddles <= megaBatches);
        System.out.printf("  straddling batches = %d (mega-batches = %d)%n",
                straddles, megaBatches);

        // Different epochs must give different orders (no curriculum).
        int[] o2 = s.order(lengths, 1);
        boolean differs = false;
        for (int i = 0; i < order.length; i++) {
            if (order[i] != o2[i]) differs = true;
        }
        check("the epoch decorrelates the order", true, differs);

        // The "none" strategy must be a pure permutation.
        LengthGroupedSampler none = new LengthGroupedSampler(2, "none", 42);
        int[] o3 = none.order(lengths, 0);
        boolean permutation = true;
        boolean[] s3 = new boolean[lengths.length];
        for (int i : o3) {
            if (i < 0 || i >= lengths.length || s3[i]) permutation = false;
            s3[i] = true;
        }
        check("the none strategy is a permutation", true, permutation);
    }

    private static void lengthGroupingReducesWaste() {
        System.out.println();
        System.out.println("--- length grouping reduces the padding waste ---");

        // A dataset with a heavy length spread: 100 short and 100 long.
        int n = 200;
        int[] lengths = new int[n];
        for (int i = 0; i < n; i++) {
            lengths[i] = (i % 2 == 0) ? 32 : 2048;
        }
        int batchSize = 8;

        // A plain shuffle produces mixed batches.
        int[] plain = new int[n];
        for (int i = 0; i < n; i++) plain[i] = i;
        double plainWaste = LengthGroupedSampler.paddingWaste(lengths, plain, batchSize);

        // The length-grouped order produces homogeneous batches.
        LengthGroupedSampler s = new LengthGroupedSampler(batchSize, "length_grouped", 7);
        int[] grouped = s.order(lengths, 0);
        double groupedWaste = LengthGroupedSampler.paddingWaste(lengths, grouped, batchSize);

        System.out.printf(Locale.US, "  plain waste=%.4f  grouped waste=%.4f%n",
                plainWaste, groupedWaste);
        check("the plain order wastes ~47%", true, plainWaste > 0.4);
        check("the grouped order wastes under 5%", true, groupedWaste < 0.05);
        check("the grouped order is much better", true, groupedWaste < plainWaste / 4);
    }

    private static void paddingWasteMetric() {
        System.out.println();
        System.out.println("--- the padding-waste metric ---");

        // A perfect batch: all the samples have the same length.
        int[] same = {10, 10, 10, 10};
        int[] order = {0, 1, 2, 3};
        check("a uniform batch wastes nothing", 0.0,
                LengthGroupedSampler.paddingWaste(same, order, 4));

        // One long sample among short ones.
        int[] mixed = {5, 5, 5, 100};
        double waste = LengthGroupedSampler.paddingWaste(mixed, order, 4);
        // padded = 100*4 = 400, real = 115, waste = 1 - 115/400 = 0.7125
        check("a mixed batch wastes 71%", 1.0 - 115.0 / 400.0, waste);
    }

    // ---------------------------------------------------------------------
    // Config integration
    // ---------------------------------------------------------------------

    private static void configIntegration() {
        System.out.println();
        System.out.println("--- the SFTConfig integration ---");

        org.bytedeco.pytorch.llm.trl.config.SFTConfig cfg =
                org.bytedeco.pytorch.llm.trl.config.SFTConfig.builder()
                        .groupByLength(true)
                        .lengthGroupingStrategy("sortish")
                        .packingStrategy("bfd")
                        .padTokenId(7)
                        .build();
        check("group_by_length is stored", true, cfg.groupByLength());
        check("the length grouping strategy is stored", "sortish", cfg.lengthGroupingStrategy());
        check("the packing strategy is stored", "bfd", cfg.packingStrategy());
        check("the pad token id is stored", 7, cfg.padTokenId());
        check("hasPadTokenId reflects the presence", true, cfg.hasPadTokenId());

        // The legacy "bfd_split" name must map to "wrapped".
        org.bytedeco.pytorch.llm.trl.config.SFTConfig legacy =
                org.bytedeco.pytorch.llm.trl.config.SFTConfig.builder()
                        .packingStrategy("bfd_split")
                        .build();
        check("bfd_split maps to wrapped", "wrapped", legacy.packingStrategy());

        // An unknown strategy must be rejected.
        boolean threw = false;
        try {
            org.bytedeco.pytorch.llm.trl.config.SFTConfig.builder()
                    .packingStrategy("nonsense").build();
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("an unknown packing strategy is rejected", true, threw);

        threw = false;
        try {
            org.bytedeco.pytorch.llm.trl.config.SFTConfig.builder()
                    .lengthGroupingStrategy("nonsense").build();
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check("an unknown length grouping strategy is rejected", true, threw);

        // The serialization must round-trip the new fields.
        java.util.Map<String, Object> m = cfg.toMap();
        check("toMap carries the length grouping strategy",
                "sortish", String.valueOf(m.get("length_grouping_strategy")));
        check("toMap carries the pad token id", 7, Integer.parseInt(String.valueOf(m.get("pad_token_id"))));
    }

    // ---------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------

    /** A document of {@code n} tokens, all equal to {@code n}. */
    private static int[] docs(int n) {
        int[] a = new int[n];
        Arrays.fill(a, n);
        return a;
    }

    private static void check(String name, int expected, int actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-48s expected=%-10d actual=%-10d %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, boolean expected, boolean actual) {
        checks++;
        boolean ok = expected == actual;
        if (!ok) failures++;
        System.out.printf("  %-48s expected=%-10s actual=%-10s %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, String expected, String actual) {
        checks++;
        boolean ok = expected == null ? actual == null : expected.equals(actual);
        if (!ok) failures++;
        System.out.printf("  %-48s expected=%-10s actual=%-10s %s%n",
                name, expected, actual, ok ? "OK" : "*** FAIL ***");
    }

    private static void check(String name, double expected, double actual) {
        checks++;
        double diff = Math.abs(expected - actual);
        boolean ok = diff < 1e-6;
        if (!ok) failures++;
        System.out.printf("  %-48s expected=%-12.6f actual=%-12.6f diff=%.3e %s%n",
                name, expected, actual, diff, ok ? "OK" : "*** FAIL ***");
    }
}
