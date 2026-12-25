/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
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
import java.util.Comparator;
import java.util.List;
import java.util.Random;

/**
 * The length-grouped sampler.
 *
 * <p>Padding is the single largest source of wasted compute in SFT. A batch
 * that mixes a 32-token sample with a 2048-token sample pays for 2048 tokens
 * of padded compute to train on 1056 real ones — a 48% waste. The
 * {@code group_by_length} option in TRL solves this by sorting the dataset by
 * length before batching, so each batch contains samples of a similar size.</p>
 *
 * <p>A plain global sort has two problems:</p>
 * <ol>
 *   <li><b>Length correlation bias.</b> If the dataset is sorted, every batch
 *       contains a narrow band of lengths, and the model never sees a mixed
 *       batch. Worse, if the dataset was curated (e.g. short samples first),
 *       the batches become semantically ordered and the optimiser sees a
 *       curriculum instead of i.i.d. data.</li>
 *   <li><b>Deterministic order across epochs.</b> Each epoch would present
 *       exactly the same batches in the same order.</li>
 * </ol>
 *
 * <p>The fix used by TRL/HF is the <b>mega-batch</b> shuffle: the dataset is
 * divided into mega-batches of {@code mega_batch_mult * batch_size} samples;
 * each mega-batch is sorted by length locally; the mega-batch is then chopped
 * into regular batches, and the <i>order of the batches within a mega-batch</i>
 * is shuffled. This keeps the lengths locally homogeneous while destroying
 * the global length ordering and the epoch-to-epoch determinism.</p>
 *
 * <p>Two additional strategies are supported:</p>
 * <ul>
 *   <li>{@code "sortish"} — TRL's variant: the dataset is cut into
 *       {@code (len // batch_size) * 64} chunks, a random 50% of the chunks are
 *       sorted by length, the rest are left alone, and the chunks are then
 *       shuffled. This gives a weaker but cheaper homogeneity.</li>
 *   <li>{@code "none"} — no grouping at all (a plain shuffle).</li>
 * </ul>
 */
public final class LengthGroupedSampler {

    /** The supported length-grouping strategies. */
    public static final String[] SUPPORTED_STRATEGIES = {"length_grouped", "sortish", "none"};

    private final int batchSize;
    private final int megaBatchMultiplier;
    private final String strategy;
    private final long seed;

    public LengthGroupedSampler(int batchSize, String strategy, long seed) {
        this(batchSize, strategy, seed, 50);
    }

    public LengthGroupedSampler(int batchSize, String strategy, long seed, int megaBatchMultiplier) {
        if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be positive");
        this.batchSize = batchSize;
        this.strategy = strategy == null ? "length_grouped" : strategy.toLowerCase();
        this.seed = seed;
        this.megaBatchMultiplier = Math.max(1, megaBatchMultiplier);
        for (String s : SUPPORTED_STRATEGIES) {
            if (s.equals(this.strategy)) return;
        }
        throw new IllegalArgumentException("unknown length-grouping strategy: " + strategy
                + " (supported: " + String.join(", ", SUPPORTED_STRATEGIES) + ")");
    }

    /** The number of samples in a mega-batch. */
    public int megaBatchSize() {
        return batchSize * megaBatchMultiplier;
    }

    /**
     * Produces the index order for one epoch.
     *
     * @param lengths the length of each sample, indexed by the dataset index
     * @param epoch   the epoch number, used to decorrelate the shuffle
     * @return the permuted dataset indices
     */
    public int[] order(int[] lengths, int epoch) {
        int n = lengths.length;
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;

        Random rng = new Random(seed + 1_000_003L * epoch);

        if ("none".equals(strategy)) {
            shuffle(idx, rng);
            return idx;
        }

        if ("sortish".equals(strategy)) {
            return sortish(idx, lengths, rng);
        }

        // --- The mega-batch shuffle (the default) ---
        int mega = megaBatchSize();
        List<int[]> megaBatches = new ArrayList<>();
        for (int start = 0; start < n; start += mega) {
            int end = Math.min(n, start + mega);
            int[] chunk = new int[end - start];
            System.arraycopy(idx, start, chunk, 0, chunk.length);
            // Sort locally by length — this is what makes the batch homogeneous.
            final int[] lens = lengths;
            Integer[] boxed = new Integer[chunk.length];
            for (int i = 0; i < chunk.length; i++) boxed[i] = chunk[i];
            java.util.Arrays.sort(boxed, Comparator.comparingInt(i -> lens[i]));
            for (int i = 0; i < chunk.length; i++) chunk[i] = boxed[i];
            megaBatches.add(chunk);
        }
        // Shuffle the order of the batches *within* the mega-batch, so that a
        // single training step sees a mix of lengths while each batch remains
        // homogeneous. Then shuffle the mega-batches themselves.
        for (int[] mb : megaBatches) {
            // Split the mega-batch into batches of `batchSize`, shuffle the
            // *order of the batches* (not the samples inside a batch), then
            // rebuild. This is what destroys the global length ordering while
            // keeping each individual batch length-homogeneous.
            int nb = (mb.length + batchSize - 1) / batchSize;
            List<int[]> batches = new ArrayList<>(nb);
            for (int i = 0; i < nb; i++) {
                int s = i * batchSize;
                int e = Math.min(mb.length, s + batchSize);
                int[] b = new int[e - s];
                System.arraycopy(mb, s, b, 0, b.length);
                batches.add(b);
            }
            shuffle(batches, rng);
            int p = 0;
            for (int[] b : batches) {
                for (int v : b) mb[p++] = v;
            }
        }
        shuffle(megaBatches, rng);

        int[] out = new int[n];
        int p = 0;
        for (int[] mb : megaBatches) {
            for (int v : mb) out[p++] = v;
        }
        return out;
    }

    /**
     * TRL's "sortish" strategy: cut the dataset into chunks of
     * {@code (len // batch_size) * 64}, sort a random half of them by length,
     * and shuffle the chunks.
     */
    private int[] sortish(int[] idx, int[] lengths, Random rng) {
        int n = idx.length;
        int chunkSize = Math.max(batchSize, (n / Math.max(1, batchSize)) * 64);
        if (chunkSize >= n) {
            shuffle(idx, rng);
            return idx;
        }
        List<int[]> chunks = new ArrayList<>();
        for (int start = 0; start < n; start += chunkSize) {
            int end = Math.min(n, start + chunkSize);
            int[] chunk = new int[end - start];
            System.arraycopy(idx, start, chunk, 0, chunk.length);
            chunks.add(chunk);
        }
        // Sort a random ~50% of the chunks.
        for (int[] chunk : chunks) {
            if (rng.nextDouble() < 0.5) {
                final int[] lens = lengths;
                Integer[] boxed = new Integer[chunk.length];
                for (int i = 0; i < chunk.length; i++) boxed[i] = chunk[i];
                java.util.Arrays.sort(boxed, Comparator.comparingInt(i -> lens[i]));
                for (int i = 0; i < chunk.length; i++) chunk[i] = boxed[i];
            }
        }
        shuffle(chunks, rng);
        int[] out = new int[n];
        int p = 0;
        for (int[] c : chunks) {
            for (int v : c) out[p++] = v;
        }
        return out;
    }

    private static void shuffle(int[] a, Random rng) {
        for (int i = a.length - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }

    private static void shuffle(List<int[]> a, Random rng) {
        for (int i = a.size() - 1; i > 0; i--) {
            int j = rng.nextInt(i + 1);
            int[] t = a.get(i); a.set(i, a.get(j)); a.set(j, t);
        }
    }

    /**
     * The padding waste of a batching order, expressed as a fraction of the
     * padded tokens (0 = perfect, 1 = every token is padding).
     *
     * <p>This is the metric the length grouping is there to reduce.</p>
     */
    public static double paddingWaste(int[] lengths, int[] order, int batchSize) {
        if (lengths.length == 0) return 0.0;
        long padded = 0;
        long real = 0;
        for (int start = 0; start < order.length; start += batchSize) {
            int end = Math.min(order.length, start + batchSize);
            int max = 0;
            for (int i = start; i < end; i++) {
                max = Math.max(max, lengths[order[i]]);
                real += lengths[order[i]];
            }
            padded += (long) max * (end - start);
        }
        if (padded == 0) return 0.0;
        return 1.0 - (double) real / padded;
    }
}
