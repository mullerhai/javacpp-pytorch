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
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamafactory.data;

import org.bytedeco.pytorch.Generator;
import org.bytedeco.pytorch.GeneratorOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.llamafactory.data.collator.DataCollator;
import org.bytedeco.pytorch.llm.llamafactory.hparams.DataArgs;
import org.bytedeco.pytorch.llm.llamafactory.hparams.Stage;
import org.bytedeco.pytorch.llm.trl.trainer.BaseTrainer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Mini data-loader over tokenized features (shuffle / drop-last / epoch cycling).
 *
 * <p>Produces {@link BaseTrainer.BatchSupplier} instances for factory train loops.
 * Not a full PyTorch DataLoader — enough for offline fine-tune and benchmarks.
 */
public final class DataLoaderFactory {

    private final List<Map<String, Object>> features;
    private final DataCollator collator;
    private final int batchSize;
    private final boolean shuffle;
    private final boolean dropLast;
    private final long seed;
    private Generator epochGenerator;
    /**
     * {@code group_by_length}: sort the samples by length inside a mega-batch
     * so that each micro-batch is length-homogeneous.
     *
     * <p>This is the upstream behaviour: it does <b>not</b> sort the whole
     * dataset (that would destroy the shuffle), it sorts only inside a
     * "mega-batch" of {@code batchSize * megabatchSize} samples. The
     * padding waste of a length-homogeneous batch is much smaller, which
     * matters for the vision-language runs where the sequence length varies
     * by an order of magnitude between the samples.</p>
     */
    private final boolean groupByLength;
    /** The mega-batch multiplier used by {@code group_by_length}. */
    private final int lengthMegaBatchSize;

    public DataLoaderFactory(
            List<Map<String, Object>> features,
            DataCollator collator,
            int batchSize,
            boolean shuffle,
            boolean dropLast,
            long seed) {
        this(features, collator, batchSize, shuffle, dropLast, seed, false, 50);
    }

    public DataLoaderFactory(
            List<Map<String, Object>> features,
            DataCollator collator,
            int batchSize,
            boolean shuffle,
            boolean dropLast,
            long seed,
            boolean groupByLength) {
        this(features, collator, batchSize, shuffle, dropLast, seed, groupByLength, 50);
    }

    public DataLoaderFactory(
            List<Map<String, Object>> features,
            DataCollator collator,
            int batchSize,
            boolean shuffle,
            boolean dropLast,
            long seed,
            boolean groupByLength,
            int lengthMegaBatchSize) {
        this.features = Collections.unmodifiableList(new ArrayList<>(
                Objects.requireNonNull(features, "features")));
        this.collator = Objects.requireNonNull(collator, "collator");
        this.batchSize = Math.max(1, batchSize);
        this.shuffle = shuffle;
        this.dropLast = dropLast;
        this.seed = seed;
        this.groupByLength = groupByLength;
        this.lengthMegaBatchSize = Math.max(1, lengthMegaBatchSize);
        if (this.features.isEmpty()) {
            throw new IllegalArgumentException("features must be non-empty");
        }
    }

    public static DataLoaderFactory fromBuilder(
            DatasetBuilder builder,
            List<Map<String, Object>> rawRows,
            int batchSize,
            long seed) {
        List<Map<String, Object>> feats = builder.buildFeatures(rawRows);
        return new DataLoaderFactory(feats, builder.collator(), batchSize, true, false, seed);
    }

    public static DataLoaderFactory fromArgs(
            DataArgs dataArgs,
            Stage stage,
            List<Map<String, Object>> rawRows,
            int batchSize,
            long seed) {
        DatasetBuilder b = DatasetBuilder.from(dataArgs, stage);
        return fromBuilder(b, rawRows, batchSize, seed);
    }

    public int size() { return features.size(); }
    public int batchSize() { return batchSize; }
    public int batchesPerEpoch() {
        int n = features.size();
        if (dropLast) {
            return Math.max(1, n / batchSize);
        }
        return Math.max(1, (n + batchSize - 1) / batchSize);
    }

    public List<Map<String, Object>> features() { return features; }
    public DataCollator collator() { return collator; }

    /**
     * One-epoch supplier; returns {@code null} after the last batch.
     */
    public BaseTrainer.BatchSupplier oneEpoch() {
        List<Integer> order = order();
        AtomicInteger idx = new AtomicInteger(0);
        int total = dropLast
                ? (order.size() / batchSize) * batchSize
                : order.size();
        return () -> {
            int start = idx.getAndAdd(batchSize);
            if (start >= total) {
                return null;
            }
            int end = Math.min(start + batchSize, order.size());
            if (dropLast && end - start < batchSize) {
                return null;
            }
            List<Map<String, Object>> slice = new ArrayList<>(end - start);
            for (int i = start; i < end; i++) {
                slice.add(features.get(order.get(i)));
            }
            return collator.collate(slice);
        };
    }

    /**
     * Cycles epochs forever (or until {@code maxBatches}); used with {@code max_steps}.
     */
    public BaseTrainer.BatchSupplier cycling(int maxBatches) {
        AtomicInteger emitted = new AtomicInteger(0);
        AtomicInteger cursor = new AtomicInteger(0);
        List<Integer> order = new ArrayList<>(order());
        Random rng = new Random(seed);
        // ★ The order is re-shuffled and re-grouped at every epoch boundary,
        //   so it has to be held in a mutable holder: a plain local variable
        //   cannot be reassigned from inside the lambda.
        java.util.concurrent.atomic.AtomicReference<List<Integer>> current =
                new java.util.concurrent.atomic.AtomicReference<>(order);
        return () -> {
            if (maxBatches > 0 && emitted.get() >= maxBatches) {
                return null;
            }
            List<Integer> ord = current.get();
            if (cursor.get() + batchSize > ord.size()) {
                // reshuffle each epoch
                cursor.set(0);
                if (shuffle) {
                    ord.clear(); ord.addAll(torchPermutation(features.size(), epochGenerator != null ? epochGenerator : (epochGenerator = newEpochGenerator())));;
                }
                if (groupByLength) {
                    // ★ The grouping has to be re-applied after the reshuffle:
                    //   otherwise the epoch boundary would silently drop the
                    //   length grouping and the padding waste would come back.
                    ord = groupByLength(ord);
                }
                current.set(ord);
            }
            int start = cursor.getAndAdd(batchSize);
            List<Map<String, Object>> slice = new ArrayList<>(batchSize);
            for (int i = 0; i < batchSize; i++) {
                int oi = ord.get((start + i) % ord.size());
                slice.add(features.get(oi));
            }
            emitted.incrementAndGet();
            return collator.collate(slice);
        };
    }

    /** Cooperative cancel wrapper around a supplier. */
    public static BaseTrainer.BatchSupplier cancellable(
            BaseTrainer.BatchSupplier inner, AtomicBoolean stop) {
        return () -> {
            if (stop != null && stop.get()) {
                return null;
            }
            return inner.next();
        };
    }

    private Generator newEpochGenerator() {
        return torch.createCPUGenerator(seed);
    }

    private List<Integer> torchPermutation(int n, Generator g) {
        if (n <= 0) return new ArrayList<>();
        Tensor perm = torch.randperm((long) n, new GeneratorOptional(g));
        List<Integer> out = new ArrayList<>(n);
        Tensor flat = perm.contiguous().view((long) n);
        for (int i = 0; i < n; i++) out.add((int) flat.get(i).item_long());
        return out;
    }

    private List<Integer> order() {
        List<Integer> idx = new ArrayList<>(features.size());
        for (int i = 0; i < features.size(); i++) idx.add(i);
        if (shuffle) {
            // HF RandomSampler: torch.randperm(n, generator=Generator().manual_seed(data_seed=42))
            // (Trainer seeds global RNG 42; DataLoader without generator uses it.
            //  JavaCPP torch.randperm with the same CPU generator reproduces the
            //  exact permutation [0,3,2,4,1,5] for n=6, whereas java.util.Random differs.)
            epochGenerator = newEpochGenerator();
            idx = torchPermutation(features.size(), epochGenerator);
        }
        if (groupByLength) {
            idx = groupByLength(idx);
        }
        return idx;
    }

    /**
     * Sorts the samples by length <b>inside</b> a mega-batch.
     *
     * <p>The mega-batch is {@code batchSize * lengthMegaBatchSize} samples
     * long. The global order is preserved — only the samples inside a
     * mega-batch are reordered — so the run stays as shuffled as before,
     * but each micro-batch draws samples of a similar length and the
     * padding waste collapses.</p>
     *
     * <p>This mirrors the upstream {@code LengthGroupedSampler}: it does not
     * sort the whole dataset, because that would make every epoch see the
     * samples in the same length order and would correlate the batch
     * content with the epoch index.</p>
     *
     * @param idx the shuffled indices
     * @return the re-ordered indices
     */
    private List<Integer> groupByLength(List<Integer> idx) {
        int mega = Math.max(1, batchSize * lengthMegaBatchSize);
        List<Integer> out = new ArrayList<>(idx.size());
        for (int start = 0; start < idx.size(); start += mega) {
            int end = Math.min(idx.size(), start + mega);
            List<Integer> chunk = new ArrayList<>(idx.subList(start, end));
            chunk.sort((a, b) -> Integer.compare(lengthOf(a), lengthOf(b)));
            out.addAll(chunk);
        }
        return out;
    }

    /**
     * The token length of a feature.
     *
     * <p>The length is read from the {@code input_ids} entry, which every
     * supervised / pairwise / KTO feature carries. A feature without a
     * readable length is treated as length 0, which keeps the sort
     * total (no exception) and puts the unknown-length samples first.</p>
     */
    private int lengthOf(int index) {
        Map<String, Object> f = features.get(index);
        if (f == null) return 0;
        Object ids = f.get("input_ids");
        if (ids == null) ids = f.get("chosen_input_ids");
        if (ids == null) return 0;
        if (ids instanceof List<?> l) return l.size();
        if (ids instanceof long[] a) return a.length;
        if (ids instanceof int[] a) return a.length;
        return 0;
    }

    /** Materialize all batches of one epoch (debug / bench). */
    public List<Map<String, Tensor>> collectEpoch() {
        List<Map<String, Tensor>> out = new ArrayList<>();
        BaseTrainer.BatchSupplier s = oneEpoch();
        Map<String, Tensor> b;
        while ((b = s.next()) != null) {
            out.add(b);
        }
        return out;
    }
}
