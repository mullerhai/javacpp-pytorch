/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
    10| *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
    20| * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.transformers.trainer;

import org.bytedeco.pytorch.llm.transformers.data.Dataset;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * 批量数据加载器 —— 对齐 Python {@code torch.utils.data.DataLoader} 与
 * HF {@code transformers.trainer_pt_utils.DataLoader} 的语义。
 *
 * <p>一个 batch 是一个<b>特征映射</b>（{@code Map<String,Object>}），值通常是
 * Tensor —— 与 Python 的「batch 是 dict[str, Tensor]」完全一致。
 * 具体的批内组装由 {@link CollateFn} 负责。</p>
 *
 * <p>核心能力：</p>
 * <ul>
 *   <li><b>批划分</b>：按 {@code batchSize} 把样本聚成 batch，最后一个不满的
 *       batch 是否丢弃由 {@code dropLast} 决定（PyTorch 默认 {@code false}，
 *       HF 的 SFT 场景通常 {@code true}）。</li>
 *   <li><b>确定性 shuffle</b>：用固定 seed 的 Fisher-Yates 打乱索引，
 *       同 seed 必得同序 —— 这对「训练可复现」至关重要。</li>
 *   <li><b>并行预取</b>：{@code numWorkers > 0} 时用线程池把 collate
 *       挪到后台线程，主线程只做 GPU 侧的 step —— 与 PyTorch 的
 *       {@code num_workers>0} 语义一致（collate 在 worker 里完成）。</li>
 *   <li><b>无限流式</b>：{@code infinite(true)} 时可无限取 batch
 *       （对齐 HF 的流式 SFT 场景）。</li>
 * </ul>
 *
 * <pre>{@code
 * DataLoader loader = DataLoader.of(dataset)
 *         .batchSize(8)
 *         .shuffle(true, 42)
 *         .numWorkers(4)
 *         .dropLast(true)
 *         .collateFn(rows -> DataCollatorWithPadding.collate(rows, tokenizer))
 *         .build();
 *
 * for (Map<String, Object> batch : loader) {
 *     Tensor inputIds = (Tensor) batch.get("input_ids");
 *     // ...
 * }
 * }</pre>
 */
public final class DataLoader implements Iterable<Map<String, Object>> {

    /** 把一批原始样本转成一个 batch 特征映射。 */
    @FunctionalInterface
    public interface CollateFn {
        Map<String, Object> collate(List<Map<String, Object>> rows);
    }

    private final Dataset dataset;
    private final int batchSize;
    private final boolean shuffle;
    private final long seed;
    private final int numWorkers;
    private final boolean dropLast;
    private final CollateFn collateFn;
    /** 无限流式。 */
    private final boolean infinite;

    private DataLoader(Builder b) {
        this.dataset = Objects.requireNonNull(b.dataset, "dataset");
        if (b.batchSize <= 0) {
            throw new IllegalArgumentException("batchSize must be > 0, got: " + b.batchSize);
        }
        if (b.numWorkers < 0) {
            throw new IllegalArgumentException("numWorkers must be >= 0, got: " + b.numWorkers);
        }
        this.batchSize = b.batchSize;
        this.shuffle = b.shuffle;
        this.seed = b.seed;
        this.numWorkers = b.numWorkers;
        this.dropLast = b.dropLast;
        this.collateFn = b.collateFn;
        this.infinite = b.infinite;
    }

    public static Builder of(Dataset dataset) {
        return new Builder(dataset);
    }

    // ------------------------------------------------------------------
    // 属性
    // ------------------------------------------------------------------

    public Dataset dataset() { return dataset; }
    public int batchSize() { return batchSize; }
    public boolean shuffle() { return shuffle; }
    public long seed() { return seed; }
    public int numWorkers() { return numWorkers; }
    public boolean dropLast() { return dropLast; }
    public boolean infinite() { return infinite; }

    /** 每个 epoch 的 batch 数（流式数据集返回 -1，表示未知）。 */
    public int numBatchesPerEpoch() {
        int n = dataset.size();
        if (n < 0) return -1;
        if (dropLast) return n / batchSize;
        return (n + batchSize - 1) / batchSize;
    }

    /** 每个 epoch 的样本数（dropLast 时是完整 batch 的样本数）。 */
    public int numSamplesPerEpoch() {
        int n = dataset.size();
        if (n < 0) return -1;
        return dropLast ? (n / batchSize) * batchSize : n;
    }

    // ------------------------------------------------------------------
    // 索引生成
    // ------------------------------------------------------------------

    /**
     * 生成一个 epoch 的样本索引序列。
     *
     * <p>shuffle 时用<b>确定性</b> Fisher-Yates：给定相同 seed，
     * 结果完全可复现 —— 满足「训练可复现」这一硬需求。</p>
     */
    public int[] epochIndices() {
        int n = dataset.size();
        if (n < 0) {
            throw new IllegalStateException(
                    "Shuffle requires a sized dataset; use infinite mode for streaming datasets");
        }
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        if (shuffle) shuffleIndices(idx, seed);
        return idx;
    }

    private static void shuffleIndices(int[] idx, long s) {
        Random rnd = new Random(s);
        for (int i = idx.length - 1; i > 0; i--) {
            int j = rnd.nextInt(i + 1);
            int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
        }
    }

    // ------------------------------------------------------------------
    // 迭代
    // ------------------------------------------------------------------

    @Override
    public Iterator<Map<String, Object>> iterator() {
        if (infinite) return infiniteIterator();
        return new BatchIterator(epochIndices());
    }

    /**
     * 无限流式迭代 —— 每轮重新打乱索引并从头开始，
     * 语义等价于 HF 的 {@code IterableDatasetShard} + 无限 sampler。
     */
    private Iterator<Map<String, Object>> infiniteIterator() {
        return new Iterator<>() {
            private int[] idx = epochIndices();
            private int cursor = 0;
            private long round = 0;

            @Override public boolean hasNext() { return true; }

            @Override
            public Map<String, Object> next() {
                if (cursor >= idx.length) {
                    cursor = 0;
                    round++;
                    idx = epochIndices();
                    shuffleIndices(idx, seed + round);
                }
                List<Map<String, Object>> rows = takeBatch(idx, cursor);
                return collateFn.collate(rows);
            }
        };
    }

    /**
     * 批量迭代器。
     *
     * <p>{@code numWorkers > 0} 时做<b>预取</b>：当前 batch 的 collate 完成后，
     * 立刻把下一个 batch 的 collate 丢进线程池，主线程下一次 {@code next()}
     * 直接取结果。这样 collate（CPU 密集）与训练（GPU 密集）能重叠。</p>
     */
    private final class BatchIterator implements Iterator<Map<String, Object>> {
        private final int[] idx;
        private int cursor = 0;
        private final ExecutorService pool;
        /** 已预取好的下一个 batch 的 collate 结果。 */
        private Future<Map<String, Object>> prefetched;

        BatchIterator(int[] idx) {
            this.idx = idx;
            this.pool = numWorkers > 0
                    ? Executors.newFixedThreadPool(Math.min(numWorkers, 8))
                    : null;
        }

        /** 是否还有未取出的原始行（用于判断能否凑满一个 batch）。 */
        private boolean hasMoreRaw() {
            if (cursor >= idx.length) return false;
            if (dropLast && (idx.length - cursor) < batchSize) return false;
            return true;
        }

        @Override public boolean hasNext() {
            return prefetched != null || hasMoreRaw();
        }

        @Override
        public Map<String, Object> next() {
            try {
                if (prefetched != null) {
                    Map<String, Object> m = prefetched.get();
                    prefetched = null;
                    schedulePrefetch();
                    return m;
                }
                if (!hasMoreRaw()) throw new java.util.NoSuchElementException();
                List<Map<String, Object>> rows = takeBatch(idx, cursor);
                cursor += rows.size();
                if (pool != null) {
                    Future<Map<String, Object>> f = pool.submit(() -> collateFn.collate(rows));
                    schedulePrefetch();
                    return f.get();
                }
                Map<String, Object> m = collateFn.collate(rows);
                schedulePrefetch();
                return m;
            } catch (ExecutionException e) {
                throw new IllegalStateException("collate failed", e.getCause());
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("interrupted during collate", e);
            }
        }

        private void schedulePrefetch() {
            if (pool == null) return;
            if (prefetched != null) return;
            if (!hasMoreRaw()) return;
            List<Map<String, Object>> rows = takeBatch(idx, cursor);
            cursor += rows.size();
            prefetched = pool.submit(() -> collateFn.collate(rows));
        }
    }

    /** 切出一个 batch 的原始样本（不 collate）。 */
    private List<Map<String, Object>> takeBatch(int[] idx, int cursor) {
        int n = Math.min(batchSize, idx.length - cursor);
        List<Map<String, Object>> rows = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            rows.add(dataset.get(idx[cursor + i]));
        }
        return rows;
    }

    // ------------------------------------------------------------------
    // Builder
    // ------------------------------------------------------------------

    public static final class Builder {
        private final Dataset dataset;
        private int batchSize = 1;
        private boolean shuffle = false;
        private long seed = 42L;
        private int numWorkers = 0;
        private boolean dropLast = false;
        private boolean infinite = false;
        private CollateFn collateFn = DataLoader::defaultCollate;

        Builder(Dataset dataset) {
            this.dataset = dataset;
        }

        public Builder batchSize(int v) { this.batchSize = v; return this; }
        public Builder shuffle(boolean v) { this.shuffle = v; return this; }
        public Builder shuffle(boolean v, long seed) { this.shuffle = v; this.seed = seed; return this; }
        public Builder seed(long v) { this.seed = v; return this; }
        public Builder numWorkers(int v) { this.numWorkers = v; return this; }
        public Builder dropLast(boolean v) { this.dropLast = v; return this; }
        public Builder infinite(boolean v) { this.infinite = v; return this; }
        public Builder collateFn(CollateFn v) { this.collateFn = v; return this; }

        public DataLoader build() { return new DataLoader(this); }
    }

    /**
     * 默认 collate —— 不做任何张量组装，把原始行放进 {@code "rows"}，
     * 其余键做「取第一个出现的值」的广播。
     *
     * <p>用户通常会换成 {@code DataCollatorWithPadding} 之类的实现。</p>
     */
    static Map<String, Object> defaultCollate(List<Map<String, Object>> rows) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("rows", rows);
        for (Map<String, Object> r : rows) {
            for (Map.Entry<String, Object> e : r.entrySet()) {
                if (!out.containsKey(e.getKey())) out.put(e.getKey(), e.getValue());
            }
        }
        return out;
    }
}
