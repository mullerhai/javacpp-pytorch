/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
package org.bytedeco.pytorch.utils.data;

import org.bytedeco.javacpp.Pointer;
import org.bytedeco.pytorch.data.ExampleVectorIterator;
import org.bytedeco.pytorch.data.options.DataLoaderOptions;
import org.bytedeco.pytorch.data.options.FullDataLoaderOptions;
import org.bytedeco.pytorch.data.sampler.StreamSampler;

/**
 * Python-PyTorch-aligned streaming {@code DataLoader} over a {@link StreamDataset}.
 *
 * <p>Wraps the native
 * {@link org.bytedeco.pytorch.data.dataloader.StreamDataLoader} with a
 * {@link StreamSampler}. The dataset has no random access and may have unknown
 * length; Java iteration yields {@link DataLoaderIterator.DataBatch}.</p>
 *
 * <p><b>Epoch length note:</b> libtorch's {@code StreamSampler} terminates after
 * {@code epoch_size} yielded <i>samples</i>, not when the dataset stops producing
 * data. For an unknown-length stream, the default constructor bounds the epoch to
 * {@code 16 * batchSize} samples and the Java iterator stops after a few empty
 * batches, avoiding an infinite C++ loop. For longer streams, declare a length via
 * {@link StreamDataset#length()} or pass an explicit {@link StreamSampler}.</p>
 */
public final class StreamDataLoader extends DataLoader {

    private final org.bytedeco.pytorch.data.dataloader.StreamDataLoader nativeLoader;
    private final StreamSampler sampler;
    private final boolean ownsSampler;
    private final long emptyBatchLimit;

    public StreamDataLoader(StreamDataset dataset, DataLoaderOptions options) {
        this(dataset, createSampler(dataset, options), options, true, true);
    }

    public StreamDataLoader(StreamDataset dataset, long batchSize) {
        this(dataset, DataLoaderConfig.builder().batchSize(batchSize).build());
    }

    public static StreamDataLoader of(StreamDataset dataset, long batchSize) {
        return new StreamDataLoader(dataset, batchSize);
    }

    public StreamDataLoader(StreamDataset dataset, StreamSampler sampler,
                            DataLoaderOptions options, boolean ownsSampler, boolean stacked) {
        super(options, stacked);
        if (dataset == null) throw new IllegalArgumentException("dataset == null");
        if (sampler == null) throw new IllegalArgumentException("sampler == null");
        this.sampler = sampler;
        this.ownsSampler = ownsSampler;
        // When a caller supplies a huge epoch_size on an unknown-length stream,
        // stop after a small run of consecutive empty batches instead of hanging.
        this.emptyBatchLimit = dataset.length() < 0 ? 8L : Long.MAX_VALUE;
        this.nativeLoader = new org.bytedeco.pytorch.data.dataloader.StreamDataLoader(dataset, sampler, options);
    }

    private static StreamSampler createSampler(StreamDataset dataset, DataLoaderOptions options) {
        long len = dataset.length();
        if (len > 0) return new StreamSampler(len);
        long batchSize = options.batch_size().get();
        return new StreamSampler(16L * batchSize);
    }

    public StreamSampler sampler() { return sampler; }

    @Override protected Pointer nativeLoader() { return nativeLoader; }

    @Override public FullDataLoaderOptions options() { return nativeLoader.options(); }

    @Override
    public DataLoaderIterator iterator() {
        return new StreamIterator(beginNative(), endNative(), stacked, emptyBatchLimit);
    }

    /** Iterator that tolerates empty batches returned by an exhausted stream. */
    private static final class StreamIterator extends DataLoaderIterator {
        private final long emptyBatchLimit;
        private long emptyRun = 0;
        private org.bytedeco.pytorch.data.ExampleVector pending;

        StreamIterator(ExampleVectorIterator begin, ExampleVectorIterator end,
                       boolean stacked, long emptyBatchLimit) {
            super(begin, end, stacked);
            this.emptyBatchLimit = emptyBatchLimit;
        }

        @Override
        public boolean hasNext() {
            while (pending == null && super.hasNext()) {
                org.bytedeco.pytorch.data.ExampleVector v = nativeIterator().multiply();
                if (v.size() > 0) {
                    emptyRun = 0;
                    pending = v;
                    return true;
                }
                emptyRun++;
                if (emptyRun >= emptyBatchLimit) {
                    finish();
                    return false;
                }
                nativeIterator().increment();
            }
            return pending != null;
        }

        @Override
        public DataBatch next() {
            if (!hasNext()) throw new java.util.NoSuchElementException("DataLoader exhausted");
            org.bytedeco.pytorch.data.ExampleVector v = pending;
            pending = null;
            long idx = batchIndex();
            // Materialise the batch BEFORE incrementing: multiply() returns a
            // @ByRef view into the C++ iterator's current batch, which is
            // invalidated by increment().
            DataBatch batch = DataBatch.fromNative(v, idx, isStacked());
            nativeIterator().increment();
            return batch;
        }
    }

    @Override protected ExampleVectorIterator beginNative() { return nativeLoader.begin(); }

    @Override protected ExampleVectorIterator endNative() { return nativeLoader.end(); }

    @Override protected void doJoin() { nativeLoader.join(); }

    @Override public void close() {
        try {
            super.close();
        } finally {
            if (ownsSampler && sampler != null && !sampler.isNull()) sampler.close();
            if (nativeLoader != null && !nativeLoader.isNull()) nativeLoader.close();
        }
    }
}
