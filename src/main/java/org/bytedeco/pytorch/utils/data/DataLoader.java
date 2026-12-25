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
import org.bytedeco.pytorch.data.options.FullDataLoaderOptions;
import org.bytedeco.pytorch.data.options.DataLoaderOptions;

/**
 * Common Java-side base for the six PyTorch-aligned DataLoader wrappers.
 *
 * <p>Each concrete subclass delegates sampling, batching, optional worker
 * threads, and prefetching to its native C++
 * {@code torch::data::DataLoaderBase} counterpart, but replaces the C++
 * {@code begin()/end()/increment()/multiply()} protocol with Java
 * {@link Iterable}/{@link Iterator} over {@link DataLoaderIterator.DataBatch}.</p>
 *
 * <pre>{@code
 * MyDataset ds = new MyDataset(1000);
 * try (RandomDataLoader loader = RandomDataLoader.of(ds, 32)) {
 *     for (DataLoaderIterator.DataBatch batch : loader) {
 *         Tensor x = batch.data();
 *         Tensor y = batch.target();
 *         ...
 *     }
 * }
 * }</pre>
 */
public abstract class DataLoader implements Iterable<DataLoaderIterator.DataBatch>, AutoCloseable {

    protected final DataLoaderOptions options;
    protected final boolean stacked;
    private boolean joined;

    protected DataLoader(DataLoaderOptions options, boolean stacked) {
        this.options = options;
        this.stacked = stacked;
    }

    /** Returns the native C++ loader object so callers can access advanced features. */
    protected abstract Pointer nativeLoader();

    /** Returns the effective native options configured for this loader. */
    public abstract FullDataLoaderOptions options();

    /** Closes a batch previously yielded by the iterator. */
    public static void closeBatch(DataLoaderIterator.DataBatch batch) {
        if (batch != null) batch.close();
    }

    @Override
    public DataLoaderIterator iterator() {
        return DataLoaderIterator.of(beginNative(), endNative(), stacked);
    }

    /** Returns the C++ {@code begin()} iterator (exposed for advanced interop). */
    protected abstract org.bytedeco.pytorch.data.ExampleVectorIterator beginNative();

    /** Returns the C++ sentinel {@code end()} iterator. */
    protected abstract org.bytedeco.pytorch.data.ExampleVectorIterator endNative();

    /** Joins the C++ DataLoader's worker threads and drains internal queues. */
    public void join() {
        if (joined) return;
        joined = true;
        doJoin();
    }

    protected abstract void doJoin();

    @Override
    public void close() {
        join();
        if (options != null && !options.isNull()) options.close();
    }

    /** Effective batch size from the native options. */
    public long batchSize() {
        FullDataLoaderOptions o = options();
        return o == null ? -1 : o.batch_size();
    }
}
