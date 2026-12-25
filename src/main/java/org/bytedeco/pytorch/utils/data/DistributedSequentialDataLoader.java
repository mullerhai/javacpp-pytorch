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
import org.bytedeco.pytorch.data.sampler.DistributedSequentialSampler;

/**
 * Python-PyTorch-aligned distributed sequential {@code DataLoader}.
 *
 * <p>Wraps the native
 * {@link org.bytedeco.pytorch.data.dataloader.DistributedSequentialDataLoader}
 * with a {@link DistributedSequentialSampler} configured for
 * {@code numReplicas} / {@code rank}. Iteration uses standard Java
 * {@link Iterable}/{@link Iterator} over {@link DataLoaderIterator.DataBatch}.</p>
 */
public final class DistributedSequentialDataLoader extends DataLoader {

    private final org.bytedeco.pytorch.data.dataloader.DistributedSequentialDataLoader nativeLoader;
    private final DistributedSequentialSampler sampler;
    private final boolean ownsSampler;

    public DistributedSequentialDataLoader(Dataset dataset, long numReplicas, long rank, DataLoaderOptions options) {
        this(dataset, new DistributedSequentialSampler(dataset.length(), numReplicas, rank, true), options, true, true);
    }

    public DistributedSequentialDataLoader(Dataset dataset, long numReplicas, long rank, long batchSize) {
        this(dataset, numReplicas, rank, DataLoaderConfig.builder().batchSize(batchSize).build());
    }

    public static DistributedSequentialDataLoader of(Dataset dataset, long numReplicas, long rank, long batchSize) {
        return new DistributedSequentialDataLoader(dataset, numReplicas, rank, batchSize);
    }

    public DistributedSequentialDataLoader(Dataset dataset, DistributedSequentialSampler sampler,
                                           DataLoaderOptions options, boolean ownsSampler, boolean stacked) {
        super(options, stacked);
        if (dataset == null) throw new IllegalArgumentException("dataset == null");
        if (sampler == null) throw new IllegalArgumentException("sampler == null");
        this.sampler = sampler;
        this.ownsSampler = ownsSampler;
        this.nativeLoader =
                new org.bytedeco.pytorch.data.dataloader.DistributedSequentialDataLoader(dataset, sampler, options);
    }

    public DistributedSequentialSampler sampler() { return sampler; }

    @Override protected Pointer nativeLoader() { return nativeLoader; }

    @Override public FullDataLoaderOptions options() { return nativeLoader.options(); }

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
