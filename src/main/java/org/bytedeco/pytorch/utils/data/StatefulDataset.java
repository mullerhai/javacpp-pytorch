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

import org.bytedeco.pytorch.SizeTOptional;
import org.bytedeco.pytorch.data.Example;
import org.bytedeco.pytorch.data.ExampleVector;
import org.bytedeco.pytorch.data.ExampleVectorOptional;
import org.bytedeco.pytorch.serialize.InputArchive;
import org.bytedeco.pytorch.serialize.OutputArchive;

import java.util.List;

/**
 * Java-idiomatic wrapper over {@link org.bytedeco.pytorch.data.datasets.StatefulDataset}
 * for use with {@link StatefulDataLoader}.
 *
 * <p>Unlike {@link Dataset}, a stateful dataset produces whole batches via
 * {@link #getBatch(long)} and maintains an internal cursor that is rewound by
 * {@link #reset()} at the start of each epoch:</p>
 *
 * <pre>{@code
 * class MyStateful extends org.bytedeco.pytorch.utils.StatefulDataset {
 *     long cursor = 0;
 *     @Override public long size() { return n; }
 *     @Override public void reset() { cursor = 0; }
 *     @Override public List<Dataset.Sample> getBatch(long size) { ... }
 * }
 * }</pre>
 *
 * <p>{@code reset()}, {@code save(OutputArchive)} and {@code load(InputArchive)}
 * are declared here with Java bodies so subclasses override plain Java methods
 * while JavaCPP's native virtual dispatch still reaches them.</p>
 */
public abstract class StatefulDataset extends org.bytedeco.pytorch.data.datasets.StatefulDataset {

    /** Sentinel for unknown size (equivalent to C++ {@code std::nullopt}). */
    public static final long UNKNOWN_SIZE = -1L;

    /** Number of samples, or {@link #UNKNOWN_SIZE} when not known in advance. */
    public abstract long length();

    /** Returns up to {@code size} samples, or an empty list when exhausted. */
    public abstract List<Dataset.Sample> getBatch(long size);

    @Override
    public abstract void reset();

    /** Optional checkpoint hook; no-op by default. */
    @Override
    public void save(OutputArchive archive) { }

    /** Optional checkpoint hook; no-op by default. */
    @Override
    public void load(InputArchive archive) { }

    /** Native virtual size bridge. */
    @Override
    public SizeTOptional size() {
        long n = length();
        return n < 0 ? new SizeTOptional() : new SizeTOptional(n);
    }

    /** Native virtual batch bridge converting Java {@link Dataset.Sample}s to {@link ExampleVector}. */
    @Override
    public ExampleVectorOptional get_batch(@org.bytedeco.javacpp.annotation.Cast("size_t") long size) {
        List<Dataset.Sample> batch = getBatch(size);
        if (batch == null || batch.isEmpty()) return new ExampleVectorOptional();
        ExampleVector vector = new ExampleVector();
        for (Dataset.Sample s : batch) {
            vector.push_back(new Example(s.data(), s.target()));
        }
        return new ExampleVectorOptional(vector);
    }

    /** Convert a native {@link ExampleVector} into Java {@link Dataset.Sample}s. */
    protected static List<Dataset.Sample> toJavaSamples(ExampleVector vector) {
        if (vector == null || vector.empty()) return java.util.Collections.emptyList();
        List<Dataset.Sample> out = new java.util.ArrayList<>((int) vector.size());
        for (long i = 0; i < vector.size(); i++) {
            Example ex = vector.get(i);
            out.add(new Dataset.Sample(ex.data(), ex.target()));
        }
        return out;
    }

    /** Validate a positive batch request. */
    protected static void requirePositive(long batchSize) {
        if (batchSize <= 0) {
            throw new IllegalArgumentException("batch size must be > 0: " + batchSize);
        }
    }
}
