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

import java.util.List;

/**
 * Java-idiomatic wrapper over {@link org.bytedeco.pytorch.data.datasets.StreamDataset}
 * for use with {@link StreamDataLoader}.
 *
 * <p>A stream dataset has no random access and optionally no known length. It
 * produces one batch per call to {@link #getBatch(long)} until exhausted
 * (return an empty list to signal end-of-stream):</p>
 *
 * <pre>{@code
 * class MyStream extends org.bytedeco.pytorch.utils.StreamDataset {
 *     @Override public long size() { return UNKNOWN_SIZE; }
 *     @Override public List<Dataset.Sample> getBatch(long batchSize) { ... }
 * }
 * }</pre>
 */
public abstract class StreamDataset extends org.bytedeco.pytorch.data.datasets.StreamDataset {

    /** Sentinel for unknown size (equivalent to C++ {@code std::nullopt}). */
    public static final long UNKNOWN_SIZE = -1L;

    /** Number of samples, or {@link #UNKNOWN_SIZE} when not known in advance. */
    public abstract long length();

    /** Returns up to {@code size} samples, or an empty list when exhausted. */
    public abstract List<Dataset.Sample> getBatch(long size);

    /** Native virtual size bridge. */
    @Override
    public SizeTOptional size() {
        long n = length();
        return n < 0 ? new SizeTOptional() : new SizeTOptional(n);
    }

    /** Native virtual batch bridge converting Java {@link Dataset.Sample}s to {@link ExampleVector}. */
    @Override
    public ExampleVector get_batch(@org.bytedeco.javacpp.annotation.Cast("size_t") long size) {
        List<Dataset.Sample> batch = getBatch(size);
        ExampleVector vector = new ExampleVector();
        if (batch != null) {
            for (Dataset.Sample s : batch) {
                vector.push_back(new Example(s.data(), s.target()));
            }
        }
        return vector;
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
}
