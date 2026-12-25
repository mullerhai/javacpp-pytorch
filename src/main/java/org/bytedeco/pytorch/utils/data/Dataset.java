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
import org.bytedeco.pytorch.c10.SizeTArrayRef;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.Example;
import org.bytedeco.pytorch.data.ExampleVector;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;

/**
 * Java-idiomatic, Python-PyTorch-aligned {@code Dataset} base class.
 *
 * <p>This class <b>extends</b> the JavaCPP-generated
 * {@link org.bytedeco.pytorch.data.Dataset} (which maps to
 * {@code javacpp::Dataset&lt;torch::Tensor, torch::Tensor&gt;}), so instances can be
 * passed directly to the generated C++ DataLoaders. Subclasses only need to
 * implement {@link #feature(long)} and {@link #length()} using plain Java types,
 * just like Python's {@code torch.utils.data.Dataset}:</p>
 *
 * <pre>{@code
 * class MyDataset extends org.bytedeco.pytorch.utils.data.Dataset {
 *     @Override public Tensor feature(long index) { ... }       // feature tensor
 *     @Override public Tensor target(long index) { ... }        // optional label
 *     @Override public long length() { return n; }              // -1 for unknown
 * }
 * // Python-style len(dataset) is size(); data[i] is item(i) / samples().
 * }</pre>
 *
 * <p>The native virtual {@code get(size_t)} / {@code size()} / {@code get_batch}
 * methods bridge to {@link #feature(long)}, {@link #target(long)} and
 * {@link #length()}. Override the native methods directly for full control.</p>
 */
public abstract class Dataset extends org.bytedeco.pytorch.data.Dataset {

    /** Sentinel for datasets with no known size (equivalent to C++ {@code std::nullopt}). */
    public static final long UNKNOWN_SIZE = -1L;

    /**
     * Returns the feature tensor at {@code index} (Python {@code dataset[i][0]}).
     * The caller takes ownership of the returned {@link Tensor}.
     */
    public abstract Tensor feature(long index);

    /**
     * Returns the number of samples, or {@link #UNKNOWN_SIZE} if unknown.
     * Mirrors Python {@code len(dataset)}.
     */
    public abstract long length();

    /**
     * Returns the target/label tensor at {@code index} (Python {@code dataset[i][1]}).
     * Defaults to an empty tensor for unsupervised / features-only datasets.
     * The caller takes ownership of the returned {@link Tensor}.
     */
    public Tensor target(long index) {
        return torch.empty(new long[0]);
    }

    /**
     * Python-style single-sample access: returns a Java {@link Sample} holding
     * {@link #feature(long)} and {@link #target(long)}.
     */
    public final Sample item(long index) {
        checkIndex(index);
        return new Sample(feature(index), target(index));
    }

    /**
     * Native virtual bridge invoked by C++ {@code StatelessDataLoader}.
     * Converts the Java {@link #feature(long)} / {@link #target(long)} pair into a
     * native {@link Example}. Subclasses can override to customise collation.
     */
    @Override
    public Example get(@org.bytedeco.javacpp.annotation.Cast("size_t") long index) {
        checkIndex(index);
        Tensor data = feature(index);
        Tensor target = target(index);
        return new Example(data, target);
    }

    /** Native virtual size bridge; {@link #UNKNOWN_SIZE} maps to {@code std::nullopt}. */
    @Override
    public SizeTOptional size() {
        long n = length();
        return n < 0 ? new SizeTOptional() : new SizeTOptional(n);
    }

    /**
     * Native virtual batch bridge: resolves native indices through
     * {@link #feature(long)} / {@link #target(long)} into an {@link ExampleVector}.
     */
    @Override
    public ExampleVector get_batch(SizeTArrayRef indices) {
        ExampleVector vector = new ExampleVector();
        for (long i = 0; i < indices.size(); i++) {
            long index = indices.get(i);
            vector.push_back(new Example(feature(index), target(index)));
        }
        return vector;
    }

    /**
     * Java-style batch access: returns {@code batchSize} {@link Sample}s starting
     * at {@code offset} (no native call involved).
     */
    public List<Sample> getBatch(long offset, int batchSize) {
        checkIndex(offset);
        long n = length();
        int count = n >= 0 ? (int) Math.min(batchSize, n - offset) : batchSize;
        if (count < 0) count = 0;
        List<Sample> out = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            out.add(item(offset + i));
        }
        return out;
    }

    /**
     * Returns a Java {@link Iterable} over every {@link Sample}.
     * Mirrors Python {@code for data, target in dataset}.
     */
    public Iterable<Sample> samples() {
        final long n = length();
        return () -> new Iterator<Sample>() {
            private long cursor = 0;
            @Override public boolean hasNext() { return n < 0 || cursor < n; }
            @Override public Sample next() {
                if (!hasNext()) throw new NoSuchElementException();
                return item(cursor++);
            }
        };
    }

    /** Convenience alias for {@link #samples()} so datasets work in for-each loops. */
    public final Iterator<Sample> iterator() {
        return samples().iterator();
    }

    protected final void checkIndex(long index) {
        if (index < 0) {
            throw new IndexOutOfBoundsException("Negative dataset index: " + index);
        }
        long n = length();
        if (n >= 0 && index >= n) {
            throw new IndexOutOfBoundsException("Index " + index + " out of bounds for size " + n);
        }
    }

    /** Immutable Java pair of feature and target tensors for one sample. */
    public static final class Sample implements AutoCloseable {
        private final Tensor data;
        private final Tensor target;

        public Sample(Tensor data, Tensor target) {
            this.data = data;
            this.target = target;
        }

        public Tensor data() { return data; }
        public Tensor target() { return target; }
        public Tensor feature() { return data; }
        public Tensor label() { return target; }

        @Override
        public void close() {
            if (data != null) data.close();
            if (target != null) target.close();
        }

        @Override
        public String toString() {
            return "Sample{data=" + data + ", target=" + target + "}";
        }
    }

    /** Java batch of samples (stacked or individual), mirroring Python's collate output. */
    public static final class Batch implements Iterable<Sample>, AutoCloseable {
        private final List<Sample> samples;
        private final Tensor data;
        private final Tensor target;

        public Batch(List<Sample> samples, Tensor data, Tensor target) {
            this.samples = Collections.unmodifiableList(new ArrayList<>(samples));
            this.data = data;
            this.target = target;
        }

        public int size() { return samples.size(); }
        public List<Sample> samples() { return samples; }
        public Tensor data() { return data; }
        public Tensor target() { return target; }
        public Sample get(int i) { return samples.get(i); }

        @Override
        public Iterator<Sample> iterator() { return samples.iterator(); }

        @Override
        public void close() {
            for (Sample s : samples) s.close();
            if (data != null) data.close();
            if (target != null) target.close();
        }
    }
}
