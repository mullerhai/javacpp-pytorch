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

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.Example;
import org.bytedeco.pytorch.data.ExampleVector;
import org.bytedeco.pytorch.data.ExampleVectorIterator;
import org.bytedeco.pytorch.global.torch;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;

/**
 * Java {@link Iterable}/{@link Iterator} wrapper over the C++
 * {@code torch::data::Iterator&lt;std::vector&lt;Example&gt;&gt;} returned by
 * {@code DataLoader::begin()} / {@code DataLoader::end()}.
 *
 * <p>C++ output iterators can only be incremented and dereferenced once, and
 * their lifetime is bound to the owning DataLoader. This wrapper hides
 * {@code begin()/end()/increment()/multiply()/equals()} completely and exposes
 * the standard Java for-each protocol with Python-PyTorch-like batches:</p>
 *
 * <pre>{@code
 * for (DataBatch batch : loader) {
 *     Tensor features = batch.data();   // stacked [B, ...]
 *     Tensor labels   = batch.target(); // stacked [B] or empty
 * }
 * }</pre>
 *
 * <p>Each {@link DataBatch} materialises the C++ {@link ExampleVector} into
 * stacked {@link Tensor}s (like Python {@code default_collate}) plus a Java
 * {@code List<Dataset.Sample>} for individual item access. Native tensors are
 * released when the batch is closed.</p>
 */
public class DataLoaderIterator implements Iterator<DataLoaderIterator.DataBatch>, AutoCloseable {

    protected final ExampleVectorIterator iterator;
    protected final ExampleVectorIterator end;
    protected final boolean stacked;
    protected boolean finished;
    private boolean closed;
    protected long batchIndex;

    DataLoaderIterator(ExampleVectorIterator iterator, ExampleVectorIterator end, boolean stacked) {
        this.iterator = iterator;
        this.end = end;
        this.stacked = stacked;
    }

    /**
     * @param stacked when true, {@code ExampleVector} is collapsed into a single
     *                stacked data/target tensor via {@code torch::stack}, matching
     *                Python {@code default_collate}; when false, samples stay as a
     *                Java list of individual tensors.
     */
    public static DataLoaderIterator of(ExampleVectorIterator begin, ExampleVectorIterator end, boolean stacked) {
        return new DataLoaderIterator(begin, end, stacked);
    }

    @Override
    public boolean hasNext() {
        if (closed || finished) return false;
        if (iterator.equals(end)) {
            finished = true;
            close();
            return false;
        }
        return true;
    }

    @Override
    public DataBatch next() {
        if (!hasNext()) throw new NoSuchElementException("DataLoader exhausted");
        ExampleVector vector = iterator.multiply();
        DataBatch batch = DataBatch.fromNative(vector, batchIndex++, stacked);
        iterator.increment();
        return batch;
    }

    /** Exposes the native C++ iterator for subclasses that need lookahead. */
    protected final ExampleVectorIterator nativeIterator() { return iterator; }

    /** Returns whether batches are collapsed via {@code torch::stack}. */
    protected final boolean isStacked() { return stacked; }

    /** Marks this iterator as exhausted and releases its native handles. */
    protected final void finish() { close(); }

    /** Number of batches yielded so far. */
    public long batchIndex() { return batchIndex; }

    /** Closes native iterator handles early (normally invoked on exhaustion). */
    @Override
    public void close() {
        if (closed) return;
        closed = true;
        finished = true;
        if (iterator != null) iterator.close();
        if (end != null && end != iterator) end.close();
    }

    /**
     * One Python-PyTorch-style batch: stacked feature/target tensors plus the
     * list of underlying samples. Implements {@link Iterable} over its samples.
     */
    public static final class DataBatch implements Iterable<Dataset.Sample>, AutoCloseable {
        private final List<Dataset.Sample> samples;
        private final Tensor data;
        private final Tensor target;
        private final long index;

        private DataBatch(List<Dataset.Sample> samples, Tensor data, Tensor target, long index) {
            this.samples = Collections.unmodifiableList(samples);
            this.data = data;
            this.target = target;
            this.index = index;
        }

        /** Converts a native {@link ExampleVector} into a Java batch. */
        public static DataBatch fromNative(ExampleVector vector, long index, boolean stacked) {
            int n = (int) vector.size();
            List<Dataset.Sample> samples = new ArrayList<>(n);
            Tensor[] datas = stacked ? new Tensor[n] : null;
            Tensor[] targets = stacked ? new Tensor[n] : null;
            try {
                for (int i = 0; i < n; i++) {
                    Example ex = vector.get(i);
                    // Clone so the Java batch owns its tensors; the native
                    // ExampleVector is invalidated when the C++ iterator advances.
                    Tensor d = ex.data().clone();
                    Tensor t = ex.target().clone();
                    samples.add(new Dataset.Sample(d, t));
                    if (stacked) {
                        datas[i] = d;
                        targets[i] = t;
                    }
                }
                Tensor stackedData = null;
                Tensor stackedTarget = null;
                if (stacked && n > 0) {
                    stackedData = stackTensors(datas, n);
                    Tensor firstTarget = targets[0];
                    if (firstTarget.defined() && firstTarget.numel() > 0) {
                        stackedTarget = stackTensors(targets, n);
                    } else {
                        stackedTarget = firstTarget;
                    }
                }
                return new DataBatch(samples, stackedData, stackedTarget, index);
            } catch (RuntimeException e) {
                for (Dataset.Sample s : samples) s.close();
                throw e;
            }
        }

        private static Tensor stackTensors(Tensor[] items, int n) {
            org.bytedeco.pytorch.TensorVector vector = new org.bytedeco.pytorch.TensorVector();
            try {
                vector.resize(n);
                for (int i = 0; i < n; i++) vector.put(i, items[i]);
                return torch.stack(vector, 0);
            } finally {
                vector.close();
            }
        }

        /** Stacked feature tensor ({@code [B, ...]}) when stacking is enabled, else null. */
        public Tensor data() { return data; }
        /** Stacked target tensor when stacking is enabled and targets exist, else null/empty. */
        public Tensor target() { return target; }
        /** Number of samples in this batch. */
        public int size() { return samples.size(); }
        /** Batch ordinal in the current epoch. */
        public long index() { return index; }
        /** Individual samples (each owns its native tensors). */
        public List<Dataset.Sample> samples() { return samples; }
        public Dataset.Sample get(int i) { return samples.get(i); }

        @Override
        public Iterator<Dataset.Sample> iterator() { return samples.iterator(); }

        @Override
        public void close() {
            for (Dataset.Sample s : samples) s.close();
            // stacked tensors are separate native allocations; close them too
            if (data != null && !data.isNull()) data.close();
            if (target != null && !target.isNull()) target.close();
        }
    }
}
