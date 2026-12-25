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

import org.bytedeco.pytorch.data.options.DataLoaderOptions;
import org.bytedeco.pytorch.data.options.FullDataLoaderOptions;

/**
 * Fluent builder for {@link DataLoaderOptions}, exposing Python-PyTorch-style
 * knobs while producing the native options object required by the generated
 * {@code *DataLoader} constructors.
 *
 * <pre>{@code
 * DataLoaderOptions opts = DataLoaderConfig.builder()
 *     .batchSize(64)
 *     .workers(4)
 *     .dropLast(true)
 *     .enforceOrdering(false)
 *     .build();
 * }</pre>
 */
public final class DataLoaderConfig {

    private long batchSize = 1;
    private long workers = 0;
    private Long maxJobs = null;
    private Long timeoutMs = null;
    private boolean enforceOrdering = true;
    private boolean dropLast = false;

    private DataLoaderConfig() { }

    public static DataLoaderConfig builder() { return new DataLoaderConfig(); }

    public DataLoaderConfig batchSize(long batchSize) {
        if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be > 0");
        this.batchSize = batchSize;
        return this;
    }

    public DataLoaderConfig workers(long workers) {
        if (workers < 0) throw new IllegalArgumentException("workers must be >= 0");
        this.workers = workers;
        return this;
    }

    public DataLoaderConfig maxJobs(Long maxJobs) {
        if (maxJobs != null && maxJobs <= 0) throw new IllegalArgumentException("maxJobs must be > 0");
        this.maxJobs = maxJobs;
        return this;
    }

    public DataLoaderConfig timeoutMs(Long timeoutMs) {
        if (timeoutMs != null && timeoutMs < 0) throw new IllegalArgumentException("timeoutMs must be >= 0");
        this.timeoutMs = timeoutMs;
        return this;
    }

    public DataLoaderConfig enforceOrdering(boolean enforceOrdering) {
        this.enforceOrdering = enforceOrdering;
        return this;
    }

    public DataLoaderConfig dropLast(boolean dropLast) {
        this.dropLast = dropLast;
        return this;
    }

    public long batchSize() { return batchSize; }
    public long workers() { return workers; }
    public Long maxJobs() { return maxJobs; }
    public Long timeoutMs() { return timeoutMs; }
    public boolean enforceOrdering() { return enforceOrdering; }
    public boolean dropLast() { return dropLast; }

    /** Builds a fresh native {@link DataLoaderOptions} (caller owns the native memory). */
    public DataLoaderOptions build() {
        DataLoaderOptions options = new DataLoaderOptions()
                .batch_size(batchSize)
                .workers(workers)
                .enforce_ordering(enforceOrdering)
                .drop_last(dropLast);
        if (maxJobs != null) {
            options.max_jobs(new org.bytedeco.pytorch.SizeTOptional(maxJobs));
        }
        if (timeoutMs != null) {
            options.timeout(new org.bytedeco.javacpp.chrono.Milliseconds(timeoutMs));
        }
        return options;
    }

    /** Describes native {@link FullDataLoaderOptions} for diagnostics. */
    public static String describe(FullDataLoaderOptions options) {
        return options == null ? "null" : options.toString();
    }
}
