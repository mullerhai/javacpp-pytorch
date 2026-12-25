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
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

/**
 * ★ The admission controller — the gate in front of the engine.
 *
 * <h2>★ Why a gate is mandatory</h2>
 * <p>"A million concurrent requests" is not a free lunch: at some point the
 * number of in-flight requests exceeds what the machine can hold, and the
 * failure mode without a gate is a <b>collapse</b>:</p>
 * <ul>
 *   <li>every request holds a KV cache reservation, so the working set
 *       outgrows RAM and the server starts swapping or gets OOM-killed;</li>
 *   <li>the queue grows without bound, so latency climbs linearly and the
 *       service answers long after the client gave up;</li>
 *   <li>admission cost is paid by every connection, including the ones
 *       that will be rejected — so the overload makes the collapse
 *       faster.</li>
 * </ul>
 *
 * <p>This controller turns overload into a <b>bounded</b> degradation:
 * requests beyond the limit wait in a FIFO queue up to a deadline, and
 * past that they are rejected with a clear error instead of being
 * silently queued until the server dies.</p>
 *
 * <h2>★ The three limits</h2>
 * <ul>
 *   <li><b>maxConcurrent</b> — how many requests may be in the engine at
 *       once. This should match the engine's slot count
 *       ({@link LlamaRuntimeConfig#parallelSlots()}); more than that only
 *       adds queueing delay.</li>
 *   <li><b>maxQueue</b> — how many requests may wait. A bounded queue
 *       keeps the latency tail flat: once the queue is full, new
 *       requests fail fast (fast-fail beats slow-fail).</li>
 *   <li><b>queueTimeout</b> — how long a queued request may wait before it
 *       is rejected. Without it, a request can sit in the queue long
 *       after its client has disconnected.</li>
 * </ul>
 *
 * <h2>Fairness</h2>
 * <p>Admission is strictly FIFO. A burst of one client must not be able
 * to starve another client's request — otherwise the p99 latency of the
 * unlucky client grows without bound while the average looks fine.</p>
 */
public final class LlamaAdmissionController {

    private final ReentrantLock lock = new ReentrantLock(true); // fair = FIFO
    private final Condition slotAvailable = lock.newCondition();

    private final int maxConcurrent;
    private final int maxQueue;
    private final long queueTimeoutNanos;

    private int active;
    private int queued;
    private final AtomicLong admitted = new AtomicLong();
    private final AtomicLong rejected = new AtomicLong();
    private final AtomicLong timedOut = new AtomicLong();

    public LlamaAdmissionController(int maxConcurrent, int maxQueue, long queueTimeoutMs) {
        this.maxConcurrent = Math.max(1, maxConcurrent);
        this.maxQueue = Math.max(0, maxQueue);
        this.queueTimeoutNanos = Math.max(0L, queueTimeoutMs) * 1_000_000L;
    }

    /** Builds a controller from a runtime configuration. */
    public static LlamaAdmissionController from(LlamaRuntimeConfig config) {
        int slots = Math.max(1, config.parallelSlots());
        // The queue is sized so that a burst has somewhere to go, but the
        // admission window stays bounded.
        int queue = Math.max(64, slots * 16);
        return new LlamaAdmissionController(slots, queue, 30_000L);
    }

    /**
     * Acquires an admission slot, blocking up to the queue timeout.
     *
     * @throws LlamaOverloadedException when the request is rejected
     */
    public void acquire() throws LlamaOverloadedException {
        long deadline = System.nanoTime() + queueTimeoutNanos;
        lock.lock();
        try {
            if (active < maxConcurrent) {
                active++;
                admitted.incrementAndGet();
                return;
            }
            if (queued >= maxQueue) {
                rejected.incrementAndGet();
                throw new LlamaOverloadedException(
                        "admission queue is full (" + maxQueue + " waiting, "
                                + maxConcurrent + " running)");
            }
            queued++;
            try {
                while (active >= maxConcurrent) {
                    long remaining = deadline - System.nanoTime();
                    if (remaining <= 0) {
                        timedOut.incrementAndGet();
                        rejected.incrementAndGet();
                        throw new LlamaOverloadedException(
                                "admission timed out after "
                                        + (queueTimeoutNanos / 1_000_000L) + " ms");
                    }
                    slotAvailable.awaitNanos(remaining);
                }
                active++;
                admitted.incrementAndGet();
            } finally {
                queued--;
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            rejected.incrementAndGet();
            throw new LlamaOverloadedException("interrupted while waiting for admission");
        } finally {
            lock.unlock();
        }
    }

    /** Releases an admission slot. */
    public void release() {
        lock.lock();
        try {
            if (active > 0) active--;
            slotAvailable.signal();
        } finally {
            lock.unlock();
        }
    }

    /** Runs {@code body} while holding an admission slot. */
    public <T> T call(java.util.concurrent.Callable<T> body) throws Exception {
        acquire();
        try {
            return body.call();
        } finally {
            release();
        }
    }

    public int activeCount() {
        lock.lock();
        try {
            return active;
        } finally {
            lock.unlock();
        }
    }

    public int queuedCount() {
        lock.lock();
        try {
            return queued;
        } finally {
            lock.unlock();
        }
    }

    public long admittedCount() { return admitted.get(); }
    public long rejectedCount() { return rejected.get(); }
    public long timedOutCount() { return timedOut.get(); }

    public java.util.Map<String, Object> toMap() {
        java.util.Map<String, Object> m = new java.util.LinkedHashMap<>();
        m.put("active", activeCount());
        m.put("queued", queuedCount());
        m.put("max_concurrent", maxConcurrent);
        m.put("max_queue", maxQueue);
        m.put("admitted_total", admitted.get());
        m.put("rejected_total", rejected.get());
        m.put("timed_out_total", timedOut.get());
        return m;
    }

    /** Thrown when the server cannot admit a request. */
    public static final class LlamaOverloadedException extends RuntimeException {
        public LlamaOverloadedException(String message) {
            super(message);
        }
    }
}
