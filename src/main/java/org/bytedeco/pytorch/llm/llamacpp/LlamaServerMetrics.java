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

/**
 * ★ Live counters for a llama.cpp deployment.
 *
 * <p>Every number here is measured, never estimated. The enterprise
 * dashboards and the load tests both read from this object, so the
 * reported throughput always matches what the server actually did.</p>
 *
 * <h2>★ What the counters mean</h2>
 * <ul>
 *   <li>{@link #requestCount()} — completed requests.</li>
 *   <li>{@link #promptTokens()} / {@link #completionTokens()} — the token
 *       ledger. Aggregate throughput is
 *       {@code (prompt + completion) / elapsedSeconds}.</li>
 *   <li>{@link #ttftNanos()} — a reservoir of time-to-first-token samples.
 *       Under a concurrency burst the <b>median</b> of this reservoir is
 *       the number that matters: the mean is dominated by the requests
 *       that queued longest, and the p99 is dominated by outliers.</li>
 * </ul>
 */
public final class LlamaServerMetrics {

    private final AtomicLong requests = new AtomicLong();
    private final AtomicLong errors = new AtomicLong();
    private final AtomicLong promptTokens = new AtomicLong();
    private final AtomicLong completionTokens = new AtomicLong();
    private final AtomicLong inFlight = new AtomicLong();
    private final AtomicLong rejected = new AtomicLong();
    private final AtomicLong startedAtNanos = new AtomicLong(System.nanoTime());

    /**
     * ★ A bounded reservoir of time-to-first-token samples.
     *
     * <p>Bounded on purpose: under a sustained load an unbounded list would
     * grow without limit and eventually dominate the heap. The reservoir
     * keeps the most recent {@code capacity} samples, which is what a
     * latency dashboard wants anyway.</p>
     */
    private static final int TTFT_CAPACITY = 4096;
    private final long[] ttftNanos = new long[TTFT_CAPACITY];
    private int ttftCount;
    private int ttftNext;
    private final Object ttftLock = new Object();

    /** A request entered the server. */
    public void onRequestStart() {
        inFlight.incrementAndGet();
    }

    /** A request finished successfully. */
    public void onRequestEnd(long promptTok, long completionTok, long ttftNanosSample) {
        inFlight.decrementAndGet();
        requests.incrementAndGet();
        if (promptTok > 0) promptTokens.addAndGet(promptTok);
        if (completionTok > 0) completionTokens.addAndGet(completionTok);
        if (ttftNanosSample > 0) {
            synchronized (ttftLock) {
                ttftNanos[ttftNext] = ttftNanosSample;
                ttftNext = (ttftNext + 1) % TTFT_CAPACITY;
                if (ttftCount < TTFT_CAPACITY) ttftCount++;
            }
        }
    }

    /** A request failed. */
    public void onRequestError() {
        inFlight.decrementAndGet();
        errors.incrementAndGet();
    }

    /** A request was shed by the admission controller. */
    public void onRequestRejected() {
        rejected.incrementAndGet();
    }

    public long requestCount() { return requests.get(); }
    public long errorCount() { return errors.get(); }
    public long rejectedCount() { return rejected.get(); }
    public long inFlight() { return inFlight.get(); }
    public long promptTokens() { return promptTokens.get(); }
    public long completionTokens() { return completionTokens.get(); }

    /** Seconds since the metrics object was created. */
    public double elapsedSeconds() {
        return (System.nanoTime() - startedAtNanos.get()) / 1e9;
    }

    /**
     * Aggregate token throughput (prompt + completion) in tokens per second.
     */
    public double tokensPerSecond() {
        double s = elapsedSeconds();
        if (s <= 0) return 0.0;
        return (promptTokens.get() + completionTokens.get()) / s;
    }

    /**
     * The median time-to-first-token in milliseconds, or {@code 0} when no
     * sample was recorded yet.
     */
    public double medianTtftMs() {
        long[] copy;
        int n;
        synchronized (ttftLock) {
            if (ttftCount == 0) return 0.0;
            copy = new long[ttftCount];
            System.arraycopy(ttftNanos, 0, copy, 0, ttftCount);
            n = ttftCount;
        }
        java.util.Arrays.sort(copy);
        return copy[n / 2] / 1e6;
    }

    /** The p95 time-to-first-token in milliseconds. */
    public double p95TtftMs() {
        long[] copy;
        int n;
        synchronized (ttftLock) {
            if (ttftCount == 0) return 0.0;
            copy = new long[ttftCount];
            System.arraycopy(ttftNanos, 0, copy, 0, ttftCount);
            n = ttftCount;
        }
        java.util.Arrays.sort(copy);
        return copy[Math.min(n - 1, (int) (n * 0.95))] / 1e6;
    }

    /** A snapshot suitable for a JSON metrics endpoint. */
    public java.util.Map<String, Object> toMap() {
        java.util.Map<String, Object> m = new java.util.LinkedHashMap<>();
        m.put("requests_total", requests.get());
        m.put("errors_total", errors.get());
        m.put("rejected_total", rejected.get());
        m.put("in_flight", inFlight.get());
        m.put("prompt_tokens_total", promptTokens.get());
        m.put("completion_tokens_total", completionTokens.get());
        m.put("tokens_per_second", tokensPerSecond());
        m.put("ttft_median_ms", medianTtftMs());
        m.put("ttft_p95_ms", p95TtftMs());
        m.put("uptime_seconds", elapsedSeconds());
        return m;
    }
}
