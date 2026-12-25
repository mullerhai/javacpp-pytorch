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
package org.bytedeco.pytorch.llm.llamafactory.api;

import java.util.concurrent.atomic.AtomicLong;

/**
 * A token-bucket rate limiter (LF-8).
 *
 * <p>The server previously had no rate limiting at all: every request was
 * accepted and forwarded to the generation worker, where it queued on the
 * worker semaphore. Under a burst the queue grew without bound and the
 * server's latency became unbounded — a client could starve every other
 * client by holding the queue.</p>
 *
 * <p>The bucket holds {@code capacity} tokens and refills at
 * {@code refillPerSecond}. A request consumes one token; when the bucket is
 * empty the request is rejected with HTTP 429 and the {@code Retry-After}
 * header tells the client how long to wait.</p>
 *
 * <p>Implementation note: the bucket is guarded by the class monitor and the
 * refill is computed lazily from the elapsed time, so there is no background
 * timer thread to leak.</p>
 */
public final class TokenBucketRateLimiter {
    /** The default capacity (the burst size). */
    public static final double DEFAULT_CAPACITY = 60.0;
    /** The default refill rate (requests per second). */
    public static final double DEFAULT_REFILL_PER_SECOND = 10.0;

    private final double capacity;
    private final double refillPerSecond;
    private double tokens;
    private long lastRefillNanos;
    private final AtomicLong rejected = new AtomicLong();
    private final AtomicLong allowed = new AtomicLong();

    public TokenBucketRateLimiter(double capacity, double refillPerSecond) {
        if (capacity <= 0) throw new IllegalArgumentException("capacity must be > 0");
        if (refillPerSecond <= 0) throw new IllegalArgumentException("refill rate must be > 0");
        this.capacity = capacity;
        this.refillPerSecond = refillPerSecond;
        this.tokens = capacity;
        this.lastRefillNanos = System.nanoTime();
    }

    /** A limiter that never rejects. */
    public static TokenBucketRateLimiter unlimited() {
        return new TokenBucketRateLimiter(Double.MAX_VALUE / 4, Double.MAX_VALUE / 4);
    }

    /** The default limiter: a burst of 60, refilling at 10/s. */
    public static TokenBucketRateLimiter defaultLimiter() {
        return new TokenBucketRateLimiter(DEFAULT_CAPACITY, DEFAULT_REFILL_PER_SECOND);
    }

    /**
     * Attempts to consume one token.
     *
     * @return true when the request may proceed
     */
    public synchronized boolean tryAcquire() {
        refill();
        if (tokens >= 1.0) {
            tokens -= 1.0;
            allowed.incrementAndGet();
            return true;
        }
        rejected.incrementAndGet();
        return false;
    }

    /**
     * The number of seconds the caller should wait before retrying.
     *
     * <p>Computed from the time needed to accumulate one token.</p>
     */
    public synchronized double retryAfterSeconds() {
        if (tokens >= 1.0) return 0.0;
        return (1.0 - tokens) / refillPerSecond;
    }

    private void refill() {
        long now = System.nanoTime();
        double elapsedSeconds = (now - lastRefillNanos) / 1_000_000_000.0;
        if (elapsedSeconds > 0) {
            tokens = Math.min(capacity, tokens + elapsedSeconds * refillPerSecond);
            lastRefillNanos = now;
        }
    }

    /** The number of tokens currently in the bucket. */
    public synchronized double available() {
        refill();
        return tokens;
    }

    /** The number of rejected requests. */
    public long rejectedCount() { return rejected.get(); }
    /** The number of allowed requests. */
    public long allowedCount() { return allowed.get(); }

    /** The bucket capacity. */
    public double capacity() { return capacity; }
    /** The refill rate in tokens per second. */
    public double refillPerSecond() { return refillPerSecond; }
}
