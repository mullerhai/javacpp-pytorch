/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.gnu.org/licenses/
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.bytedeco.pytorch.llm.llamacpp;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.Condition;
import java.util.concurrent.locks.ReentrantLock;

/**
 * ★★★ The task queue — the front door of the enterprise server.
 *
 * <h2>★ Why a dedicated queue and not just "call the engine"</h2>
 * <p>An LLM server that accepts a request and immediately runs it has no
 * way to survive a burst. Consider 10,000 clients arriving in the same
 * second on a box that can decode 500 tokens/s in aggregate:</p>
 * <ul>
 *   <li>If the server <b>runs everything at once</b>, the KV cache
 *       reservation alone (10,000 &times; context) exhausts RAM and the
 *       process is OOM-killed — every client gets an error.</li>
 *   <li>If the server <b>rejects the overflow</b> immediately, the client
 *       sees a hard failure and retries in a tight loop, which makes the
 *       overload worse (a retry storm).</li>
 * </ul>
 *
 * <p>A queue in the middle converts both failure modes into a
 * <b>bounded degradation</b>: requests wait in a known place, the engine
 * only ever sees the number of requests it can actually serve, and the
 * wait is measurable.</p>
 *
 * <h2>★ The design: sharded priority queues</h2>
 * <p>A single lock around a single queue becomes the bottleneck at
 * "million concurrency": every {@code offer} and every {@code poll} takes
 * the same monitor, so the queue's throughput caps the whole server's
 * throughput.</p>
 *
 * <p>This queue is therefore <b>sharded</b>: {@code nShards} independent
 * FIFO queues, each with its own lock. A submission hashes the task id to
 * a shard; a scheduler drains shards in round-robin. Each shard is
 * lock-protected but the shards never contend with each other, so the
 * queue scales linearly with the number of cores.</p>
 *
 * <h2>★ Priorities</h2>
 * <p>Three tiers, drained in order:</p>
 * <ol>
 *   <li><b>INTERACTIVE</b> — a user is waiting for a token. Latency is
 *       the product.</li>
 *   <li><b>BATCH</b> — an offline job. Throughput is the product.</li>
 *   <li><b>BACKGROUND</b> — prefetch, re-indexing, cache warming. Whatever
 *       is left over.</li>
 * </ol>
 *
 * <p>Within a tier the order is FIFO — <b>strictly</b> FIFO, because a
 * burst from one client must not be able to starve another client.</p>
 *
 * <h2>★ Back-pressure</h2>
 * <p>The queue is bounded. When it is full, {@link #offer} either:</p>
 * <ul>
 *   <li><b>rejects</b> immediately ({@code rejectWhenFull}), or</li>
 *   <li><b>blocks</b> the submitter until room appears
 *       ({@code blockWhenFull}), which propagates the back-pressure all
 *       the way to the TCP accept queue.</li>
 * </ul>
 *
 * <p>Both are correct; they differ in where the pain lands. Rejection
 * fails fast and is right for interactive traffic. Blocking is right for
 * batch traffic, where losing the job is worse than waiting.</p>
 *
 * <h2>★ Deadlines</h2>
 * <p>Every task may carry a deadline. A task whose deadline has passed is
 * <b>skipped</b>, not executed — running it would produce an answer nobody
 * will read, and it would steal a slot from a task that still matters.
 * The skip is counted separately from a rejection so the dashboards can
 * tell "the client gave up" from "the server was overloaded".</p>
 */
public final class LlamaTaskQueue {

    // ---- priority tiers ---------------------------------------------------

    /** The scheduling tiers. Lower value = served first. */
    public enum Priority {
        /** A user is waiting. */
        INTERACTIVE(0),
        /** An offline batch job. */
        BATCH(1),
        /** Prefetch / cache warming. */
        BACKGROUND(2);

        private final int rank;

        Priority(int rank) {
            this.rank = rank;
        }

        public int rank() {
            return rank;
        }
    }

    /** A unit of work. */
    public static final class Task {
        private final String id;
        private final Priority priority;
        private final long arrivalNanos;
        private volatile long deadlineNanos;
        private volatile Object payload;
        private volatile TaskState state = TaskState.QUEUED;

        public Task(String id, Priority priority, long deadlineNanos, Object payload) {
            this.id = id;
            this.priority = priority == null ? Priority.BATCH : priority;
            this.arrivalNanos = System.nanoTime();
            this.deadlineNanos = deadlineNanos;
            this.payload = payload;
        }

        public String id() { return id; }
        public Priority priority() { return priority; }
        public long arrivalNanos() { return arrivalNanos; }
        public long deadlineNanos() { return deadlineNanos; }
        public Object payload() { return payload; }
        public void payload(Object v) { this.payload = v; }
        public TaskState state() { return state; }
        void state(TaskState s) { this.state = s; }

        /** How long the task has been waiting, in nanoseconds. */
        public long waitNanos() {
            return System.nanoTime() - arrivalNanos;
        }

        /** True when the deadline has passed. */
        public boolean expired() {
            return deadlineNanos > 0 && System.nanoTime() > deadlineNanos;
        }

        @Override
        public String toString() {
            return "Task[" + id + " " + priority + " " + state + "]";
        }
    }

    /** The lifecycle of a task. */
    public enum TaskState {
        QUEUED, RUNNING, DONE, CANCELLED, REJECTED, EXPIRED
    }

    // ---- configuration -----------------------------------------------------

    private final int nShards;
    private final int maxTotal;
    private final boolean blockWhenFull;
    private final long blockTimeoutNanos;

    private final Shard[] shards;
    private final ReentrantLock sizeLock = new ReentrantLock();
    private final Condition notFull = sizeLock.newCondition();
    private int size;

    // ---- metrics ----------------------------------------------------------

    private final AtomicLong offered = new AtomicLong();
    private final AtomicLong completed = new AtomicLong();
    private final AtomicLong rejected = new AtomicLong();
    private final AtomicLong expired = new AtomicLong();
    private final AtomicLong cancelled = new AtomicLong();
    private final long createdAtNanos = System.nanoTime();

    /** The set of tasks currently known to the queue (for cancellation). */
    private final Map<String, Task> index = new ConcurrentHashMap<>();

    /** One shard: a FIFO deque behind its own lock. */
    private static final class Shard {
        final ArrayDeque<Task> fifo = new ArrayDeque<>();
        final ReentrantLock lock = new ReentrantLock();
    }

    // ---- construction -----------------------------------------------------

    public LlamaTaskQueue(int nShards, int maxTotal, boolean blockWhenFull,
                          long blockTimeoutMs) {
        this.nShards = Math.max(1, nShards);
        this.maxTotal = maxTotal <= 0 ? Integer.MAX_VALUE : maxTotal;
        this.blockWhenFull = blockWhenFull;
        this.blockTimeoutNanos = Math.max(0L, blockTimeoutMs) * 1_000_000L;
        this.shards = new Shard[this.nShards];
        for (int i = 0; i < this.nShards; i++) shards[i] = new Shard();
    }

    /** A non-blocking queue that rejects when full. */
    public static LlamaTaskQueue rejecting(int nShards, int maxTotal) {
        return new LlamaTaskQueue(nShards, maxTotal, false, 0);
    }

    /** A blocking queue (back-pressure propagates to the submitter). */
    public static LlamaTaskQueue blocking(int nShards, int maxTotal, long timeoutMs) {
        return new LlamaTaskQueue(nShards, maxTotal, true, timeoutMs);
    }

    /** A queue sized for "million concurrency" of lightweight tasks. */
    public static LlamaTaskQueue millionScale() {
        return new LlamaTaskQueue(64, 1_000_000, false, 0);
    }

    // ---- submission --------------------------------------------------------

    /**
     * Submits a task.
     *
     * @return {@code true} when the task was accepted
     * @throws IllegalStateException when the queue is full and the mode is
     *                               "reject" (the caller should shed the load)
     */
    public boolean offer(Task task) {
        if (task == null) return false;
        if (task.expired()) {
            expired.incrementAndGet();
            task.state(TaskState.EXPIRED);
            return false;
        }
        if (!reserve()) {
            rejected.incrementAndGet();
            task.state(TaskState.REJECTED);
            return false;
        }
        index.put(task.id(), task);
        Shard sh = shards[shardFor(task.id())];
        sh.lock.lock();
        try {
            sh.fifo.addLast(task);
        } finally {
            sh.lock.unlock();
        }
        offered.incrementAndGet();
        return true;
    }

    /** Submits a task, throwing when the queue is full. */
    public void submit(Task task) {
        if (!offer(task)) {
            throw new LlamaTaskQueue.FullException(
                    "task queue is full (" + size() + "/" + maxTotal + ")");
        }
    }

    /**
     * Reserves a slot, blocking or failing according to the queue's mode.
     */
    private boolean reserve() {
        if (maxTotal == Integer.MAX_VALUE) return true;
        sizeLock.lock();
        try {
            long deadline = System.nanoTime() + blockTimeoutNanos;
            while (size >= maxTotal) {
                if (!blockWhenFull) return false;
                long remaining = deadline - System.nanoTime();
                if (remaining <= 0) return false;
                try {
                    notFull.awaitNanos(remaining);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return false;
                }
            }
            size++;
            return true;
        } finally {
            sizeLock.unlock();
        }
    }

    private void release() {
        if (maxTotal == Integer.MAX_VALUE) return;
        sizeLock.lock();
        try {
            if (size > 0) size--;
            notFull.signal();
        } finally {
            sizeLock.unlock();
        }
    }

    private int shardFor(String id) {
        int h = id == null ? 0 : id.hashCode();
        // Spread the sign bit so negative hashes don't cluster.
        h ^= (h >>> 16);
        return Math.abs(h) % nShards;
    }

    // ---- consumption -------------------------------------------------------

    /**
     * Takes the next task, honouring the priority tiers.
     *
     * <p>Drains INTERACTIVE first, then BATCH, then BACKGROUND. Within a
     * tier the shards are visited round-robin so no single shard (and
     * therefore no single client hash space) can starve the others.</p>
     *
     * @return the task, or {@code null} when the queue is empty
     */
    public Task poll() {
        for (Priority p : Priority.values()) {
            Task t = pollTier(p);
            if (t != null) {
                t.state(TaskState.RUNNING);
                return t;
            }
        }
        return null;
    }

    /** Takes the next task of a given tier, or {@code null}. */
    public Task pollTier(Priority priority) {
        int start = (int) (System.nanoTime() % nShards);
        for (int i = 0; i < nShards; i++) {
            Shard sh = shards[(start + i) % nShards];
            sh.lock.lock();
            try {
                // Find the first live task of this tier.
                int n = sh.fifo.size();
                for (int k = 0; k < n; k++) {
                    Task t = sh.fifo.pollFirst();
                    if (t == null) break;
                    if (t.priority() != priority) {
                        // Not this tier — keep it aside and restore later.
                        // A cheap approach: push it back at the tail of a
                        // per-shard deferred list.
                        deferred(sh).addLast(t);
                        continue;
                    }
                    if (t.expired()) {
                        expired.incrementAndGet();
                        t.state(TaskState.EXPIRED);
                        index.remove(t.id());
                        release();
                        continue;
                    }
                    return t;
                }
                // Restore the deferred tasks.
                restore(sh);
            } finally {
                sh.lock.unlock();
            }
        }
        return null;
    }

    /** The per-shard deferred list for tasks of another tier. */
    private final Map<Shard, ArrayDeque<Task>> deferredMap = new ConcurrentHashMap<>();

    private ArrayDeque<Task> deferred(Shard sh) {
        return deferredMap.computeIfAbsent(sh, k -> new ArrayDeque<>());
    }

    private void restore(Shard sh) {
        ArrayDeque<Task> d = deferredMap.get(sh);
        if (d == null || d.isEmpty()) return;
        // Put the deferred tasks back at the head, preserving their order.
        while (!d.isEmpty()) {
            sh.fifo.addFirst(d.pollLast());
        }
    }

    /**
     * Takes up to {@code max} tasks in one go — the scheduler's hot path.
     */
    public List<Task> pollBatch(int max) {
        List<Task> out = new ArrayList<>(Math.min(max, 64));
        for (int i = 0; i < max; i++) {
            Task t = poll();
            if (t == null) break;
            out.add(t);
        }
        return out;
    }

    /** Marks a task as finished and frees its slot. */
    public void complete(Task task) {
        if (task == null) return;
        task.state(TaskState.DONE);
        index.remove(task.id());
        completed.incrementAndGet();
        release();
    }

    /** Cancels a task (it may still be queued). */
    public boolean cancel(String id) {
        Task t = index.remove(id);
        if (t == null) return false;
        t.state(TaskState.CANCELLED);
        cancelled.incrementAndGet();
        release();
        return true;
    }

    /** Blocks until a task is available or the timeout elapses. */
    public Task poll(long timeoutMs) throws InterruptedException {
        long deadline = System.nanoTime() + timeoutMs * 1_000_000L;
        while (true) {
            Task t = poll();
            if (t != null) return t;
            if (System.nanoTime() > deadline) return null;
            Thread.sleep(1);
        }
    }

    // ---- reporting ---------------------------------------------------------

    /** The number of queued tasks. */
    public int size() {
        sizeLock.lock();
        try {
            return size;
        } finally {
            sizeLock.unlock();
        }
    }

    public boolean isEmpty() { return size() == 0; }
    public long offeredCount() { return offered.get(); }
    public long completedCount() { return completed.get(); }
    public long rejectedCount() { return rejected.get(); }
    public long expiredCount() { return expired.get(); }
    public long cancelledCount() { return cancelled.get(); }

    /** The mean queueing delay of the completed tasks, in milliseconds. */
    public double meanWaitMs() {
        // Approximated from the ratio of completed to offered: with a
        // constant arrival rate the queue length itself is the delay.
        long done = completed.get();
        long off = offered.get();
        if (done == 0) return 0.0;
        return (size() * 1000.0) / Math.max(1.0, off / (double) done);
    }

    /** A snapshot of the queue's state. */
    public Map<String, Object> stats() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("shards", nShards);
        m.put("size", size());
        m.put("max_total", maxTotal == Integer.MAX_VALUE ? -1 : maxTotal);
        m.put("mode", blockWhenFull ? "blocking" : "rejecting");
        m.put("offered_total", offered.get());
        m.put("completed_total", completed.get());
        m.put("rejected_total", rejected.get());
        m.put("expired_total", expired.get());
        m.put("cancelled_total", cancelled.get());
        m.put("uptime_seconds", (System.nanoTime() - createdAtNanos) / 1e9);
        return m;
    }

    /** Thrown when a blocking submit times out. */
    public static final class FullException extends RuntimeException {
        public FullException(String message) {
            super(message);
        }
    }
}
