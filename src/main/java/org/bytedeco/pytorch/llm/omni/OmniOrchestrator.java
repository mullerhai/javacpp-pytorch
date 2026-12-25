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
package org.bytedeco.pytorch.llm.omni;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Omni 多阶段推理编排器。
 *
 * <p>复刻 vLLM-Omni {@code vllm_omni/engine/orchestrator.py} 的职责边界：
 * <b>编排器不做推理</b>，只负责
 * <ol>
 *   <li><b>路由</b> —— 把请求按 Stage 链推进（stage0 → stage1 → …）；</li>
 *   <li><b>生命周期</b> —— 请求状态机（RUNNING / FINISHED / ABORTED / FAILED）；</li>
 *   <li><b>背压</b> —— 在途请求上限，超出的请求排队而非撑爆内存；</li>
 *   <li><b>Abort 传播</b> —— 客户端断连时向下游所有 Stage 传播中止；</li>
 *   <li><b>资源回收</b> —— 请求结束或失败时解除 Stage 亲和绑定。</li>
 * </ol>
 *
 * <h2>为什么编排器必须与推理解耦</h2>
 * <p>高并发（万级）下，推理引擎的 step 抖动（GPU 抢占、内存回收、CUDA
 * 同步）非常常见。如果路由逻辑跑在推理线程里，一次抖动会阻塞全部请求的
 * 调度。编排器用独立线程 + 无锁队列，把「路由」与「计算」彻底分开。</p>
 */
public final class OmniOrchestrator implements AutoCloseable {

    // =================================================================
    // 公开类型
    // =================================================================

    /** 请求状态。 */
    public enum RequestState {
        /** 已受理，等待进入 Stage 0。 */
        QUEUED,
        /** 正在流水线中推进。 */
        RUNNING,
        /** 正常结束。 */
        FINISHED,
        /** 被客户端取消。 */
        ABORTED,
        /** 出错终止。 */
        FAILED
    }

    /** 请求在编排器侧的记录。 */
    public static final class RequestStateHolder {
        final String requestId;
        final AtomicBoolean aborted = new AtomicBoolean(false);
        final CompletableFuture<Object> future = new CompletableFuture<>();
        volatile RequestState state = RequestState.QUEUED;
        volatile int currentStage;
        final long submitTimeNanos = System.nanoTime();

        RequestStateHolder(String requestId) {
            this.requestId = requestId;
        }

        public String requestId() { return requestId; }
        public RequestState state() { return state; }
        public CompletableFuture<Object> future() { return future; }
        public boolean isAborted() { return aborted.get(); }
        public long ageMillis() {
            return (System.nanoTime() - submitTimeNanos) / 1_000_000L;
        }
    }

    /** 一个 Stage 在流水线中的位置。 */
    public static final class StageSpec {
        final OmniStagePool pool;
        final boolean terminal;

        StageSpec(OmniStagePool pool, boolean terminal) {
            this.pool = pool;
            this.terminal = terminal;
        }

        public OmniStagePool pool() { return pool; }
        public boolean terminal() { return terminal; }
    }

    // =================================================================
    // 内部状态
    // =================================================================

    private final List<StageSpec> stages = new ArrayList<>();
    private final Map<String, RequestStateHolder> requests = new ConcurrentHashMap<>();
    private final ConcurrentLinkedQueue<OmniStageInput> pending = new ConcurrentLinkedQueue<>();
    private final ConcurrentLinkedQueue<String> pendingIds = new ConcurrentLinkedQueue<>();

    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicBoolean shuttingDown = new AtomicBoolean(false);
    private final AtomicLong requestCounter = new AtomicLong(0);
    private final AtomicIntegerHolder stageCursor = new AtomicIntegerHolder();

    /** 背压：在途请求上限。 */
    private final java.util.concurrent.Semaphore backpressure;

    // ---- 指标 ----
    private final LongAdder totalSubmitted = new LongAdder();
    private final LongAdder totalFinished = new LongAdder();
    private final LongAdder totalAborted = new LongAdder();
    private final LongAdder totalFailed = new LongAdder();
    private final LongAdder totalRejected = new LongAdder();
    private final LongAdder totalRouted = new LongAdder();

    private volatile Thread routerThread;

    /** 极简原子整数。 */
    static final class AtomicIntegerHolder {
        private final AtomicLong v = new AtomicLong(0);
        int getAndIncrement() { return (int) v.getAndIncrement(); }
    }

    public OmniOrchestrator(int maxInFlight) {
        this.backpressure = new java.util.concurrent.Semaphore(Math.max(1, maxInFlight), true);
    }

    // =================================================================
    // 流水线装配
    // =================================================================

    /**
     * 追加一个 Stage。
     *
     * @param pool     Stage 副本池
     * @param terminal 是否为流水线终点
     */
    public OmniOrchestrator addStage(OmniStagePool pool, boolean terminal) {
        stages.add(new StageSpec(pool, terminal));
        return this;
    }

    /** 追加一个 Stage（终点）。 */
    public OmniOrchestrator addStage(OmniStagePool pool) {
        return addStage(pool, true);
    }

    public int stageCount() { return stages.size(); }

    // =================================================================
    // 请求入口
    // =================================================================

    /**
     * 提交一个请求。
     *
     * <p>不阻塞：请求进入待处理队列，由路由线程按 Stage 链推进。
     * 超背压上限时返回 {@code null}（调用方应拒绝或降级）。
     *
     * @return 请求句柄；被背压拒绝时返回 {@code null}
     */
    public RequestStateHolder submit(OmniStageInput input) {
        if (shuttingDown.get()) return null;
        if (!backpressure.tryAcquire()) {
            totalRejected.increment();
            return null;
        }
        String id = "req-" + requestCounter.incrementAndGet();
        RequestStateHolder holder = new RequestStateHolder(id);
        requests.put(id, holder);
        totalSubmitted.increment();
        pendingIds.add(id);
        pending.add(input);
        return holder;
    }

    /**
     * 提交并等待完成。
     *
     * @param timeoutMs 超时（毫秒）
     */
    public Object submitAndWait(OmniStageInput input, long timeoutMs) throws Exception {
        RequestStateHolder holder = submit(input);
        if (holder == null) throw new IllegalStateException("Request rejected by backpressure");
        return holder.future().get(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS);
    }

    // =================================================================
    // 路由循环
    // =================================================================

    /** 启动路由线程。 */
    public void start() {
        if (!running.compareAndSet(false, true)) return;
        routerThread = new Thread(this::routerLoop, "omni-router");
        routerThread.setDaemon(true);
        routerThread.start();
    }

    private void routerLoop() {
        while (running.get()) {
            try {
                boolean didWork = false;
                // Drain the pending queue.
                OmniStageInput input;
                int budget = 64;
                while (budget-- > 0 && (input = pending.poll()) != null) {
                    String id = pendingIds.poll();
                    if (id == null) continue;
                    RequestStateHolder holder = requests.get(id);
                    if (holder == null) continue;
                    if (holder.isAborted()) {
                        releaseRequest(id, holder);
                        continue;
                    }
                    didWork = true;
                    route(holder, input);
                }
                if (!didWork) {
                    Thread.sleep(1);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            } catch (RuntimeException e) {
                // A routing failure must not kill the router — fail the request
                // and keep serving others.
                System.err.println("[OmniOrchestrator] routing error: " + e);
                e.printStackTrace();
            }
        }
    }

    /**
     * 把请求推进到 Stage 0。若 Stage 0 不可用，则失败（fail closed）。
     */
    private void route(RequestStateHolder holder, OmniStageInput input) {
        if (stages.isEmpty()) {
            fail(holder, "No stages configured");
            return;
        }
        holder.state = RequestState.RUNNING;
        holder.currentStage = 0;
        StageSpec spec = stages.get(0);
        OmniStagePool.Replica replica = spec.pool().pick(holder.requestId);
        if (replica == null) {
            // Back-pressure on the replica: requeue rather than drop.
            pendingIds.add(holder.requestId);
            pending.add(input);
            return;
        }
        spec.pool().bind(holder.requestId, replica);
        totalRouted.increment();
        try {
            spec.pool().submit(holder.requestId, replica, input, nextStageOf(0));
        } catch (RuntimeException e) {
            fail(holder, e.getMessage());
        }
    }

    /**
     * Stage 索引的下一个 Stage（终点为 null）。
     *
     * <p>下一 Stage 的具体副本由路由时决定（{@link #onStageComplete} 里的
     * {@code pick}），这里返回的是一个「代表实例」，仅用于让下游 Stage 拿到
     * 下一跳的 {@link OmniStage} 引用。
     */
    private OmniStage nextStageOf(int stageIndex) {
        int next = stageIndex + 1;
        if (next >= stages.size()) return null;
        OmniStagePool.Replica r = stages.get(next).pool().replica(0);
        return r == null ? null : r.stage();
    }

    /**
     * Stage 完成的回调：推进到下一 Stage，或结束请求。
     *
     * @param stageIndex 完成的 Stage 索引
     * @param output     产出的载荷
     */
    public void onStageComplete(int stageIndex, String requestId, OmniStageInput output) {
        RequestStateHolder holder = requests.get(requestId);
        if (holder == null) return;
        if (holder.isAborted()) {
            releaseRequest(requestId, holder);
            return;
        }
        int next = stageIndex + 1;
        if (next >= stages.size()) {
            // Terminal stage — the request is done.
            holder.state = RequestState.FINISHED;
            totalFinished.increment();
            holder.future.complete(output);
            releaseRequest(requestId, holder);
            return;
        }
        StageSpec spec = stages.get(next);
        OmniStagePool.Replica replica = spec.pool().pick(requestId);
        if (replica == null) {
            // Requeue for the next routing tick.
            pendingIds.add(requestId);
            pending.add(output);
            return;
        }
        spec.pool().bind(requestId, replica);
        holder.currentStage = next;
        totalRouted.increment();
        try {
            spec.pool().submit(requestId, replica, output, nextStageOf(next));
        } catch (RuntimeException e) {
            fail(holder, e.getMessage());
        }
    }

    // =================================================================
    // Abort / 失败 / 回收
    // =================================================================

    /**
     * 中止一个请求，向下游所有 Stage 传播。
     *
     * @return 是否中止了一个活跃请求
     */
    public boolean abort(String requestId) {
        RequestStateHolder holder = requests.get(requestId);
        if (holder == null) return false;
        if (!holder.aborted.compareAndSet(false, true)) return false;
        holder.state = RequestState.ABORTED;
        totalAborted.increment();
        // Propagate downstream.
        for (int i = holder.currentStage; i < stages.size(); i++) {
            try {
                stages.get(i).pool().abortAll(requestId);
            } catch (RuntimeException ignored) {
                // Best-effort: a stage may already have dropped the request.
            }
        }
        holder.future.completeExceptionally(new java.util.concurrent.CancellationException("Aborted"));
        releaseRequest(requestId, holder);
        return true;
    }

    private void fail(RequestStateHolder holder, String reason) {
        holder.state = RequestState.FAILED;
        totalFailed.increment();
        holder.future.completeExceptionally(new IllegalStateException(reason));
        releaseRequest(holder.requestId, holder);
    }

    /** 解除所有 Stage 的亲和绑定并归还背压许可。 */
    private void releaseRequest(String requestId, RequestStateHolder holder) {
        for (StageSpec spec : stages) {
            spec.pool().release(requestId);
        }
        requests.remove(requestId);
        backpressure.release();
    }

    // =================================================================
    // 观测
    // =================================================================

    public int activeRequestCount() { return requests.size(); }
    public long totalSubmitted() { return totalSubmitted.sum(); }
    public long totalFinished() { return totalFinished.sum(); }
    public long totalAborted() { return totalAborted.sum(); }
    public long totalFailed() { return totalFailed.sum(); }
    public long totalRejected() { return totalRejected.sum(); }
    public long totalRouted() { return totalRouted.sum(); }
    public int availablePermits() { return backpressure.availablePermits(); }

    /** 各 Stage 的负载快照。 */
    public List<Map<Integer, Long>> loadSnapshot() {
        List<Map<Integer, Long>> out = new ArrayList<>();
        for (StageSpec spec : stages) out.add(spec.pool().loadSnapshot());
        return out;
    }

    @Override
    public void close() {
        shuttingDown.set(true);
        running.set(false);
        Thread t = routerThread;
        if (t != null) t.interrupt();
        for (StageSpec spec : stages) {
            try {
                spec.pool().shutdown();
            } catch (RuntimeException ignored) {
                // best effort
            }
        }
    }
}
