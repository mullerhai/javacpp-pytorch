/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.sglang;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.LockSupport;

/**
 * <b>SGLang 企业级并发网关</b> —— 把 {@link SGLangEngine} 包装成
 * 可承载<b>上万并发</b>请求的服务组件。
 *
 * <h2>与 vLLM 网关的差异</h2>
 * <p>SGLang 的核心优势是 {@link RadixAttention}（token 级前缀树共享）。
 * 典型场景：同一个 system prompt + 不同用户问题的一万条请求，
 * 前缀只需算一次，其余全部命中缓存。</p>
 *
 * <p>本网关在此之上提供：</p>
 * <ul>
 *   <li><b>请求队列 + 专用驱动线程</b>：提交线程不碰引擎内部状态；</li>
 *   <li><b>背压信号量</b>：在途请求数有硬上限，超出的排队等待，
 *       避免上万并发把内存撑爆；</li>
 *   <li><b>CompletableFuture</b> 结果投递；</li>
 *   <li><b>前缀命中统计</b>：直接暴露 RadixAttention 的收益。</li>
 * </ul>
 *
 * <h2>线程模型</h2>
 * <pre>
 *   提交线程 (virtual × N) ──► BlockingQueue ──► 驱动线程 (platform × 1)
 *        ▲                                              │
 *        └──────── CompletableFuture ◄─────────────────┘
 * </pre>
 */
public final class ConcurrentSGLangEngine implements AutoCloseable {

    private final SGLangEngine engine;
    private final SGLangConfig config;

    /** 待处理请求。 */
    private final ConcurrentLinkedQueue<Submission> inbox = new ConcurrentLinkedQueue<>();

    /** 请求 ID → 完成句柄。 */
    private final ConcurrentHashMap<Long, CompletableFuture<SGLangRequest>> futures =
            new ConcurrentHashMap<>();

    /** 请求 ID → 请求对象。 */
    private final ConcurrentHashMap<Long, SGLangRequest> requests = new ConcurrentHashMap<>();

    /** 在途请求背压。 */
    private final Semaphore backpressure;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicLong counter = new AtomicLong(0);

    // ---- 统计 ----
    private final AtomicLong submitted = new AtomicLong(0);
    private final AtomicLong completed = new AtomicLong(0);
    private final AtomicLong failed = new AtomicLong(0);
    private final AtomicLong steps = new AtomicLong(0);
    private final AtomicLong prefixHits = new AtomicLong(0);

    public ConcurrentSGLangEngine(SGLangEngine engine, SGLangConfig config) {
        this(engine, config, Math.max(1024, config.maxRunningRequests * 8));
    }

    public ConcurrentSGLangEngine(SGLangEngine engine, SGLangConfig config, int maxInFlight) {
        this.engine = engine;
        this.config = config;
        this.backpressure = new Semaphore(maxInFlight, true);
    }

    // ==================================================================
    // 对外 API
    // ==================================================================

    /**
     * 提交一个请求。
     *
     * @return 请求 ID
     */
    public long submit(int[] promptTokenIds, SGLangSamplingParams params) {
        if (!running.get()) throw new IllegalStateException("引擎未启动，请先调用 start()");
        try {
            backpressure.acquire();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("提交请求被中断", e);
        }
        long id = counter.incrementAndGet();
        try {
            CompletableFuture<SGLangRequest> fut = new CompletableFuture<>();
            futures.put(id, fut);
            Submission sub = new Submission(id, promptTokenIds, params, fut);
            subById.put(id, sub);
            inbox.add(sub);
            submitted.incrementAndGet();
            return id;
        } catch (Throwable t) {
            backpressure.release();
            futures.remove(id);
            subById.remove(id);
            throw t;
        }
    }

    /** 提交并等待结果。 */
    public SGLangRequest await(long requestId, long timeoutMs) throws InterruptedException {
        CompletableFuture<SGLangRequest> f = futures.get(requestId);
        if (f == null) return null;
        try {
            return f.get(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS);
        } catch (java.util.concurrent.TimeoutException te) {
            return null;
        } catch (java.util.concurrent.ExecutionException ee) {
            // 请求在引擎内部失败 —— 返回 null，让调用方按失败处理
            return null;
        }
    }

    /** 取消一个在途请求。 */
    public boolean cancel(long requestId) {
        CompletableFuture<SGLangRequest> f = futures.remove(requestId);
        SGLangRequest req = requests.remove(requestId);
        if (f == null) return false;
        f.cancel(true);
        if (req != null) {
            try { engine.abort(req); } catch (Throwable ignored) {}
        }
        return true;
    }

    // ==================================================================
    // 驱动循环
    // ==================================================================

    /** 启动驱动线程。 */
    public void start() {
        if (!running.compareAndSet(false, true)) return;
        engine.start();
        Thread t = new Thread(this::driverLoop, "sglang-concurrent-driver");
        t.setDaemon(true);
        t.start();
        System.out.printf("[SGLang 并发网关] 已启动：maxRunning=%d, radix=%s, 背压=%d%n",
                config.maxRunningRequests, config.enableRadixCache,
                backpressure.availablePermits());
    }

    private void driverLoop() {
        while (running.get()) {
            try {
                // ---- 1. 批量收请求 ----
                List<Submission> batch = new ArrayList<>(256);
                Submission s;
                while ((s = inbox.poll()) != null) {
                    batch.add(s);
                    if (batch.size() >= config.maxRunningRequests) break;
                }
                for (Submission sub : batch) {
                    try {
                        SGLangRequest req = engine.submit(sub.promptTokenIds, sub.params);
                        sub.request = req;
                        requests.put(sub.id, req);
                        // 前缀命中统计
                        if (req.prefixHitTokens() > 0) {
                            prefixHits.incrementAndGet();
                        }
                    } catch (Throwable t) {
                        complete(sub, null, t);
                    }
                }

                // ---- 2. 推进一个 step ----
                if (engine.scheduler().waitingCount() > 0
                        || engine.scheduler().runningCount() > 0) {
                    engine.step();
                    steps.incrementAndGet();
                }

                // ---- 3. 派发完成结果 ----
                for (Submission sub : new ArrayList<>(subById.values())) {
                    SGLangRequest req = sub.request;
                    if (req != null && req.isFinished()) {
                        complete(sub, req, null);
                    }
                }

                // ---- 4. 空转保护 ----
                if (inbox.isEmpty() && engine.scheduler().waitingCount() == 0
                        && engine.scheduler().runningCount() == 0) {
                    LockSupport.parkNanos(500_000L);
                }
            } catch (Throwable t) {
                System.err.println("[SGLang 并发网关] 驱动线程异常: " + t);
                LockSupport.parkNanos(5_000_000L);
            }
        }
        for (Submission sub : inbox) {
            complete(sub, null, new IllegalStateException("网关已关闭"));
        }
        futures.clear();
        requests.clear();
        System.out.println("[SGLang 并发网关] 驱动线程已退出");
    }

    /** 请求 ID → 提交句柄。 */
    private final ConcurrentHashMap<Long, Submission> subById = new ConcurrentHashMap<>();

    /** 完成一个请求。 */
    private void complete(Submission sub, SGLangRequest out, Throwable err) {
        try {
            if (err != null) {
                sub.future.completeExceptionally(err);
                failed.incrementAndGet();
            } else {
                sub.future.complete(out);
                completed.incrementAndGet();
            }
        } finally {
            futures.remove(sub.id);
            requests.remove(sub.id);
            subById.remove(sub.id);
            backpressure.release();
        }
    }

    @Override
    public void close() {
        if (!running.compareAndSet(true, false)) return;
        engine.close();
        System.out.printf("[SGLang 并发网关] 已关闭：提交=%d, 完成=%d, 失败=%d, step=%d, 前缀命中=%d%n",
                submitted.get(), completed.get(), failed.get(), steps.get(), prefixHits.get());
    }

    // ==================================================================
    // 统计
    // ==================================================================

    /** 网关统计。 */
    public static final class Stats {
        public final long submitted;
        public final long completed;
        public final long failed;
        public final long steps;
        public final long prefixHits;
        public final int waiting;
        public final int running;

        Stats(long submitted, long completed, long failed, long steps, long prefixHits,
              int waiting, int running) {
            this.submitted = submitted;
            this.completed = completed;
            this.failed = failed;
            this.steps = steps;
            this.prefixHits = prefixHits;
            this.waiting = waiting;
            this.running = running;
        }

        @Override
        public String toString() {
            return String.format(
                    "Stats{提交=%d, 完成=%d, 失败=%d, step=%d, 前缀命中=%d, 等待=%d, 运行=%d}",
                    submitted, completed, failed, steps, prefixHits, waiting, running);
        }
    }

    /** 当前统计。 */
    public Stats stats() {
        return new Stats(submitted.get(), completed.get(), failed.get(), steps.get(),
                prefixHits.get(), engine.scheduler().waitingCount(),
                engine.scheduler().runningCount());
    }

    public SGLangEngine engine() { return engine; }

    // ==================================================================
    // 内部类型
    // ==================================================================

    /** 一次提交的完整信息。 */
    private static final class Submission {
        final long id;
        final int[] promptTokenIds;
        final SGLangSamplingParams params;
        final CompletableFuture<SGLangRequest> future;
        volatile SGLangRequest request;

        Submission(long id, int[] promptTokenIds, SGLangSamplingParams params,
                   CompletableFuture<SGLangRequest> future) {
            this.id = id;
            this.promptTokenIds = promptTokenIds;
            this.params = params;
            this.future = future;
        }
    }
}
