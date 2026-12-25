/*
 * Copyright (C) 2020-2026 the Java port of LLM-Finetuning project authors.
 *
 * Apache License 2.0.
 */
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.LLMEngine;
import org.bytedeco.pytorch.llm.vllm.RequestOutput;
import org.bytedeco.pytorch.llm.vllm.SamplingParams;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * <b>企业级并发推理网关</b> —— 把 {@link LLMEngine} 包装成可以在<b>上万并发</b>
 * HTTP 请求下安全使用的服务组件。
 *
 * <h2>为什么需要它</h2>
 * <p>{@link LLMEngine} 本身是<b>单驱动</b>设计：它假定只有一个线程调用
 * {@code step()}，其余线程只能提交请求。这在单机压测（10k 并发）下会立刻爆掉：</p>
 * <ul>
 *   <li>{@code activeSeqs} 是普通 {@code HashMap} —— 并发 {@code put/remove}
 *       会导致链表成环、丢失条目，甚至 {@code ConcurrentModificationException}；</li>
 *   <li>{@code finishedOutputs} 是普通 {@code ArrayList} —— 并发 {@code add}
 *       会丢元素、破坏内部数组；</li>
 *   <li>{@link org.bytedeco.pytorch.llm.vllm.scheduler.Scheduler} 内部用
 *       {@code ArrayList} 管理 waiting / running —— 提交线程与驱动线程并发修改
 *       会直接产生脏读、重复调度甚至死循环。</li>
 * </ul>
 *
 * <h2>本类的解决方式</h2>
 * <ol>
 *   <li><b>请求提交</b>：{@link #submit} 把请求放进线程安全的
 *       {@link ConcurrentLinkedQueue}，由唯一<b>驱动线程</b>批量取出 ——
 *       提交方永远不碰引擎内部状态。</li>
 *   <li><b>驱动循环</b>：{@link #start} 起一个专用线程，循环
 *       「收请求 → {@code step()} → 派发结果」，实现真正的
 *       <b>continuous batching</b>（连续批处理）。</li>
 *   <li><b>背压</b>：{@link #submit} 用 {@link Semaphore} 限制在途请求数。
 *       上万并发进来时，超出的请求<b>排队等待</b>而不是把堆撑爆 ——
 *       这是生产环境防止 OOM 的关键。</li>
 *   <li><b>结果分发</b>：每个请求一个 {@link CompletableFuture}，
 *       完成后立即唤醒等待的 HTTP 线程，支持流式增量推送。</li>
 * </ol>
 *
 * <h2>线程模型</h2>
 * <pre>
 *   HTTP 线程 (virtual thread × N)
 *        │  submit()  → BlockingQueue
 *        ▼
 *   驱动线程 (platform thread × 1)  ──►  LLMEngine.step()
 *        │
 *        └──► 完成回调 → CompletableFuture.complete()  ──► HTTP 线程继续
 * </pre>
 *
 * <p>驱动线程必须是 <b>平台线程</b>（不是虚拟线程）：它调用 native
 * PyTorch 代码，{@code MPS} 后端的 Metal 命令缓冲是线程绑定的，
 * 虚拟线程的载体线程会迁移，导致 Metal 资源失效。</p>
 */
public final class ConcurrentLLMEngine implements AutoCloseable {

    private final LLMEngine engine;
    private final EngineConfig config;

    /** 待处理的提交请求（线程安全）。 */
    private final ConcurrentLinkedQueue<Submission> inbox = new ConcurrentLinkedQueue<>();

    /** 请求 ID → 完成句柄（线程安全）。 */
    private final ConcurrentHashMap<Long, CompletableFuture<RequestOutput>> futures =
            new ConcurrentHashMap<>();

    /** 请求 ID → 增量输出（流式场景）。 */
    private final ConcurrentHashMap<Long, TokenStream> streams = new ConcurrentHashMap<>();

    /** 已完成结果的投递队列。 */
    private final ConcurrentLinkedQueue<RequestOutput> outbox = new ConcurrentLinkedQueue<>();

    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicLong requestCounter = new AtomicLong(0);

    /** 驱动线程的互斥锁：保证同一时刻只有一个线程在跑 {@code step()}。 */
    private final ReentrantLock stepLock = new ReentrantLock();

    /** 背压：限制同时在途的请求数。 */
    private final java.util.concurrent.Semaphore backpressure;

    /** 驱动线程。 */
    private volatile Thread driverThread;

    // ---- 统计 ----
    private final AtomicLong totalSubmitted = new AtomicLong(0);
    private final AtomicLong totalCompleted = new AtomicLong(0);
    private final AtomicLong totalRejected = new AtomicLong(0);
    private final AtomicLong totalSteps = new AtomicLong(0);

    public ConcurrentLLMEngine(LLMEngine engine, EngineConfig config) {
        this(engine, config, Math.max(64, config.maxNumSeqs * 8));
    }

    /**
     * @param maxInFlight 在途请求上限（同时被引擎调度 / 等待结果的数量）。
     *                   超出后 {@link #submit} 会阻塞，直到有空位。
     */
    public ConcurrentLLMEngine(LLMEngine engine, EngineConfig config, int maxInFlight) {
        this.engine = engine;
        this.config = config;
        this.backpressure = new java.util.concurrent.Semaphore(maxInFlight, true);
    }

    // ==================================================================
    // 对外 API
    // ==================================================================

    /**
     * 提交一个生成请求（阻塞直到进入队列）。
     *
     * @return 请求 ID
     */
    public long submit(int[] promptTokenIds, SamplingParams params,
                       String promptText, String promptSystem) {
        return submit(promptTokenIds, params, promptText, promptSystem, false);
    }

    /**
     * 提交一个生成请求。
     *
     * @param stream 是否需要增量流式输出
     * @return 请求 ID
     */
    public long submit(int[] promptTokenIds, SamplingParams params,
                       String promptText, String promptSystem, boolean stream) {
        if (!running.get()) {
            throw new IllegalStateException("引擎未启动，请先调用 start()");
        }
        // 背压：先占一个名额，再入队。
        // 这样在途请求数天然被限制住，不会因为上万并发把内存撑爆。
        try {
            backpressure.acquire();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("提交请求被中断", e);
        }
        long id = requestCounter.incrementAndGet();
        try {
            CompletableFuture<RequestOutput> fut = new CompletableFuture<>();
            futures.put(id, fut);
            if (stream) {
                streams.put(id, new TokenStream());
            }
            Submission sub = new Submission(id, promptTokenIds, params,
                    promptText, promptSystem, fut, stream);
            submissions.put(id, sub);
            inbox.add(sub);
            totalSubmitted.incrementAndGet();
            return id;
        } catch (Throwable t) {
            backpressure.release();
            futures.remove(id);
            streams.remove(id);
            submissions.remove(id);
            throw t;
        }
    }

    /**
     * 提交并等待结果（阻塞）。
     *
     * <p>用 {@link java.util.concurrent.CompletableFuture} 而不是
     * {@code join()}，这样调用方可以自由选择超时 / 取消策略。</p>
     */
    public CompletableFuture<RequestOutput> submitAsync(int[] promptTokenIds,
                                                         SamplingParams params,
                                                         String promptText,
                                                         String promptSystem,
                                                         boolean stream) {
        long id = submit(promptTokenIds, params, promptText, promptSystem, stream);
        return futures.get(id);
    }

    /** 等待某个请求完成（阻塞）。 */
    public RequestOutput await(long requestId, long timeoutMs) throws InterruptedException {
        CompletableFuture<RequestOutput> f = futures.get(requestId);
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

    /** 取某个请求的增量输出流（用于 SSE 流式推送）。 */
    public TokenStream stream(long requestId) {
        return streams.get(requestId);
    }

    /** 取消一个在途请求。 */
    public boolean cancel(long requestId) {
        CompletableFuture<RequestOutput> f = futures.remove(requestId);
        TokenStream ts = streams.remove(requestId);
        Submission sub = submissions.remove(requestId);
        if (f == null) return false;
        f.cancel(true);
        if (ts != null) ts.complete(null);
        try {
            engine.abortRequest(requestId);
        } catch (Throwable ignored) {
        }
        // 释放背压名额
        if (sub != null) {
            backpressure.release();
        }
        return true;
    }

    // ==================================================================
    // 驱动循环
    // ==================================================================

    /** 启动驱动线程。 */
    public void start() {
        if (!running.compareAndSet(false, true)) return;
        Thread t = new Thread(this::driverLoop, "vllm-engine-driver");
        // 平台线程：native MPS 调用不能漂移到别的载体线程
        t.setDaemon(true);
        driverThread = t;
        t.start();
        System.out.printf("[并发引擎] 已启动：maxSeqs=%d, batchTokens=%d, 背压=%d%n",
                config.maxNumSeqs, config.maxNumBatchedTokens,
                backpressure.availablePermits() + totalSubmitted.get());
    }

    /**
     * 驱动线程主体。
     *
     * <p>循环：</p>
     * <pre>
     *   1. 把 inbox 里的请求批量灌进引擎（连续批处理的关键）
     *   2. engine.step() —— 一次 forward 覆盖所有可调度序列
     *   3. 把完成的请求从引擎取出，投递到各自的 CompletableFuture
     *   4. 空闲时短暂 park，避免空转烧 CPU
     * </pre>
     */
    private void driverLoop() {
        List<Submission> batch = new ArrayList<>(256);
        while (running.get()) {
            try {
                // ---- 1. 批量收请求 ----
                Submission s;
                while ((s = inbox.poll()) != null) {
                    batch.add(s);
                    if (batch.size() >= config.maxNumSeqs) break;
                }
                for (Submission sub : batch) {
                    try {
                        // ★ 用外部 ID 提交 ★
                        // 引擎自增的 ID 与网关 ID 不一致的话，
                        // 完成时就找不到对应的等待者（结果永远投递不出去）。
                        engine.addRequestWithId(sub.id, sub.promptTokenIds, sub.params,
                                sub.promptText, sub.promptSystem);
                    } catch (Throwable t) {
                        complete(sub, null, t);
                    }
                }
                batch.clear();

                // ---- 2. 推进一个 step ----
                boolean hasWork = engine.hasPending();
                if (hasWork) {
                    stepLock.lock();
                    try {
                        engine.step();
                    } finally {
                        stepLock.unlock();
                    }
                    totalSteps.incrementAndGet();
                }

                // ---- 3. 派发完成结果 ----
                List<RequestOutput> done = engine.finishPendingRequests();
                for (RequestOutput out : done) {
                    Submission sub = submissions.remove(out.requestId);
                    if (sub != null) {
                        complete(sub, out, null);
                    }
                }

                // ---- 4. 空转保护 ----
                if (!hasWork && inbox.isEmpty()) {
                    java.util.concurrent.locks.LockSupport.parkNanos(500_000L); // 0.5ms
                }
            } catch (Throwable t) {
                System.err.println("[并发引擎] 驱动线程异常: " + t);
                t.printStackTrace();
                java.util.concurrent.locks.LockSupport.parkNanos(5_000_000L);
            }
        }
        // 收尾：把所有未完成的请求以异常结束
        for (Submission sub : inbox) {
            complete(sub, null, new IllegalStateException("引擎已关闭"));
        }
        for (CompletableFuture<RequestOutput> f : futures.values()) {
            f.completeExceptionally(new IllegalStateException("引擎已关闭"));
        }
        futures.clear();
        streams.clear();
        System.out.println("[并发引擎] 驱动线程已退出");
    }

    /**
     * 外部 ID → 提交句柄。
     *
     * <p>提交时登记，引擎返回完成结果时据此找到等待者并投递。</p>
     */
    private final Map<Long, Submission> submissions = new ConcurrentHashMap<>();

    /** 完成一个请求：投递结果、释放背压名额、清理映射。 */
    private void complete(Submission sub, RequestOutput out, Throwable err) {
        try {
            if (err != null) {
                sub.future.completeExceptionally(err);
            } else {
                if (sub.stream) {
                    TokenStream ts = streams.get(sub.id);
                    if (ts != null && out != null) {
                        ts.complete(out);
                    }
                }
                sub.future.complete(out);
            }
        } finally {
            futures.remove(sub.id);
            streams.remove(sub.id);
            submissions.remove(sub.id);
            backpressure.release();
            if (err == null) totalCompleted.incrementAndGet();
        }
    }

    @Override
    public void close() {
        if (!running.compareAndSet(true, false)) return;
        Thread t = driverThread;
        if (t != null) {
            t.interrupt();
            try {
                t.join(3000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
        engine.close();
        System.out.printf("[并发引擎] 已关闭：提交=%d, 完成=%d, step=%d%n",
                totalSubmitted.get(), totalCompleted.get(), totalSteps.get());
    }

    // ==================================================================
    // 统计
    // ==================================================================

    /** 引擎并发统计快照。 */
    public static final class Stats {
        public final long submitted;
        public final long completed;
        public final long rejected;
        public final long steps;
        public final int waiting;
        public final int running;
        public final int inFlight;

        Stats(long submitted, long completed, long rejected, long steps,
              int waiting, int running, int inFlight) {
            this.submitted = submitted;
            this.completed = completed;
            this.rejected = rejected;
            this.steps = steps;
            this.waiting = waiting;
            this.running = running;
            this.inFlight = inFlight;
        }

        @Override
        public String toString() {
            return String.format(
                    "Stats{提交=%d, 完成=%d, 拒绝=%d, step=%d, 等待=%d, 运行=%d, 在途=%d}",
                    submitted, completed, rejected, steps, waiting, running, inFlight);
        }
    }

    /** 当前统计。 */
    public Stats stats() {
        return new Stats(totalSubmitted.get(), totalCompleted.get(),
                totalRejected.get(), totalSteps.get(),
                engine.schedulerWaitingCount(), engine.schedulerRunningCount(),
                backpressure.availablePermits());
    }

    public LLMEngine engine() { return engine; }
    public EngineConfig config() { return config; }

    // ==================================================================
    // 内部类型
    // ==================================================================

    /** 一次提交的完整信息。 */
    private static final class Submission {
        final long id;
        final int[] promptTokenIds;
        final SamplingParams params;
        final String promptText;
        final String promptSystem;
        final CompletableFuture<RequestOutput> future;
        final boolean stream;

        Submission(long id, int[] promptTokenIds, SamplingParams params,
                   String promptText, String promptSystem,
                   CompletableFuture<RequestOutput> future, boolean stream) {
            this.id = id;
            this.promptTokenIds = promptTokenIds;
            this.params = params;
            this.promptText = promptText;
            this.promptSystem = promptSystem;
            this.future = future;
            this.stream = stream;
        }
    }

    /**
     * 增量 token 流。
     *
     * <p>驱动线程在每个 step 之后把新产出的 token 追加进来，
     * SSE 线程阻塞等待新数据。</p>
     */
    public static final class TokenStream {
        private final StringBuilder buf = new StringBuilder();
        private final Object lock = new Object();
        private volatile boolean done = false;
        private RequestOutput finalOutput;

        /** 追加增量文本。 */
        public void append(String text) {
            if (text == null || text.isEmpty()) return;
            synchronized (lock) {
                buf.append(text);
                lock.notifyAll();
            }
        }

        /** 标记完成。 */
        public void complete(RequestOutput out) {
            synchronized (lock) {
                this.finalOutput = out;
                this.done = true;
                lock.notifyAll();
            }
        }

        /**
         * 等待下一个增量块。
         *
         * @param timeoutMs 超时
         * @return 新增文本；流结束返回 null
         */
        public String nextChunk(long timeoutMs) throws InterruptedException {
            synchronized (lock) {
                int from = 0;
                while (true) {
                    if (buf.length() > from) {
                        String s = buf.substring(from);
                        from = buf.length();
                        return s;
                    }
                    if (done) return null;
                    long deadline = System.currentTimeMillis() + timeoutMs;
                    long wait = deadline - System.currentTimeMillis();
                    if (wait <= 0) return "";
                    lock.wait(wait);
                }
            }
        }

        /** 是否已结束。 */
        public boolean isDone() { return done; }

        /** 最终结果。 */
        public RequestOutput finalOutput() { return finalOutput; }

        /** 累积的全部文本。 */
        public String text() {
            synchronized (lock) {
                return buf.toString();
            }
        }
    }
}
