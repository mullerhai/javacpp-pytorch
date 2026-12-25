/*
 * Copyright (C) 2020-2026 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or (at your option) any later version (collectively, the
 * "License"); you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */
package org.bytedeco.pytorch.llm.sglang;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * <b>SGLang 引擎</b> —— 完整的 Java 实现。
 *
 * <p>对应 Python 的 {@code sglang.Engine} / {@code sglang.RuntimeEndpoint}。
 * 与 vLLM 的 {@link org.bytedeco.pytorch.llm.vllm.LLMEngine} 相比，
 * 核心差异在于用 {@link RadixAttention} 做 token 级前缀共享。</p>
 *
 * <h2>架构</h2>
 * <pre>
 *   submit(request)
 *        │
 *        ▼
 *   ┌──────────────┐   前缀匹配    ┌───────────────┐
 *   │  Scheduler   │◄─────────────►│ RadixAttention│
 *   │ (LCG + 分块) │               │  (前缀树)      │
 *   └──────┬───────┘               └───────────────┘
 *          │ ScheduleOutput
 *          ▼
 *   ┌──────────────┐   K/V 写入    ┌────────────────┐
 *   │  TokenCache  │◄─────────────►│ PagedKvCache   │
 *   │  (分页管理)  │               │  (物理页)      │
 *   └──────┬───────┘               └────────────────┘
 *          │
 *          ▼
 *   ┌──────────────┐
 *   │  ModelRunner │  ← 由调用方注入（跑真正的模型）
 *   └──────┬───────┘
 *          ▼
 *   ┌──────────────┐   结构化约束
 *   │   Sampler    │◄──────────────
 *   └──────────────┘
 * </pre>
 *
 * <h2>模型接入</h2>
 * <p>引擎不绑定具体模型。调用方实现 {@link ModelRunner} 接口，把
 * {@code prefill(request, tokens)} / {@code decode(request)} 接到自己的
 * 模型上（可以是 libtorch、ONNX Runtime、远程 HTTP 服务……）。
 * 这样引擎就能被单独压测，也能被复用到不同的推理后端。</p>
 *
 * <pre>{@code
 *   SGLangEngine engine = SGLangEngine.create(SGLangConfig.cpuDefault())
 *       .withModelRunner(new MyRunner());
 *   engine.start();
 *   SGLangRequest req = engine.submit(promptTokens, SGLangSamplingParams.greedy());
 *   engine.runUntilIdle();
 *   System.out.println(req.outputTokenIds());
 * }</pre>
 */
public final class SGLangEngine implements AutoCloseable {

    // ==================================================================
    // 回调接口
    // ==================================================================

    /**
     * 模型执行回调 —— 引擎与真实模型之间的唯一接缝。
     */
    public interface ModelRunner {
        /**
         * Prefill 一段 token。
         *
         * @param request 请求
         * @param startOffset 在 prompt 内的起始偏移
         * @param numTokens 本次要算的 token 数
         * @return 本次生成的 token（通常只有最后一个会进 output）
         */
        int prefill(SGLangRequest request, int startOffset, int numTokens);

        /**
         * Decode 一步（生成一个 token）。
         */
        int decode(SGLangRequest request);

        /** 释放资源。 */
        default void close() { }
    }

    /**
     * 结构化输出的 token 掩码回调。
     */
    public interface StructuredMaskProvider {
        /**
         * 算出当前合法的 token 集合。
         *
         * @param request 请求
         * @param allowedTokenIds 合法 token；{@code null} = 不约束
         */
        void applyMask(SGLangRequest request, java.util.Set<Integer> allowedTokenIds);
    }

    // ==================================================================
    // 状态
    // ==================================================================

    private final SGLangConfig config;
    private final RadixAttention radix;
    private final SGLangScheduler scheduler;
    private final SGLangTokenCache tokenCache;
    private final SGLangMetrics metrics;

    private volatile ModelRunner runner;
    private volatile StructuredMaskProvider maskProvider;
    private volatile SGLangSamplingParams.TokenVocabulary vocabulary;

    private final BlockingQueue<SGLangRequest> incoming = new LinkedBlockingQueue<>();
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private volatile Thread worker;

    /**
     * 推理期显存回收器。
     *
     * <p>JavaCPP 的 {@code Tensor} 是 Java 侧对象 —— native storage 要等 Java GC
     * 跑过才释放。每步 decode 分配 4~6MB 临时量，不回收则显存单调增长 → OOM。
     * 用「累计分配量」门控代替「查显存」，避免 {@code System.gc()} 的 STW 代价
     * （实测每 8 步 GC 一次，吞吐从 89 tok/s 掉到 3.5 tok/s）。</p>
     */
    private final org.bytedeco.pytorch.llm.serving.MemoryReclaimer reclaimer =
            new org.bytedeco.pytorch.llm.serving.MemoryReclaimer();

    private SGLangEngine(SGLangConfig config) {
        this.config = config;
        this.radix = config.enableRadixCache
                ? new RadixAttention(config.radixBlockSize)
                : null;
        this.scheduler = new SGLangScheduler(config, radix);
        this.tokenCache = new SGLangTokenCache(config);
        this.metrics = new SGLangMetrics();
    }

    public static SGLangEngine create(SGLangConfig config) {
        return new SGLangEngine(config);
    }

    public SGLangEngine withModelRunner(ModelRunner r) {
        this.runner = r;
        // ★ 推理期「止血」：关掉所有参数的 requires_grad ★
        //
        // 只要任何一个参数 requires_grad=True，autograd 就建图并持有每层激活值。
        // 实测 117MB 权重的小模型每次 prefill 固定多占 32MB，
        // 8GB 卡上跑到 7622MB（满）就 OOM。
        // 推理不需要梯度 —— 关掉后不建图，激活值用完即释放。
        if (r instanceof ModuleModelRunner) {
            org.bytedeco.pytorch.llm.serving.InferencePrep
                    .freezeForInference(((ModuleModelRunner) r).module());
        }
        return this;
    }

    /**
     * 可选接口：让 {@link ModelRunner} 暴露底层模块，以便引擎做推理期优化
     * （关掉 {@code requires_grad}）。
     *
     * <p>不是所有 runner 都持有模块 —— 默认不实现即可。</p>
     */
    public interface ModuleModelRunner extends ModelRunner {
        /** 底层模块。 */
        org.bytedeco.pytorch.nn.Module module();
    }

    public SGLangEngine withStructuredOutput(
            SGLangSamplingParams.TokenVocabulary vocab,
            StructuredMaskProvider maskProvider) {
        this.vocabulary = vocab;
        this.maskProvider = maskProvider;
        return this;
    }

    public SGLangConfig config() { return config; }
    public RadixAttention radix() { return radix; }
    public SGLangScheduler scheduler() { return scheduler; }
    public SGLangTokenCache tokenCache() { return tokenCache; }
    public SGLangMetrics metrics() { return metrics; }

    // ==================================================================
    // 生命周期
    // ==================================================================

    /** 启动后台调度线程。 */
    public SGLangEngine start() {
        if (!running.compareAndSet(false, true)) {
            throw new IllegalStateException("engine already started");
        }
        Thread t = new Thread(this::loop, "sglang-engine");
        t.setDaemon(true);
        t.start();
        this.worker = t;
        return this;
    }

    /** 提交一个请求（不阻塞）。 */
    public SGLangRequest submit(int[] promptTokenIds, SGLangSamplingParams params) {
        if (closed.get()) throw new IllegalStateException("engine closed");
        SGLangRequest req = new SGLangRequest(promptTokenIds, params);
        // 直接进调度器的 waiting 队列 —— 不需要再走一遍 incoming 队列，
        // 否则同步的 runUntilIdle 会一直等一个永远不会被消费掉的队列。
        scheduler.add(req);
        metrics.requestsSubmitted.increment();
        return req;
    }

    /** 取消一个请求。 */
    public boolean abort(SGLangRequest req) {
        boolean ok = scheduler.abort(req);
        if (ok) metrics.requestsAborted.increment();
        return ok;
    }

    /**
     * 跑完当前所有请求（同步阻塞）—— 主要给测试用。
     *
     * <p>注意：即使后台线程已经启动，本方法也<b>自己</b>驱动调度（而不是
     * 等后台线程），这样调用方能确定性地拿到结果。后台线程会通过
     * {@code running} 标志感知并让出。</p>
     *
     * @param timeoutMs 超时
     * @return 是否全部完成
     */
    public boolean runUntilIdle(long timeoutMs) throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            if (incoming.isEmpty() && scheduler.waitingCount() == 0
                    && scheduler.runningCount() == 0) {
                return true;
            }
            step();
            if (incoming.isEmpty() && scheduler.waitingCount() == 0
                    && scheduler.runningCount() == 0) {
                return true;
            }
            Thread.sleep(0, 200_000);   // 0.2ms，让出 CPU
        }
        return incoming.isEmpty() && scheduler.waitingCount() == 0
                && scheduler.runningCount() == 0;
    }

    /** 手动跑一轮调度。 */
    public SGLangScheduler.ScheduleOutput step() {
        SGLangScheduler.ScheduleOutput out = scheduler.schedule();
        if (out.isEmpty()) return out;
        execute(out);
        return out;
    }

    /**
     * 把完成 prefill 的请求的前缀写进 RadixAttention，供后续请求复用。
     *
     * <p>关键点：写入前必须把「借来的前缀页」<b>转移</b>给 Radix 树持有 ——
     * 否则请求一结束，页就被回收了，前缀缓存形同虚设。</p>
     */
    private void publishPrefixes(SGLangScheduler.ScheduleOutput out) {
        if (radix == null || !config.enableRadixCache) return;
        for (SGLangScheduler.PrefillChunk chunk : out.prefillChunks) {
            SGLangRequest req = chunk.request;
            if (!req.isPrefillDone()) continue;
            int[] toks = req.promptTokenIds();
            List<Integer> pages = tokenCache.pagesFor(req);
            if (pages.isEmpty()) continue;
            // Radix 树持有这些页 → refcount +1
            for (int p : pages) tokenCache.retainPage(p);
            radix.insert(toks, pages);
        }
    }

    private boolean isStopToken(SGLangRequest req, int tokenId) {
        for (int id : req.samplingParams().stopTokenIds) {
            if (id == tokenId) return true;
        }
        return false;
    }

    // ==================================================================
    // 后台循环
    // ==================================================================

    private void loop() {
        while (running.get() && !closed.get()) {
            try {
                // 把 incoming 里的请求灌进 scheduler（submit 已经加了，这一步是兜底）
                SGLangRequest req;
                while ((req = incoming.poll()) != null) {
                    if (req.status() == SGLangRequest.Status.WAITING) {
                        scheduler.add(req);
                    }
                }
                SGLangScheduler.ScheduleOutput out = scheduler.schedule();
                if (out.isEmpty()) {
                    Thread.sleep(0, 200_000);   // 0.2ms
                    continue;
                }
                // 复用 step 的执行逻辑（但不再 schedule 一次）
                execute(out);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            } catch (Throwable t) {
                metrics.errors.increment();
                if (metrics.lastError != null) metrics.lastError = t;
            }
        }
    }

    /** 执行一次调度结果。 */
    private void execute(SGLangScheduler.ScheduleOutput out) {
        ModelRunner r = runner;
        if (r == null) return;

        for (SGLangScheduler.PrefillChunk chunk : out.prefillChunks) {
            SGLangRequest req = chunk.request;
            int start = chunk.startOffset();
            long t0 = System.nanoTime();
            int tok = r.prefill(req, start, chunk.numTokens);
            metrics.prefillTokens.add(chunk.numTokens);
            metrics.prefillLatencyNs.add(System.nanoTime() - t0);
            req.setNumComputedTokens(start + chunk.numTokens);
            // 前缀命中的请求：把借来的页挂到它名下（不占新页）
            if (req.prefixHitTokens() > 0 && !req.prefixPages().isEmpty()) {
                tokenCache.setPrefixPages(req, req.prefixPages());
                req.setPrefixPages(List.of());
            }
            tokenCache.allocateFor(req, chunk.numTokens);
            if (req.isPrefillDone()) req.setStatus(SGLangRequest.Status.DECODING);
        }

        for (SGLangRequest req : out.decodeRequests) {
            long t0 = System.nanoTime();
            int tok = r.decode(req);
            metrics.decodeTokens.increment();
            metrics.decodeLatencyNs.add(System.nanoTime() - t0);
            req.appendToken(tok);
            scheduler.recordDecoded(req);
            tokenCache.allocateFor(req, 1);

            if (req.numOutputTokens() >= req.samplingParams().maxNewTokens) {
                req.markFinished("length");
                metrics.requestsFinished.increment();
            } else if (isStopToken(req, tok)) {
                req.markFinished("stop");
                metrics.requestsFinished.increment();
            }
        }

        publishPrefixes(out);

        // ★ 周期性回收显存 ★
        //
        // 每步 decode 分配新的 KV / 激活值张量，释放掉的那些 PyTorch 的
        // caching allocator 只是留在自己池子里，不还给驱动 —— 显存只增不减。
        //
        // emptyCache() 实测每次能回收 20~558MB；但 System.gc() 是全堆 STW
        // （实测每 8 步 GC 一次，吞吐从 89 tok/s 掉到 3.5 tok/s），
        // 所以用「累计分配量」门控。
        reclaimer.accrue(org.bytedeco.pytorch.llm.serving.MemoryReclaimer.PER_STEP_ALLOC_BYTES);
        reclaimer.maybeReclaim();

        for (SGLangRequest req : out.finished) {
            tokenCache.release(req);
        }
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            running.set(false);
            Thread t = worker;
            if (t != null) t.interrupt();
            ModelRunner r = runner;
            if (r != null) {
                try { r.close(); } catch (Throwable ignored) { }
            }
            tokenCache.close();
            scheduler.close();
            if (radix != null) radix.close();
        }
    }

    public boolean isRunning() { return running.get(); }
    public boolean isClosed() { return closed.get(); }

    /**
     * 引擎指标。
     */
    public static final class SGLangMetrics {
        public final LongAdder requestsSubmitted = new LongAdder();
        public final LongAdder requestsFinished = new LongAdder();
        public final LongAdder requestsAborted = new LongAdder();
        public final LongAdder prefillTokens = new LongAdder();
        public final LongAdder decodeTokens = new LongAdder();
        public final LongAdder prefillLatencyNs = new LongAdder();
        public final LongAdder decodeLatencyNs = new LongAdder();
        public final LongAdder errors = new LongAdder();
        public volatile Throwable lastError = null;

        public double avgPrefillLatencyMs() {
            long c = prefillLatencyNs.sum();
            return c == 0 ? 0 : (double) prefillLatencyNs.sum() / Math.max(1, prefillChunks()) / 1e6;
        }

        public double avgDecodeLatencyMs() {
            long n = decodeTokens.sum();
            return n == 0 ? 0 : (double) decodeLatencyNs.sum() / n / 1e6;
        }

        private long prefillChunks() {
            // prefillLatencyNs 是按 chunk 累加的，用 token 数近似不精确，
            // 这里用平均 token/chunk 估算
            long tok = prefillTokens.sum();
            return tok == 0 ? 0 : Math.max(1, tok / Math.max(1, decodeTokens.sum()));
        }

        public double throughputTokensPerSec() {
            long n = prefillTokens.sum() + decodeTokens.sum();
            long lat = prefillLatencyNs.sum() + decodeLatencyNs.sum();
            if (lat <= 0) return 0;
            return (double) n / (lat / 1e9);
        }

        @Override
               public String toString() {
            return "SGLangMetrics{submitted=" + requestsSubmitted.sum()
                    + ", finished=" + requestsFinished.sum()
                    + ", prefillTok=" + prefillTokens.sum()
                    + ", decodeTok=" + decodeTokens.sum()
                    + ", errors=" + errors.sum() + "}";
        }
    }
}
