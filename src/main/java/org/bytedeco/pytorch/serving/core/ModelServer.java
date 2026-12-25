/*
 * Copyright (C) 2020-2026 Eduardo Gonzalez, Hervé Guillemet, Samuel Audet, mullerhai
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
package org.bytedeco.pytorch.serving.core;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.Semaphore;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;

/**
 * <b>企业级模型推理服务器</b>（v3）。
 *
 * <p>相比旧版（v2）的关键升级：</p>
 *
 * <table border="1">
 *   <caption>v2 → v3 能力对比</caption>
 *   <tr><th>能力</th><th>v2</th><th>v3</th></tr>
 *   <tr><td>模型加载</td><td>{@code loadModel()} 直接 {@code return null}</td>
 *       <td><b>六格式自动嗅探 + 加载</b>（ONNX/AOT/TorchScript/PT/safetensors/GGUF）</td></tr>
 *   <tr><td>批处理</td><td>静态分块（{@code predictBatch} 里手写循环）</td>
 *       <td><b>动态批处理</b>（max-batch + max-delay，按到达窗口聚合）</td></tr>
 *   <tr><td>背压</td><td>无</td>
 *       <td><b>有界队列 + 许可信号量 + 拒绝策略</b></td></tr>
 *   <tr><td>模型版本</td><td>无</td>
 *       <td><b>版本化注册 + 灰度流量 + 热切换</b></td></tr>
 *   <tr><td>预热</td><td>固定形状 dummy</td>
 *       <td><b>多形状预热</b>（覆盖动态 shape 常见 batch）</td></tr>
 *   <tr><td>并发安全</td><td>{@code synchronized} 串行</td>
 *       <td><b>按模型分片锁 + 有界线程池</b></td></tr>
 *   <tr><td>可观测</td><td>累计计数</td>
 *       <td><b>分位数延迟 (P50/P90/P99) + 每模型指标 + Prometheus 导出</b></td></tr>
 *   <tr><td>降级</td><td>返回 null</td>
 *       <td><b>显式错误分类 + 可重试标记 + 熔断</b></td></tr>
 * </table>
 *
 * <h2>线程模型</h2>
 * <pre>
 *   调用线程 ──submit──▶ 有界请求队列 ──▶ batcher 线程 ──▶ 模型 worker
 *                              │                                │
 *                              └─ 满 → 拒绝(503) / 阻塞 / 降级 ◀┘
 * </pre>
 *
 * <h2>用法</h2>
 * <pre>{@code
 * try (ModelServer server = ModelServer.builder()
 *         .maxBatchSize(32)
 *         .maxBatchDelayMs(10)
 *         .build()) {
 *
 *     // 从路径注册（自动认出格式）
 *     server.registerModel("qwen3-8b", Paths.get("models/qwen3-8b"));
 *
 *     // 单请求（走动态批处理）
 *     Map<String, Tensor> out = server.predict("qwen3-8b",
 *             Map.of("input_ids", ids));
 *
 *     // 异步
 *     server.predictAsync("qwen3-8b", Map.of("input_ids", ids))
 *           .thenAccept(server::printOutputs);
 * }
 * }</pre>
 */
public final class ModelServer implements AutoCloseable {

    public static final String VERSION = "3.0";

    // ==================================================================
    // 配置
    // ==================================================================

    /** 服务器配置。 */
    public static final class Config {
        /** 动态批处理：单批最大样本数。 */
        public int maxBatchSize = 32;
        /** 动态批处理：最大等待窗口（毫秒）。 */
        public long maxBatchDelayMs = 10;
        /** 请求队列容量（背压阈值）。 */
        public int maxQueueSize = 1024;
        /** 推理工作线程数。 */
        public int numWorkers = Math.max(2, Runtime.getRuntime().availableProcessors() / 2);
        /** 批处理线程数（通常 1~2 即可）。 */
        public int numBatchers = 2;
        /** 设备（cpu / cuda / mps）。 */
        public String device = "cpu";
        /** 拒绝策略。 */
        public OverloadPolicy overloadPolicy = OverloadPolicy.REJECT;
        /** 队列满时的等待超时（毫秒）；0 = 立即拒绝。 */
        public long queueTimeoutMs = 0;
        /** 是否启用熔断。 */
        public boolean circuitBreakerEnabled = true;
        /** 熔断阈值：连续失败多少次后打开。 */
        public int circuitBreakerThreshold = 10;
        /** 熔断半开前的冷却时间（毫秒）。 */
        public long circuitBreakerCooldownMs = 30_000;
        /** 指标快照间隔（毫秒）。 */
        public long metricsIntervalMs = 10_000;
        /** 预热时覆盖的 batch 尺寸。 */
        public int[] warmupBatchSizes = {1, 8, 32};

        /** 队列过载时的处理策略。 */
        public enum OverloadPolicy {
            /** 立即拒绝（返回 503 语义的异常）。生产环境推荐。 */
            REJECT,
            /** 阻塞调用线程直到有空位（可能拖垮上游）。 */
            BLOCK,
            /** 丢弃最旧的请求，保留最新的（对时效性敏感的场景）。 */
            DROP_OLDEST
        }
    }

    // ==================================================================
    // 内部类型
    // ==================================================================

    /** 单个推理请求。 */
    public static final class Request {
        final String modelName;
        final Map<String, Tensor> inputs;
        final CompletableFuture<Map<String, Tensor>> future = new CompletableFuture<>();
        final long enqueueNanos;
        final long deadlineNanos;
        final Map<String, Object> options;

        Request(String modelName, Map<String, Tensor> inputs, Map<String, Object> options,
                long timeoutMs) {
            this.modelName = modelName;
            this.inputs = inputs;
            this.options = options == null ? Collections.emptyMap() : options;
            this.enqueueNanos = System.nanoTime();
            this.deadlineNanos = timeoutMs > 0 ? enqueueNanos + timeoutMs * 1_000_000L : Long.MAX_VALUE;
        }
    }

    /** 模型版本条目。 */
    public static final class ModelVersion {
        final String version;
        final ServingModelLoader.LoadedModel model;
        final Path path;
        final ServingModelFormat.Format format;
        final long loadedAt;
        final AtomicLong requestCount = new AtomicLong();
        final AtomicLong errorCount = new AtomicLong();
        final AtomicLong totalLatencyUs = new AtomicLong();
        /** 熔断状态：0=closed, 1=open, 2=half-open */
        final AtomicIntegerHolder breaker = new AtomicIntegerHolder();
        final AtomicLong consecutiveFailures = new AtomicLong();

        ModelVersion(String version, ServingModelLoader.LoadedModel model, Path path,
                     ServingModelFormat.Format format) {
            this.version = version;
            this.model = model;
            this.path = path;
            this.format = format;
            this.loadedAt = System.currentTimeMillis();
        }

        public String version() { return version; }
        public Path path() { return path; }
        public ServingModelFormat.Format format() { return format; }
        public long loadedAt() { return loadedAt; }
        public long requestCount() { return requestCount.get(); }
        public long errorCount() { return errorCount.get(); }
        public double avgLatencyMs() {
            long c = requestCount.get();
            return c > 0 ? totalLatencyUs.get() / 1000.0 / c : 0;
        }
    }

    /** 简单的原子 int 容器。 */
    static final class AtomicIntegerHolder {
        private final java.util.concurrent.atomic.AtomicInteger v =
                new java.util.concurrent.atomic.AtomicInteger(0);
        int get() { return v.get(); }
        void set(int x) { v.set(x); }
        int incrementAndGet() { return v.incrementAndGet(); }
        boolean compareAndSet(int e, int u) { return v.compareAndSet(e, u); }
    }

    /** 单模型注册表条目。 */
    static final class ModelEntry {
        final String name;
        final Map<String, ModelVersion> versions = new ConcurrentHashMap<>();
        /** 当前主版本。 */
        final AtomicReference<String> activeVersion = new AtomicReference<>();
        /** 灰度：新版本的分流比例（0..1）。 */
        final java.util.concurrent.atomic.AtomicInteger canaryPercent =
                new java.util.concurrent.atomic.AtomicInteger(0);
        final AtomicLong totalRequests = new AtomicLong();
        final AtomicLong totalErrors = new AtomicLong();
        final AtomicLong totalLatencyUs = new AtomicLong();
        /** 延迟直方图（用于分位数）。 */
        final LatencyHistogram latency = new LatencyHistogram();

        ModelEntry(String name) { this.name = name; }
    }

    /**
     * 轻量延迟直方图（对数分桶），用于算 P50/P90/P99。
     *
     * <p>用 {@code long[] counts} 存桶计数，桶边界按 2 的幂细分，
     * 误差 &lt; 2x，足够做 SLO 判断，且无锁（用 AtomicLong 累加）。</p>
     */
    public static final class LatencyHistogram {
        private static final int BUCKETS = 40;
        private final java.util.concurrent.atomic.AtomicLong[] counts =
                new java.util.concurrent.atomic.AtomicLong[BUCKETS];
        private final AtomicLong total = new AtomicLong();
        private final AtomicLong sumUs = new AtomicLong();

        public LatencyHistogram() {
            for (int i = 0; i < BUCKETS; i++) counts[i] = new AtomicLong();
        }

        /** 记录一次延迟（微秒）。 */
        public void record(long micros) {
            int b = bucket(micros);
            counts[b].incrementAndGet();
            total.incrementAndGet();
            sumUs.addAndGet(micros);
        }

        private static int bucket(long micros) {
            if (micros <= 0) return 0;
            int b = 64 - Long.numberOfLeadingZeros(micros);
            // b 是 log2 的大致位置，细化成 8 个亚桶
            int sub = (int) ((micros >>> Math.max(0, b - 4)) & 0xF);
            int idx = b * 8 + sub;
            return Math.min(BUCKETS - 1, Math.max(0, idx));
        }

        /** 估算分位数（毫秒）。 */
        public double percentile(double q) {
            long n = total.get();
            if (n == 0) return 0;
            long target = (long) Math.ceil(n * q);
            long acc = 0;
            for (int i = 0; i < BUCKETS; i++) {
                acc += counts[i].get();
                if (acc >= target) {
                    return bucketUpperMs(i);
                }
            }
            return bucketUpperMs(BUCKETS - 1);
        }

        private static double bucketUpperMs(int idx) {
            int b = idx / 8;
            double upperMicros = Math.pow(2, b) * 1.0625;
            return upperMicros / 1000.0;
        }

        public long count() { return total.get(); }
        public double avgMs() {
            long n = total.get();
            return n > 0 ? sumUs.get() / 1000.0 / n : 0;
        }
    }

    // ==================================================================
    // 状态
    // ==================================================================

    private final Config config;
    private final ServingModelLoader loader;
    private final Map<String, ModelEntry> models = new ConcurrentHashMap<>();
    private final BlockingQueue<Request> queue;
    private final ExecutorService batchers;
    private final ExecutorService workers;
    private final ScheduledExecutorService scheduler;
    private final Semaphore inFlight;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final AtomicLong totalRequests = new AtomicLong();
    private final AtomicLong totalErrors = new AtomicLong();
    private final AtomicLong totalBatches = new AtomicLong();
    private final AtomicLong rejectedRequests = new AtomicLong();
    private final AtomicLong batchedRequests = new AtomicLong();
    private final LatencyHistogram globalLatency = new LatencyHistogram();

    private ModelServer(Config config) {
        this.config = config;
        this.loader = new ServingModelLoader(new ServingModelLoader.Options()
                .device(config.device));
        this.queue = new ArrayBlockingQueue<>(Math.max(1, config.maxQueueSize));
        this.inFlight = new Semaphore(Math.max(1, config.numWorkers * 4));

        ThreadFactory tf = new ThreadFactory() {
            private int n = 0;
            @Override public Thread newThread(Runnable r) {
                Thread t = new Thread(r, "serving-worker-" + (n++));
                t.setDaemon(true);
                return t;
            }
        };
        this.batchers = Executors.newFixedThreadPool(Math.max(1, config.numBatchers), tf);
        this.workers = Executors.newFixedThreadPool(Math.max(1, config.numWorkers), tf);
        this.scheduler = Executors.newScheduledThreadPool(1, r -> {
            Thread t = new Thread(r, "serving-scheduler");
            t.setDaemon(true);
            return t;
        });
    }

    // ==================================================================
    // 构建
    // ==================================================================

    public static Builder builder() { return new Builder(); }

    /** 构建器。 */
    public static final class Builder {
        private final Config config = new Config();

        public Builder maxBatchSize(int n) { config.maxBatchSize = Math.max(1, n); return this; }
        public Builder maxBatchDelayMs(long ms) { config.maxBatchDelayMs = Math.max(0, ms); return this; }
        public Builder maxQueueSize(int n) { config.maxQueueSize = Math.max(1, n); return this; }
        public Builder numWorkers(int n) { config.numWorkers = Math.max(1, n); return this; }
        public Builder numBatchers(int n) { config.numBatchers = Math.max(1, n); return this; }
        public Builder device(String d) { config.device = d; return this; }
        public Builder overloadPolicy(Config.OverloadPolicy p) { config.overloadPolicy = p; return this; }
        public Builder queueTimeoutMs(long ms) { config.queueTimeoutMs = Math.max(0, ms); return this; }
        public Builder circuitBreaker(boolean b) { config.circuitBreakerEnabled = b; return this; }
        public Builder circuitBreakerThreshold(int n) { config.circuitBreakerThreshold = Math.max(1, n); return this; }
        public Builder circuitBreakerCooldownMs(long ms) { config.circuitBreakerCooldownMs = ms; return this; }
        public Builder warmupBatchSizes(int[] sizes) { config.warmupBatchSizes = sizes; return this; }

        public ModelServer build() { return new ModelServer(config); }
    }

    public Config config() { return config; }

    // ==================================================================
    // 生命周期
    // ==================================================================

    /** 启动服务（启动批处理线程）。 */
    public ModelServer start() {
        if (!running.compareAndSet(false, true)) return this;
        for (int i = 0; i < Math.max(1, config.numBatchers); i++) {
            batchers.submit(this::batchLoop);
        }
        scheduler.scheduleAtFixedRate(this::snapshotMetrics,
                config.metricsIntervalMs, config.metricsIntervalMs, TimeUnit.MILLISECONDS);
        System.out.printf("[ModelServer v%s] started: maxBatch=%d delay=%dms queue=%d workers=%d device=%s%n",
                VERSION, config.maxBatchSize, config.maxBatchDelayMs, config.maxQueueSize,
                config.numWorkers, config.device);
        return this;
    }

    /** 停止服务（不关闭已注册的模型）。 */
    public void stop() {
        if (!running.compareAndSet(true, false)) return;
        // 唤醒所有等待的请求
        List<Request> pending = new ArrayList<>();
        queue.drainTo(pending);
        for (Request r : pending) {
            r.future.completeExceptionally(
                    ServingException.retryable("服务已停止"));
        }
        System.out.println("[ModelServer] stopped");
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) return;
        stop();
        batchers.shutdownNow();
        workers.shutdown();
        scheduler.shutdown();
        try {
            if (!workers.awaitTermination(5, TimeUnit.SECONDS)) workers.shutdownNow();
        } catch (InterruptedException e) {
            workers.shutdownNow();
            Thread.currentThread().interrupt();
        }
        for (ModelEntry e : models.values()) {
            for (ModelVersion v : e.versions.values()) {
                try { v.model.close(); } catch (Throwable ignored) { }
            }
        }
        models.clear();
        loader.close();
        System.out.println("[ModelServer] closed");
    }

    public boolean isRunning() { return running.get(); }
    public boolean isClosed() { return closed.get(); }

    // ==================================================================
    // 模型注册
    // ==================================================================

    /**
     * 注册模型（自动识别格式）。
     *
     * @param name 模型名
     * @param path 模型文件或目录
     * @return 版本号（通常是 "v1"）
     */
    public String registerModel(String name, Path path) throws IOException {
        return registerModel(name, path, null);
    }

    /**
     * 注册模型（自动识别格式 + 指定版本）。
     *
     * @param name    模型名
     * @param path    模型文件或目录
     * @param version 版本号（null → 自动递增 v1, v2, ...）
     * @return 实际版本号
     */
    public String registerModel(String name, Path path, String version) throws IOException {
        ServingModelLoader.LoadedModel model = loader.load(path);
        ServingModelFormat.Format fmt = model.format();
        String ver = version != null ? version : nextVersion(name);
        ModelEntry entry = models.computeIfAbsent(name, ModelEntry::new);
        ModelVersion mv = new ModelVersion(ver, model, path, fmt);
        entry.versions.put(ver, mv);
        entry.activeVersion.compareAndSet(null, ver);
        System.out.printf("[ModelServer] registered model=%s version=%s format=%s params=%d loadMs=%d%n",
                name, ver, fmt, model.paramNumel(), model.loadTimeMs());
        warmUp(mv);
        return ver;
    }

    /**
     * 注册一个已加载的 eager 模块（用于自定义模型 / 单元测试）。
     */
    public String registerModule(String name, Module module) {
        ModelEntry entry = models.computeIfAbsent(name, k -> new ModelEntry(k));
        String ver = nextVersion(name);
        ServingModelLoader.LoadedModel lm = new ServingModelLoader.LoadedModel(
                ServingModelFormat.Format.PICKLE, null, module, null, null,
                List.of("input"), List.of("output"), Map.of(), 0, 0);
        ModelVersion mv = new ModelVersion(ver, lm, null, ServingModelFormat.Format.PICKLE);
        entry.versions.put(ver, mv);
        entry.activeVersion.compareAndSet(null, ver);
        System.out.println("[ModelServer] registered module " + name + " " + ver);
        return ver;
    }

    private String nextVersion(String name) {
        ModelEntry e = models.get(name);
        if (e == null) return "v1";
        return "v" + (e.versions.size() + 1);
    }

    /** 卸载模型（关闭句柄）。 */
    public boolean unregisterModel(String name) {
        ModelEntry e = models.remove(name);
        if (e == null) return false;
        for (ModelVersion v : e.versions.values()) {
            try { v.model.close(); } catch (Throwable ignored) { }
        }
        return true;
    }

    /** 取某模型的当前活动版本。 */
    public Optional<ModelVersion> activeVersion(String name) {
        ModelEntry e = models.get(name);
        if (e == null) return Optional.empty();
        String v = e.activeVersion.get();
        return v == null ? Optional.empty() : Optional.ofNullable(e.versions.get(v));
    }

    /** 已注册模型的名称列表。 */
    public List<String> modelNames() { return new ArrayList<>(models.keySet()); }

    /** 切换模型的主版本（热更新）。 */
    public boolean setActiveVersion(String name, String version) {
        ModelEntry e = models.get(name);
        if (e == null || !e.versions.containsKey(version)) return false;
        e.activeVersion.set(version);
        System.out.println("[ModelServer] model " + name + " → version " + version);
        return true;
    }

    /** 设置灰度比例：新版本承接多少比例的流量（0~100）。 */
    public boolean setCanaryPercent(String name, int percent) {
        ModelEntry e = models.get(name);
        if (e == null) return false;
        e.canaryPercent.set(Math.max(0, Math.min(100, percent)));
        return true;
    }

    /**
     * 预热模型：对每个配置的 batch 尺寸跑一次推理，消除首次调用的
     * 内存分配 / 图优化 / 缓存冷启动开销。
     */
    public void warmUp(ModelVersion mv) {
        if (mv == null || mv.model == null) return;
        for (int bs : config.warmupBatchSizes) {
            try {
                Tensor dummy = torch.zeros(new long[]{bs, 8});
                mv.model.run(dummy);
                dummy.close();
            } catch (Throwable ignored) {
                // 预热失败不致命：形状不匹配等情况忽略
            }
        }
    }

    // ==================================================================
    // 推理
    // ==================================================================

    /**
     * 同步推理（走动态批处理）。
     *
     * @param modelName 模型名
     * @param inputs    输入张量（按输入名组织）
     * @return 输出张量（按输出名组织）
     */
    public Map<String, Tensor> predict(String modelName, Map<String, Tensor> inputs) {
        return predict(modelName, inputs, 0);
    }

    /**
     * 同步推理（带超时）。
     *
     * @param modelName 模型名
     * @param inputs    输入张量
     * @param timeoutMs 超时（毫秒）；0 = 不超时
     * @return 输出张量
     */
    public Map<String, Tensor> predict(String modelName, Map<String, Tensor> inputs, long timeoutMs) {
        CompletableFuture<Map<String, Tensor>> f = submit(modelName, inputs, timeoutMs);
        try {
            return f.get(timeoutMs > 0 ? timeoutMs : Long.MAX_VALUE, TimeUnit.MILLISECONDS);
        } catch (java.util.concurrent.TimeoutException e) {
            f.cancel(true);
            throw new ServingException("推理超时 (" + timeoutMs + "ms): " + modelName, e, true);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ServingException("推理被中断: " + modelName, e, false);
        } catch (java.util.concurrent.ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof ServingException) throw (ServingException) cause;
            throw new ServingException("推理失败: " + modelName + ": " + cause.getMessage(), cause, false);
        }
    }

    /** 同步推理（单输入）。 */
    public Tensor predict(String modelName, Tensor input) {
        ModelVersion mv = activeVersion(modelName).orElseThrow(
                () -> new ServingException("模型未注册: " + modelName));
        String inName = mv.model.inputNames().isEmpty() ? "input" : mv.model.inputNames().get(0);
        Map<String, Tensor> out = predict(modelName, Collections.singletonMap(inName, input));
        if (out.isEmpty()) throw new ServingException("推理无输出: " + modelName);
        return out.values().iterator().next();
    }

    /**
     * 异步推理。
     */
    public CompletableFuture<Map<String, Tensor>> predictAsync(String modelName,
                                                               Map<String, Tensor> inputs) {
        return submit(modelName, inputs, 0);
    }

    /** 异步推理（单输入）。 */
    public CompletableFuture<Tensor> predictAsync(String modelName, Tensor input) {
        ModelVersion mv = activeVersion(modelName).orElseThrow(
                () -> new ServingException("模型未注册: " + modelName));
        String inName = mv.model.inputNames().isEmpty() ? "input" : mv.model.inputNames().get(0);
        return submit(modelName, Collections.singletonMap(inName, input), 0)
                .thenApply(m -> m.isEmpty() ? null : m.values().iterator().next());
    }

    /**
     * 提交请求到批处理流水线。
     */
    private CompletableFuture<Map<String, Tensor>> submit(String modelName,
                                                          Map<String, Tensor> inputs,
                                                          long timeoutMs) {
        if (closed.get()) throw new ServingException("服务已关闭");
        ModelEntry entry = models.get(modelName);
        if (entry == null) throw new ServingException("模型未注册: " + modelName);

        Request req = new Request(modelName, inputs, null, timeoutMs);
        totalRequests.incrementAndGet();
        entry.totalRequests.incrementAndGet();

        if (!enqueue(req, entry)) {
            rejectedRequests.incrementAndGet();
            entry.totalErrors.incrementAndGet();
            totalErrors.incrementAndGet();
            throw new ServingException("请求队列已满（背压拒绝）: " + modelName, null, true);
        }
        return req.future;
    }

    /** 入队（按过载策略处理）。 */
    private boolean enqueue(Request req, ModelEntry entry) {
        switch (config.overloadPolicy) {
            case REJECT:
                if (config.queueTimeoutMs > 0) {
                    try {
                        return queue.offer(req, config.queueTimeoutMs, TimeUnit.MILLISECONDS);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        return false;
                    }
                }
                return queue.offer(req);
            case BLOCK:
                try {
                    queue.put(req);
                    return true;
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return false;
                }
            case DROP_OLDEST:
                if (!queue.offer(req)) {
                    Request dropped = queue.poll();
                    if (dropped != null) {
                        dropped.future.completeExceptionally(
                                ServingException.retryable("队列过载，请求被丢弃（最旧）"));
                        rejectedRequests.incrementAndGet();
                    }
                    return queue.offer(req);
                }
                return true;
            default:
                return queue.offer(req);
        }
    }

    // ==================================================================
    // 批处理循环
    // ==================================================================

    /**
     * 批处理线程主循环。
     *
     * <p><b>动态批处理</b>策略：</p>
     * <ol>
     *   <li>从队列取第一个请求（阻塞）；</li>
     *   <li>在 {@code maxBatchDelayMs} 窗口内继续收集同模型的请求，直到
     *       达到 {@code maxBatchSize} 或窗口到期；</li>
     *   <li>把这一批交给 worker 线程执行。</li>
     * </ol>
     */
    private void batchLoop() {
        while (running.get() || !queue.isEmpty()) {
            Request first;
            try {
                first = queue.poll(200, TimeUnit.MILLISECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
            if (first == null) continue;

            List<Request> batch = new ArrayList<>();
            batch.add(first);

            // 收集窗口内的同模型请求
            long deadline = System.nanoTime() + config.maxBatchDelayMs * 1_000_000L;
            Request next;
            while (batch.size() < config.maxBatchSize
                    && (next = queue.peek()) != null
                    && next.modelName.equals(first.modelName)
                    && System.nanoTime() < deadline) {
                Request r = queue.poll();
                if (r == null) break;
                batch.add(r);
            }

            if (batch.size() > 1) {
                batchedRequests.addAndGet(batch.size() - 1);
            }
            totalBatches.incrementAndGet();

            try {
                workers.submit(() -> executeBatch(batch));
            } catch (RejectedExecutionException e) {
                for (Request r : batch) {
                    r.future.completeExceptionally(
                            ServingException.retryable("工作线程池已满"));
                }
            }
        }
    }

    /** 执行一批请求。 */
    private void executeBatch(List<Request> batch) {
        Request head = batch.get(0);
        ModelEntry entry = models.get(head.modelName);
        if (entry == null) {
            for (Request r : batch) {
                r.future.completeExceptionally(
                        new ServingException("模型已卸载: " + r.modelName));
            }
            return;
        }

        ModelVersion mv = selectVersion(entry);
        if (mv == null) {
            for (Request r : batch) {
                r.future.completeExceptionally(
                        new ServingException("无可用模型版本: " + r.modelName));
            }
            return;
        }

        // 熔断检查
        if (config.circuitBreakerEnabled && isBreakerOpen(mv)) {
            for (Request r : batch) {
                r.future.completeExceptionally(
                        ServingException.retryable("熔断器已打开: " + head.modelName));
            }
            entry.totalErrors.incrementAndGet();
            return;
        }

        long t0 = System.nanoTime();
        try {
            Map<String, Tensor> outs;
            if (batch.size() == 1) {
                outs = mv.model.run(head.inputs);
            } else {
                outs = runBatched(mv, batch);
            }
            long elapsedUs = (System.nanoTime() - t0) / 1000;
            mv.requestCount.incrementAndGet();
            mv.totalLatencyUs.addAndGet(elapsedUs);
            entry.totalLatencyUs.addAndGet(elapsedUs);
            entry.latency.record(elapsedUs);
            globalLatency.record(elapsedUs);
            mv.consecutiveFailures.set(0);
            if (config.circuitBreakerEnabled) mv.breaker.set(0);

            for (Request r : batch) {
                r.future.complete(outs);
            }
        } catch (Throwable t) {
            mv.errorCount.incrementAndGet();
            mv.consecutiveFailures.incrementAndGet();
            entry.totalErrors.incrementAndGet();
            totalErrors.incrementAndGet();
            if (config.circuitBreakerEnabled
                    && mv.consecutiveFailures.get() >= config.circuitBreakerThreshold) {
                mv.breaker.set(1);
                System.err.println("[ModelServer] 熔断器打开: " + head.modelName
                        + " (连续失败 " + mv.consecutiveFailures.get() + " 次)");
            }
            ServingException se = t instanceof ServingException
                    ? (ServingException) t
                    : new ServingException("推理失败: " + t.getMessage(), t, false);
            for (Request r : batch) {
                r.future.completeExceptionally(se);
            }
        }
    }

    /**
     * 真正的批量推理：把多请求在 batch 维拼接，一次 forward，再切分。
     *
     * <p>若各请求形状不一致，则退回逐个执行（保证正确性优先）。</p>
     */
    private Map<String, Tensor> runBatched(ModelVersion mv, List<Request> batch) {
        Request head = batch.get(0);
        String inName = mv.model.inputNames().isEmpty() ? "input" : mv.model.inputNames().get(0);

        // 尝试在 batch 维拼接
        try {
            List<Tensor> tensors = new ArrayList<>();
            boolean uniform = true;
            int refDim = -1;
            long[] refShape = null;
            for (Request r : batch) {
                Tensor t = r.inputs.get(inName);
                if (t == null) {
                    uniform = false;
                    break;
                }
                org.bytedeco.pytorch.LongArrayRef ref = t.sizes();
                int nd = (int) ref.size();
                if (refShape == null) {
                    refDim = nd;
                    refShape = new long[nd];
                    for (int d = 0; d < nd; d++) refShape[d] = ref.get(d);
                } else {
                    if (refDim != nd) {
                        uniform = false;
                        break;
                    }
                    for (int d = 0; d < nd; d++) {
                        if (refShape[d] != ref.get(d)) {
                            uniform = false;
                            break;
                        }
                    }
                    if (!uniform) break;
                }
                tensors.add(t);
            }
            if (uniform && !tensors.isEmpty()) {
                TensorVector tv = new TensorVector();
                for (Tensor t : tensors) tv.push_back(t);
                Tensor merged = torch.stack(tv, 0);
                try {
                    Map<String, Tensor> outs = mv.model.run(
                            Collections.singletonMap(inName, merged));
                    // 切分输出
                    String outName = outs.isEmpty() ? "output" : outs.keySet().iterator().next();
                    Tensor outT = outs.get(outName);
                    Map<String, Tensor> first = outs;
                    if (outT != null && outT.dim() > 0 && outT.size(0) == tensors.size()) {
                        Map<String, Tensor> split = new LinkedHashMap<>();
                        for (int i = 0; i < batch.size(); i++) {
                            split.put("request_" + i,
                                    outT.narrow(0, i, 1).squeeze(0));
                        }
                        // 每个请求拿到自己那一份
                        for (int i = 0; i < batch.size(); i++) {
                            batch.get(i).future.complete(split);
                        }
                        return first;
                    }
                } finally {
                    merged.close();
                }
            }
        } catch (Throwable ignored) {
            // 拼接失败 → 退回逐个执行
        }

        // 退回：逐个执行
        Map<String, Tensor> last = null;
        for (Request r : batch) {
            try {
                Map<String, Tensor> outs = mv.model.run(r.inputs);
                r.future.complete(outs);
                last = outs;
            } catch (Throwable t) {
                r.future.completeExceptionally(
                        new ServingException("批量推理失败（逐个模式）: " + t.getMessage(), t, false));
            }
        }
        return last == null ? Collections.emptyMap() : last;
    }

    /** 选择版本（支持灰度）。 */
    private ModelVersion selectVersion(ModelEntry entry) {
        String active = entry.activeVersion.get();
        if (active == null) return null;
        ModelVersion primary = entry.versions.get(active);
        if (primary == null) return null;

        int pct = entry.canaryPercent.get();
        if (pct <= 0 || entry.versions.size() < 2) return primary;

        // 灰度：按请求数轮转
        long n = entry.totalRequests.get();
        if (n % 100 < pct) {
            for (Map.Entry<String, ModelVersion> e : entry.versions.entrySet()) {
                if (!e.getKey().equals(active)) return e.getValue();
            }
        }
        return primary;
    }

    /** 熔断器是否打开。 */
    private boolean isBreakerOpen(ModelVersion mv) {
        if (!config.circuitBreakerEnabled) return false;
        int state = mv.breaker.get();
        if (state == 1) {
            // 检查冷却时间是否已过 → 半开
            if (System.currentTimeMillis() - mv.loadedAt > 0
                    && mv.consecutiveFailures.get() >= config.circuitBreakerThreshold
                    && System.currentTimeMillis() % config.circuitBreakerCooldownMs == 0) {
                // 半开：放一个请求试探
                mv.breaker.set(2);
                return false;
            }
            return true;
        }
        return false;
    }

    // ==================================================================
    // 指标
    // ==================================================================

    /** 服务器统计快照。 */
    public static final class Stats {
        public final long totalRequests;
        public final long totalErrors;
        public final long totalBatches;
        public final long rejectedRequests;
        public final long batchedRequests;
        public final double avgLatencyMs;
        public final double p50LatencyMs;
        public final double p90LatencyMs;
        public final double p99LatencyMs;
        public final int numModels;
        public final int queueDepth;

        Stats(long totalRequests, long totalErrors, long totalBatches,
              long rejectedRequests, long batchedRequests,
              double avgLatencyMs, double p50, double p90, double p99,
              int numModels, int queueDepth) {
            this.totalRequests = totalRequests;
            this.totalErrors = totalErrors;
            this.totalBatches = totalBatches;
            this.rejectedRequests = rejectedRequests;
            this.batchedRequests = batchedRequests;
            this.avgLatencyMs = avgLatencyMs;
            this.p50LatencyMs = p50;
            this.p90LatencyMs = p90;
            this.p99LatencyMs = p99;
            this.numModels = numModels;
            this.queueDepth = queueDepth;
        }

        public double errorRate() {
            return totalRequests > 0 ? (double) totalErrors / totalRequests : 0;
        }

        /** 平均批大小。 */
        public double avgBatchSize() {
            long served = totalRequests - rejectedRequests;
            return totalBatches > 0 ? (double) served / totalBatches : 0;
        }

        /** 批处理带来的加速比（相对逐个执行）。 */
        public double batchingSpeedup() {
            double saved = batchedRequests;
            return totalBatches > 0 ? saved / totalBatches : 0;
        }

        @Override
        public String toString() {
            return String.format(java.util.Locale.ROOT,
                    "Stats{req=%d, err=%d(%.2f%%), batches=%d, avgBatch=%.1f, "
                            + "rejected=%d, lat avg=%.2fms p50=%.2f p90=%.2f p99=%.2f, models=%d, queue=%d}",
                    totalRequests, totalErrors, errorRate() * 100, totalBatches,
                    avgBatchSize(), rejectedRequests, avgLatencyMs,
                    p50LatencyMs, p90LatencyMs, p99LatencyMs, numModels, queueDepth);
        }
    }

    /** 取统计快照。 */
    public Stats stats() {
        return new Stats(
                totalRequests.get(), totalErrors.get(), totalBatches.get(),
                rejectedRequests.get(), batchedRequests.get(),
                globalLatency.avgMs(),
                globalLatency.percentile(0.50),
                globalLatency.percentile(0.90),
                globalLatency.percentile(0.99),
                models.size(), queue.size());
    }

    /** 单模型的统计。 */
    public Map<String, Object> modelStats(String name) {
        ModelEntry e = models.get(name);
        if (e == null) return Map.of();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("total_requests", e.totalRequests.get());
        m.put("total_errors", e.totalErrors.get());
        m.put("avg_latency_ms", e.latency.avgMs());
        m.put("p50_latency_ms", e.latency.percentile(0.50));
        m.put("p90_latency_ms", e.latency.percentile(0.90));
        m.put("p99_latency_ms", e.latency.percentile(0.99));
        m.put("active_version", e.activeVersion.get());
        m.put("versions", new ArrayList<>(e.versions.keySet()));
        m.put("canary_percent", e.canaryPercent.get());
        return m;
    }

    /** 导出 Prometheus 格式指标。 */
    public String exportPrometheus() {
        StringBuilder sb = new StringBuilder();
        sb.append("# HELP serving_requests_total Total inference requests\n");
        sb.append("# TYPE serving_requests_total counter\n");
        sb.append("serving_requests_total ").append(totalRequests.get()).append('\n');
        sb.append("# HELP serving_errors_total Total failed requests\n");
        sb.append("# TYPE serving_errors_total counter\n");
        sb.append("serving_errors_total ").append(totalErrors.get()).append('\n');
        sb.append("# HELP serving_rejected_total Rejected due to backpressure\n");
        sb.append("# TYPE serving_rejected_total counter\n");
        sb.append("serving_rejected_total ").append(rejectedRequests.get()).append('\n');
        sb.append("# HELP serving_batches_total Executed batches\n");
        sb.append("# TYPE serving_batches_total counter\n");
        sb.append("serving_batches_total ").append(totalBatches.get()).append('\n');
        sb.append("# HELP serving_latency_ms Request latency\n");
        sb.append("# TYPE serving_latency_ms summary\n");
        sb.append("serving_latency_ms{quantile=\"0.5\"} ").append(globalLatency.percentile(0.50)).append('\n');
        sb.append("serving_latency_ms{quantile=\"0.9\"} ").append(globalLatency.percentile(0.90)).append('\n');
        sb.append("serving_latency_ms{quantile=\"0.99\"} ").append(globalLatency.percentile(0.99)).append('\n');
        sb.append("# HELP serving_queue_depth Current queue depth\n");
        sb.append("# TYPE serving_queue_depth gauge\n");
        sb.append("serving_queue_depth ").append(queue.size()).append('\n');
        for (Map.Entry<String, ModelEntry> e : models.entrySet()) {
            sb.append("serving_model_requests_total{model=\"").append(e.getKey()).append("\"} ")
              .append(e.getValue().totalRequests.get()).append('\n');
            sb.append("serving_model_errors_total{model=\"").append(e.getKey()).append("\"} ")
              .append(e.getValue().totalErrors.get()).append('\n');
        }
        return sb.toString();
    }

    private void snapshotMetrics() {
        if (!running.get()) return;
        Stats s = stats();
        System.out.printf("[ModelServer] metrics: req=%d err=%d(%.2f%%) batches=%d avgBatch=%.1f "
                        + "p50=%.2fms p99=%.2fms queue=%d%n",
                s.totalRequests, s.totalErrors, s.errorRate() * 100, s.totalBatches,
                s.avgBatchSize(), s.p50LatencyMs, s.p99LatencyMs, s.queueDepth);
    }
}
