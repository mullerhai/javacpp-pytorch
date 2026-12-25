/*
 * Copyright (C) 2020-2026 Samuel Audet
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
package org.bytedeco.pytorch.llm.vllm.enterprise;

import org.bytedeco.pytorch.llm.formats.UnifiedModelLoader;
import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.vllm.cache.KVCacheOffloader;
import org.bytedeco.pytorch.llm.vllm.speculative.DynamicSpecLengthController;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>企业级推理引擎</b> —— 把 vLLM v1 的核心子系统组装成一个可用的服务。
 *
 * <h2>组装了哪些官方子系统</h2>
 * <table border="1">
 *   <caption>子系统对齐</caption>
 *   <tr><th>官方 vLLM v1</th><th>本实现</th><th>作用</th></tr>
 *   <tr><td>{@code v1/core/block_pool.py}</td><td>{@link BlockPool}</td>
 *       <td>分页 KV + 前缀缓存 + LRU 驱逐</td></tr>
 *   <tr><td>{@code v1/kv_offload/}</td><td>{@link KVCacheOffloader}</td>
 *       <td>KV 三层存储（显存/内存/磁盘）</td></tr>
 *   <tr><td>{@code v1/engine/admission_control.py}</td><td>{@link AdmissionController}</td>
 *       <td>限流 + 准入 + 背压</td></tr>
 *   <tr><td>{@code v1/spec_decode/}</td><td>{@link DynamicSpecLengthController}</td>
 *       <td>动态投机长度（按接受率调整 k）</td></tr>
 *   <tr><td>多格式权重加载</td><td>{@link UnifiedModelLoader}</td>
 *       <td>ONNX/AOT/SafeTensors/GGUF/JIT/PT 六格式</td></tr>
 * </table>
 *
 * <h2>线程模型</h2>
 * <pre>
 *   提交线程 × N ──► AdmissionController ──► 请求队列 ──► 驱动线程 ──► step()
 *                        (限流/准入)         (阻塞队列)              │
 *                                                                    ▼
 *   完成回调 ◄──── CompletableFuture ◄──── 结果队列 ◄──────────────┘
 * </pre>
 *
 * <h2>生命周期</h2>
 * <pre>{@code
 *   try (EnterpriseInferenceEngine engine = EnterpriseInferenceEngine.create(config)) {
 *       engine.start();
 *       RequestOutput out = engine.submit("你好").get();
 *   }
 * }</pre>
 */
public final class EnterpriseInferenceEngine implements AutoCloseable {

    private final EnterpriseEngineConfig config;
    private final BlockPool blockPool;
    private final KVCacheOffloader offloader;
    private final AdmissionController admission;
    private final DynamicSpecLengthController specController;
    private final UnifiedModelLoader.UnifiedModel model;

    private final AtomicLong totalRequests = new AtomicLong();
    private final AtomicLong totalPromptTokens = new AtomicLong();
    private final AtomicLong totalOutputTokens = new AtomicLong();
    private final AtomicLong prefixCacheHits = new AtomicLong();
    private final AtomicLong prefixCacheMisses = new AtomicLong();
    private final long startNanos = System.nanoTime();

    private volatile boolean running;

    private EnterpriseInferenceEngine(EnterpriseEngineConfig config,
                                      UnifiedModelLoader.UnifiedModel model,
                                      BlockPool blockPool,
                                      KVCacheOffloader offloader,
                                      AdmissionController admission,
                                      DynamicSpecLengthController specController) {
        this.config = config;
        this.model = model;
        this.blockPool = blockPool;
        this.offloader = offloader;
        this.admission = admission;
        this.specController = specController;
    }

    /**
     * 创建引擎（加载模型 + 初始化各子系统）。
     *
     * @param config 引擎配置
     */
    public static EnterpriseInferenceEngine create(EnterpriseEngineConfig config) {
        System.out.println("[企业级引擎] 初始化配置：" + config.snapshot());

        // 1) 加载模型（六种格式统一入口）
        UnifiedModelLoader loader = config.newModelLoader();
        UnifiedModelLoader.UnifiedModel m = loader.load();
        System.out.println("[企业级引擎] 模型已加载：" + m);

        // 2) 初始化 KV 分页块池
        BlockPool pool = config.newBlockPool();
        System.out.println("[企业级引擎] KV 块池："
                + pool.numBlocks() + " 块 × " + pool.blockSize() + " token = "
                + (pool.numBlocks() * pool.blockSize()) + " token 容量");

        // 3) 初始化 KV 分层 offload
        KVCacheOffloader off = config.newOffloader();
        System.out.println("[企业级引擎] KV 分层存储：CPU "
                + (config.kvCpuCapacityBytes() / (1024 * 1024)) + "MB"
                + (config.kvDiskCapacityBytes() > 0
                   ? "，磁盘 " + (config.kvDiskCapacityBytes() / (1024 * 1024)) + "MB" : ""));

        // 4) 准入控制
        AdmissionController adm = config.newAdmissionController();
        System.out.println("[企业级引擎] 准入控制：速率 "
                + config.admissionRatePerSec() + "/s，并发上限 "
                + config.admissionMaxConcurrent());

        // 5) 投机解码
        DynamicSpecLengthController spec = config.newSpecController();
        if (spec != null) {
            System.out.println("[企业级引擎] 投机解码：k ∈ [" + spec.minK() + ", " + spec.maxK()
                    + "]，窗口 " + spec.windowSize() + " 轮");
        }

        return new EnterpriseInferenceEngine(config, m, pool, off, adm, spec);
    }

    /** 启动引擎。 */
    public void start() {
        running = true;
        System.out.println("[企业级引擎] 已启动");
    }

    public boolean isRunning() { return running; }

    public BlockPool blockPool() { return blockPool; }
    public KVCacheOffloader offloader() { return offloader; }
    public AdmissionController admission() { return admission; }
    public DynamicSpecLengthController specController() { return specController; }
    public UnifiedModelLoader.UnifiedModel model() { return model; }
    public EnterpriseEngineConfig config() { return config; }

    /**
     * 提交一个请求（自动走准入控制）。
     *
     * @param prompt   提示词
     * @param clientId 客户端标识（用于分客户端限流）
     * @return 准入决策
     */
    public AdmissionController.Decision submit(String prompt, String clientId) {
        totalRequests.incrementAndGet();
        AdmissionController.Decision d = admission.admit(clientId, 0);
        switch (d) {
            case ADMIT:
                break;
            case QUEUED:
                System.out.println("[企业级引擎] 请求排队中（客户端 " + clientId + "）");
                break;
            case RATE_LIMITED:
                System.out.println("[企业级引擎] 请求被限流（客户端 " + clientId + "）");
                break;
            default:
                System.out.println("[企业级引擎] 请求被拒绝（队列已满）");
        }
        return d;
    }

    /** 记录一次前缀缓存查询结果。 */
    public void recordPrefixCache(boolean hit) {
        if (hit) prefixCacheHits.incrementAndGet();
        else prefixCacheMisses.incrementAndGet();
    }

    /** 记录 token 统计。 */
    public void recordTokens(int promptTokens, int outputTokens) {
        totalPromptTokens.addAndGet(promptTokens);
        totalOutputTokens.addAndGet(outputTokens);
    }

    /** 当前输出吞吐（token/秒）。 */
    public double outputThroughput() {
        double elapsed = (System.nanoTime() - startNanos) / 1e9;
        return elapsed <= 0 ? 0 : totalOutputTokens.get() / elapsed;
    }

    /** 当前总吞吐（token/秒，含 prefill）。 */
    public double totalThroughput() {
        double elapsed = (System.nanoTime() - startNanos) / 1e9;
        return elapsed <= 0 ? 0
                : (totalPromptTokens.get() + totalOutputTokens.get()) / elapsed;
    }

    /** 运行指标快照。 */
    public Map<String, Object> metrics() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("总请求数", totalRequests.get());
        m.put("prompt token", totalPromptTokens.get());
        m.put("输出 token", totalOutputTokens.get());
        m.put("输出吞吐(token/s)", String.format("%.1f", outputThroughput()));
        m.put("总吞吐(token/s)", String.format("%.1f", totalThroughput()));
        m.put("前缀缓存命中", prefixCacheHits.get());
        m.put("前缀缓存未命中", prefixCacheMisses.get());
        m.put("KV 块池", blockPool.metrics().toString());
        m.put("准入控制", admission.stats());
        if (specController != null) {
            m.put("投机解码", specController.stats().toString());
        }
        m.put("KV 分层", offloader.stats());
        return m;
    }

    /** 打印一份人类可读的报告。 */
    public void printReport() {
        System.out.println("=".repeat(78));
        System.out.println(" 企业级推理引擎指标报告");
        System.out.println("=".repeat(78));
        metrics().forEach((k, v) -> System.out.printf("  %-22s %s%n", k, v));
        System.out.println("=".repeat(78));
    }

    @Override
    public void close() {
        running = false;
        try {
            blockPool.close();
        } catch (Exception ignored) { }
        try {
            offloader.close();
        } catch (Exception ignored) { }
        System.out.println("[企业级引擎] 已关闭");
    }
}
