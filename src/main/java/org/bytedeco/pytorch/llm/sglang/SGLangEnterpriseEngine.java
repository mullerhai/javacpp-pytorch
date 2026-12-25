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
package org.bytedeco.pytorch.llm.sglang;

import org.bytedeco.pytorch.llm.formats.UnifiedModelLoader;
import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.vllm.cache.KVCacheOffloader;
import org.bytedeco.pytorch.llm.vllm.enterprise.AdmissionController;
import org.bytedeco.pytorch.llm.vllm.speculative.DynamicSpecLengthController;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>SGLang 企业级增强引擎</b>。
 *
 * <p>在原有 {@link SGLangEngine}（RadixAttention + 调度器 + 结构化输出）之上，
 * 补齐与 vLLM v1 / SGLang 官方对标的三大生产能力：</p>
 *
 * <ol>
 *   <li><b>准入控制</b>（{@link AdmissionController}）：
 *       百万并发下必须限流 + 排队，否则调度器会被瞬间打爆。</li>
 *   <li><b>KV 分层存储</b>（{@link KVCacheOffloader}）：
 *       显存装不下百万请求的 KV，把冷块下沉到内存/磁盘。</li>
 *   <li><b>动态投机解码</b>（{@link DynamicSpecLengthController}）：
 *       按实际接受率动态调整投机长度，无损提速。</li>
 *   <li><b>六格式统一加载</b>（{@link UnifiedModelLoader}）：
 *       ONNX / AOT / SafeTensors / GGUF / PT JIT / PT Pickle 一套代码加载。</li>
 * </ol>
 *
 * <h2>与 SGLang 官方对齐点</h2>
 * <table border="1">
 *   <caption>官方 SGLang → 本实现</caption>
 *   <tr><th>SGLang 官方</th><th>本实现</th></tr>
 *   <tr><td>RadixAttention（前缀树）</td><td>{@link RadixAttention}</td></tr>
 *   <tr><td>HiCache（三层 KV）</td><td>{@link KVCacheOffloader}</td></tr>
 *   <tr><td>EAGLE / SGLang 投机解码</td><td>{@link DynamicSpecLengthController}</td></tr>
 *   <tr><td>TokenizerManager 限流</td><td>{@link AdmissionController}</td></tr>
 *   <tr><td>多格式权重加载</td><td>{@link UnifiedModelLoader}</td></tr>
 * </table>
 */
public final class SGLangEnterpriseEngine implements AutoCloseable {

    private final SGLangConfig config;
    private final RadixAttention radix;
    private final BlockPool blockPool;
    private final KVCacheOffloader offloader;
    private final AdmissionController admission;
    private final DynamicSpecLengthController specController;
    private final UnifiedModelLoader.UnifiedModel model;

    private final AtomicLong totalRequests = new AtomicLong();
    private final AtomicLong totalPromptTokens = new AtomicLong();
    private final AtomicLong totalOutputTokens = new AtomicLong();
    private final long startNanos = System.nanoTime();

    private SGLangEnterpriseEngine(SGLangConfig config,
                                   UnifiedModelLoader.UnifiedModel model,
                                   RadixAttention radix,
                                   BlockPool blockPool,
                                   KVCacheOffloader offloader,
                                   AdmissionController admission,
                                   DynamicSpecLengthController specController) {
        this.config = config;
        this.model = model;
        this.radix = radix;
        this.blockPool = blockPool;
        this.offloader = offloader;
        this.admission = admission;
        this.specController = specController;
    }

    /** 创建企业级 SGLang 引擎。 */
    public static SGLangEnterpriseEngine create(SGLangConfig config) {
        System.out.println("[SGLang 企业级] 初始化…");

        // 六格式统一加载
        UnifiedModelLoader loader = UnifiedModelLoader
                .forPath(java.nio.file.Path.of(config.modelPath))
                .withDevice(config.device);
        UnifiedModelLoader.UnifiedModel m = loader.load();
        System.out.println("[SGLang 企业级] 模型已加载：" + m);

        // RadixAttention（前缀树缓存）
        RadixAttention radix = new RadixAttention(config.radixBlockSize);
        System.out.println("[SGLang 企业级] RadixAttention：块大小 "
                + config.radixBlockSize);

        // KV 分页块池
        BlockPool pool = new BlockPool(config.kvCacheNumBlocks,
                config.radixBlockSize, 0);
        System.out.println("[SGLang 企业级] KV 块池：" + pool.numBlocks() + " 块");

        // KV 分层
        KVCacheOffloader off = new KVCacheOffloader(config.kvCpuCapacityBytes,
                config.kvDiskCapacityBytes, config.kvDiskDir);

        // 准入控制
        AdmissionController adm = new AdmissionController(
                config.admissionRatePerSec, config.admissionBurst,
                config.admissionMaxConcurrent, config.admissionMaxQueue);

        // 动态投机
        DynamicSpecLengthController spec = config.numSpeculativeTokens > 0
                ? new DynamicSpecLengthController(1,
                    Math.max(1, config.numSpeculativeTokens), 16, 0.80, 0.50)
                : null;

        System.out.println("[SGLang 企业级] 初始化完成");
        return new SGLangEnterpriseEngine(config, m, radix, pool, off, adm, spec);
    }

    /** 提交请求（走准入控制）。 */
    public AdmissionController.Decision submit(String clientId) {
        totalRequests.incrementAndGet();
        return admission.admit(clientId, 0);
    }

    /** 记录 token。 */
    public void recordTokens(int promptTokens, int outputTokens) {
        totalPromptTokens.addAndGet(promptTokens);
        totalOutputTokens.addAndGet(outputTokens);
    }

    /** RadixAttention 前缀缓存。 */
    public RadixAttention radix() { return radix; }
    public BlockPool blockPool() { return blockPool; }
    public KVCacheOffloader offloader() { return offloader; }
    public AdmissionController admission() { return admission; }
    public DynamicSpecLengthController specController() { return specController; }
    public UnifiedModelLoader.UnifiedModel model() { return model; }
    public SGLangConfig config() { return config; }

    /** 输出吞吐（token/秒）。 */
    public double outputThroughput() {
        double e = (System.nanoTime() - startNanos) / 1e9;
        return e <= 0 ? 0 : totalOutputTokens.get() / e;
    }

    /** 指标快照。 */
    public Map<String, Object> metrics() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("总请求数", totalRequests.get());
        m.put("prompt token", totalPromptTokens.get());
        m.put("输出 token", totalOutputTokens.get());
        m.put("输出吞吐(token/s)", String.format("%.1f", outputThroughput()));
        m.put("RadixAttention 命中率", String.format("%.2f%%", radix.hitRate() * 100));
        m.put("Radix 节点数", radix.nodeCount());
        m.put("Radix 命中 token", radix.hitTokens());
        m.put("KV 块池", blockPool.metrics().toString());
        m.put("准入控制", admission.stats());
        if (specController != null) {
            m.put("投机解码", specController.stats().toString());
        }
        m.put("KV 分层", offloader.stats());
        return m;
    }

    /** 打印报告。 */
    public void printReport() {
        System.out.println("=".repeat(78));
        System.out.println(" SGLang 企业级引擎指标报告");
        System.out.println("=".repeat(78));
        metrics().forEach((k, v) -> System.out.printf("  %-24s %s%n", k, v));
        System.out.println("=".repeat(78));
    }

    @Override
    public void close() {
        try { blockPool.close(); } catch (Exception ignored) { }
        try { offloader.close(); } catch (Exception ignored) { }
        try { radix.close(); } catch (Exception ignored) { }
        System.out.println("[SGLang 企业级] 已关闭");
    }
}
