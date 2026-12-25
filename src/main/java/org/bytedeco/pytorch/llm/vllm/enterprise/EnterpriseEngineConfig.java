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

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>企业级推理引擎配置</b> —— 把 vLLM v1 的核心子系统映射到本项目。
 *
 * <p>对齐 vLLM v1 的配置项：</p>
 * <table border="1">
 *   <caption>vLLM v1 → 本项目</caption>
 *   <tr><th>vLLM v1</th><th>本项目</th><th>说明</th></tr>
 *   <tr><td>{@code gpu_memory_utilization}</td><td>{@code gpuMemoryUtilization}</td><td>显存占用比例</td></tr>
 *   <tr><td>{@code block_size}</td><td>{@link BlockPool#blockSize()}</td><td>KV 分页大小</td></tr>
 *   <tr><td>{@code max_num_seqs}</td><td>{@code maxConcurrentSeqs}</td><td>最大并发序列</td></tr>
 *   <tr><td>{@code max_num_batched_tokens}</td><td>{@code maxNumBatchedTokens}</td><td>单步 token 预算</td></tr>
 *   <tr><td>{@code enable_prefix_caching}</td><td>{@code enablePrefixCaching}</td><td>前缀缓存</td></tr>
 *   <tr><td>{@code num_speculative_tokens}</td><td>{@link DynamicSpecLengthController}</td><td>投机解码</td></tr>
 *   <tr><td>{@code swap_space_bytes}</td><td>{@link KVCacheOffloader}</td><td>KV 换出</td></tr>
 *   <tr><td>准入控制</td><td>{@link AdmissionController}</td><td>限流 + 背压</td></tr>
 * </table>
 */
public final class EnterpriseEngineConfig {

    private int blockSize = BlockPool.DEFAULT_BLOCK_SIZE;
    private int numBlocks = 4096;
    private int maxConcurrentSeqs = 4096;
    private int maxNumBatchedTokens = 8192;
    private int chunkedPrefillSize = 2048;
    private boolean enablePrefixCaching = true;
    private boolean enableChunkedPrefill = true;
    private int numSpeculativeTokens = 0;
    private int specMinK = 1;
    private int specMaxK = 8;
    private int specWindowSize = 16;
    private double specUpperThreshold = 0.80;
    private double specLowerThreshold = 0.50;
    private long kvCpuCapacityBytes = 8L * 1024 * 1024 * 1024;
    private long kvDiskCapacityBytes = 0L;
    private Path kvDiskDir;
    private double admissionRatePerSec = 1000.0;
    private double admissionBurst = 2000.0;
    private int admissionMaxConcurrent = 4096;
    private int admissionMaxQueue = 100000;
    private String device = "mps";
    private String modelPath;

    public int blockSize() { return blockSize; }
    public EnterpriseEngineConfig blockSize(int v) { this.blockSize = v; return this; }

    public int numBlocks() { return numBlocks; }
    public EnterpriseEngineConfig numBlocks(int v) { this.numBlocks = v; return this; }

    public int maxConcurrentSeqs() { return maxConcurrentSeqs; }
    public EnterpriseEngineConfig maxConcurrentSeqs(int v) { this.maxConcurrentSeqs = v; return this; }

    public int maxNumBatchedTokens() { return maxNumBatchedTokens; }
    public EnterpriseEngineConfig maxNumBatchedTokens(int v) { this.maxNumBatchedTokens = v; return this; }

    public int chunkedPrefillSize() { return chunkedPrefillSize; }
    public EnterpriseEngineConfig chunkedPrefillSize(int v) { this.chunkedPrefillSize = v; return this; }

    public boolean enablePrefixCaching() { return enablePrefixCaching; }
    public EnterpriseEngineConfig enablePrefixCaching(boolean v) { this.enablePrefixCaching = v; return this; }

    public boolean enableChunkedPrefill() { return enableChunkedPrefill; }
    public EnterpriseEngineConfig enableChunkedPrefill(boolean v) { this.enableChunkedPrefill = v; return this; }

    public int numSpeculativeTokens() { return numSpeculativeTokens; }
    public EnterpriseEngineConfig numSpeculativeTokens(int v) { this.numSpeculativeTokens = v; return this; }

    public int specMinK() { return specMinK; }
    public EnterpriseEngineConfig specMinK(int v) { this.specMinK = v; return this; }

    public int specMaxK() { return specMaxK; }
    public EnterpriseEngineConfig specMaxK(int v) { this.specMaxK = v; return this; }

    public int specWindowSize() { return specWindowSize; }
    public EnterpriseEngineConfig specWindowSize(int v) { this.specWindowSize = v; return this; }

    public double specUpperThreshold() { return specUpperThreshold; }
    public EnterpriseEngineConfig specUpperThreshold(double v) { this.specUpperThreshold = v; return this; }

    public double specLowerThreshold() { return specLowerThreshold; }
    public EnterpriseEngineConfig specLowerThreshold(double v) { this.specLowerThreshold = v; return this; }

    public long kvCpuCapacityBytes() { return kvCpuCapacityBytes; }
    public EnterpriseEngineConfig kvCpuCapacityBytes(long v) { this.kvCpuCapacityBytes = v; return this; }

    public long kvDiskCapacityBytes() { return kvDiskCapacityBytes; }
    public EnterpriseEngineConfig kvDiskCapacityBytes(long v) { this.kvDiskCapacityBytes = v; return this; }

    public Path kvDiskDir() { return kvDiskDir; }
    public EnterpriseEngineConfig kvDiskDir(Path v) { this.kvDiskDir = v; return this; }

    public double admissionRatePerSec() { return admissionRatePerSec; }
    public EnterpriseEngineConfig admissionRatePerSec(double v) { this.admissionRatePerSec = v; return this; }

    public double admissionBurst() { return admissionBurst; }
    public EnterpriseEngineConfig admissionBurst(double v) { this.admissionBurst = v; return this; }

    public int admissionMaxConcurrent() { return admissionMaxConcurrent; }
    public EnterpriseEngineConfig admissionMaxConcurrent(int v) { this.admissionMaxConcurrent = v; return this; }

    public int admissionMaxQueue() { return admissionMaxQueue; }
    public EnterpriseEngineConfig admissionMaxQueue(int v) { this.admissionMaxQueue = v; return this; }

    public String device() { return device; }
    public EnterpriseEngineConfig device(String v) { this.device = v; return this; }

    public String modelPath() { return modelPath; }
    public EnterpriseEngineConfig modelPath(String v) { this.modelPath = v; return this; }

    /** 构造块池。 */
    public BlockPool newBlockPool() {
        return new BlockPool(numBlocks, blockSize, 0);
    }

    /** 构造 KV offloader。 */
    public KVCacheOffloader newOffloader() {
        return new KVCacheOffloader(kvCpuCapacityBytes, kvDiskCapacityBytes, kvDiskDir);
    }

    /** 构造准入控制器。 */
    public AdmissionController newAdmissionController() {
        return new AdmissionController(admissionRatePerSec, admissionBurst,
                admissionMaxConcurrent, admissionMaxQueue);
    }

    /** 构造动态投机长度控制器（未启用投机解码时返回 null）。 */
    public DynamicSpecLengthController newSpecController() {
        if (numSpeculativeTokens <= 0) return null;
        return new DynamicSpecLengthController(specMinK, Math.max(specMinK, specMaxK),
                specWindowSize, specUpperThreshold, specLowerThreshold);
    }

    /** 构造模型加载器。 */
    public UnifiedModelLoader newModelLoader() {
        UnifiedModelLoader l = UnifiedModelLoader.forPath(Path.of(modelPath)).withDevice(device);
        return l;
    }

    /** 转成可读快照。 */
    public Map<String, Object> snapshot() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("设备", device);
        m.put("模型", modelPath);
        m.put("块大小", blockSize);
        m.put("块数", numBlocks);
        m.put("最大并发序列", maxConcurrentSeqs);
        m.put("单步 token 预算", maxNumBatchedTokens);
        m.put("分块 prefill 尺寸", chunkedPrefillSize);
        m.put("启用前缀缓存", enablePrefixCaching);
        m.put("启用分块 prefill", enableChunkedPrefill);
        m.put("投机 token 数", numSpeculativeTokens);
        m.put("KV CPU 容量", kvCpuCapacityBytes);
        m.put("KV 磁盘容量", kvDiskCapacityBytes);
        m.put("准入速率/秒", admissionRatePerSec);
        m.put("准入并发上限", admissionMaxConcurrent);
        return m;
    }

    @Override
    public String toString() {
        return "引擎配置" + snapshot();
    }
}
