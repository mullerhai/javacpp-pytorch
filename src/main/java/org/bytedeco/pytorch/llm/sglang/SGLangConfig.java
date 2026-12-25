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

import org.bytedeco.pytorch.llm.vllm.EngineConfig;

/**
 * <b>SGLang 引擎配置</b> —— 对齐 Python {@code sglang.SGLang} / {@code ServerArgs}。
 *
 * <p>与 {@link EngineConfig}（vLLM 风格）的区别：SGLang 的核心是
 * <b>RadixAttention</b>，它以 token 序列为键做前缀共享，因此配置里多了
 * 几个和「前缀树」相关的旋钮：</p>
 *
 * <ul>
 *   <li>{@code radixBlockSize} —— 前缀树的最小共享单元（token 数），
 *       Python SGLang 默认 1（即按 token 共享），这里默认 16（性能/内存折中）；</li>
 *   <li>{@code enableRadixCache} —— 是否启用 RadixAttention 前缀缓存；</li>
 *   <li>{@code memFractionStatic} —— 静态显存占比（0–1），其余留给激活值；</li>
 *   <li>{@code chunkedPrefillSize} —— 分块 prefill 的块大小，
 *       设为 0 表示关闭分块（一次性 prefill 整个 prompt）；</li>
 *   <li>{@code overlapPrefillDecode} —— 是否让 prefill 与 decode 重叠执行
 *       （SGLang 的关键吞吐优化）；</li>
 *   <li>{@code schedulePolicy} —— {@code fcfs} / {@code lcg}（最长前缀优先）/ {@code sap}（感知注意力）</li>
 * </ul>
 *
 * <p>全部字段都有 CPU 友好的默认值，{@link #cpuDefault()} 可直接用于测试。</p>
 */
public final class SGLangConfig {

    // ---- 调度 ----
    public final int maxRunningRequests;
    public final int maxTotalTokens;
    public final int chunkedPrefillSize;
    public final boolean overlapPrefillDecode;
    public final boolean enableRadixCache;
    public final int radixBlockSize;
    public final double memFractionStatic;

    // ---- 模型 ----
    public final String modelPath;
    public final String device;
    public final int numLayers;
    public final int numHeads;
    public final int numKvHeads;
    public final int headDim;
    public final int vocabSize;
    public final int hiddenSize;

    // ---- 缓存 ----
    public final int pageSize;
    public final int maxPages;
    public final String kvCacheDtype;

    // ---- 采样 ----
    public final boolean enableRadixCacheEviction;
    public final double evictionPolicy;

    // ---- 张量并行 ----

    /** 张量并行 world size（1 = 不启用 TP）。 */
    public final int tpSize;

    /** 本卡在 TP 组内的 rank。 */
    public final int tpRank;

    /** 是否启用投机解码（draft 模型）。 */
    public final boolean enableSpeculativeDecoding;

    /** 每轮投机生成的候选 token 数 $k$。 */
    public final int speculativeNumTokens;

    // ---- 企业级增强（准入控制 / KV 分层 / 动态投机） ----

    /** KV Cache 物理块总数（分页 KV 容量上限）。 */
    public final int kvCacheNumBlocks;

    /** KV CPU 层容量上限（字节）。 */
    public final long kvCpuCapacityBytes;

    /** KV 磁盘层容量上限（字节），0 表示不启用磁盘层。 */
    public final long kvDiskCapacityBytes;

    /** KV 磁盘层目录（null 表示不启用磁盘层）。 */
    public final java.nio.file.Path kvDiskDir;

    /** 准入速率（请求/秒，每客户端）。 */
    public final double admissionRatePerSec;

    /** 令牌桶突发容量。 */
    public final double admissionBurst;

    /** 全局并发上限。 */
    public final int admissionMaxConcurrent;

    /** 每客户端最大排队长度。 */
    public final int admissionMaxQueue;

    /** 投机解码的候选 token 数（0 = 关闭）。 */
    public final int numSpeculativeTokens;

    /**
     * 等待队列的硬上限（请求数，&le; 0 = 不限制）。
     *
     * <p><b>企业级背压</b>：SGLang 上游的 {@code TokenizedGenerateReqInput} 队列
     * 是无界的，高并发下会把内存打爆。这里给出显式上限，
     * 超过则拒绝入队，让上游（HTTP 网关 / 准入控制器）做排队或返回 429。</p>
     */
    public final int maxWaitingRequests;

    private SGLangConfig(Builder b) {
        this.maxRunningRequests = b.maxRunningRequests;
        this.maxTotalTokens = b.maxTotalTokens;
        this.chunkedPrefillSize = b.chunkedPrefillSize;
        this.overlapPrefillDecode = b.overlapPrefillDecode;
        this.enableRadixCache = b.enableRadixCache;
        this.radixBlockSize = b.radixBlockSize;
        this.memFractionStatic = b.memFractionStatic;
        this.modelPath = b.modelPath;
        this.device = b.device;
        this.numLayers = b.numLayers;
        this.numHeads = b.numHeads;
        this.numKvHeads = b.numKvHeads;
        this.headDim = b.headDim;
        this.vocabSize = b.vocabSize;
        this.hiddenSize = b.hiddenSize;
        this.pageSize = b.pageSize;
        this.maxPages = b.maxPages;
        this.kvCacheDtype = b.kvCacheDtype;
        this.enableRadixCacheEviction = b.enableRadixCacheEviction;
        this.evictionPolicy = b.evictionPolicy;
        this.tpSize = b.tpSize;
        this.tpRank = b.tpRank;
        this.enableSpeculativeDecoding = b.enableSpeculativeDecoding;
        this.speculativeNumTokens = b.speculativeNumTokens;
        this.kvCacheNumBlocks = b.kvCacheNumBlocks;
        this.kvCpuCapacityBytes = b.kvCpuCapacityBytes;
        this.kvDiskCapacityBytes = b.kvDiskCapacityBytes;
        this.kvDiskDir = b.kvDiskDir;
        this.admissionRatePerSec = b.admissionRatePerSec;
        this.admissionBurst = b.admissionBurst;
        this.admissionMaxConcurrent = b.admissionMaxConcurrent;
        this.admissionMaxQueue = b.admissionMaxQueue;
        this.numSpeculativeTokens = b.numSpeculativeTokens;
        this.maxWaitingRequests = b.maxWaitingRequests;
    }

    public static Builder builder() { return new Builder(); }

    /**
     * CPU 友好的默认配置 —— 直接可用于单元测试与压测。
     */
    public static SGLangConfig cpuDefault() {
        return builder()
                .maxRunningRequests(16)
                .maxTotalTokens(4096)
                .chunkedPrefillSize(256)
                .overlapPrefillDecode(true)
                .enableRadixCache(true)
                .radixBlockSize(16)
                .memFractionStatic(0.8)
                .device("cpu")
                .pageSize(16)
                .maxPages(512)
                .build();
    }

    /**
     * 从 vLLM 的 {@link EngineConfig} 转一份 SGLang 配置（模型维度对齐）。
     */
    public static SGLangConfig fromEngineConfig(EngineConfig ec) {
        return builder()
                .maxRunningRequests(ec.maxNumSeqs)
                .maxTotalTokens(ec.maxNumBatchedTokens)
                .chunkedPrefillSize(ec.maxNumBatchedTokens)
                .device(ec.device)
                .numLayers(ec.numLayers)
                .numHeads(ec.numHeads)
                .numKvHeads(ec.numHeads)
                .headDim(ec.headDim)
                .vocabSize(ec.vocabSize)
                .pageSize(ec.blockSize)
                .maxPages(ec.maxBlocks)
                .build();
    }

    public Builder toBuilder() {
        return builder()
                .maxRunningRequests(maxRunningRequests)
                .maxTotalTokens(maxTotalTokens)
                .chunkedPrefillSize(chunkedPrefillSize)
                .overlapPrefillDecode(overlapPrefillDecode)
                .enableRadixCache(enableRadixCache)
                .radixBlockSize(radixBlockSize)
                .memFractionStatic(memFractionStatic)
                .modelPath(modelPath)
                .device(device)
                .numLayers(numLayers)
                .numHeads(numHeads)
                .numKvHeads(numKvHeads)
                .headDim(headDim)
                .vocabSize(vocabSize)
                .hiddenSize(hiddenSize)
                .pageSize(pageSize)
                .maxPages(maxPages)
                .kvCacheDtype(kvCacheDtype)
                .enableRadixCacheEviction(enableRadixCacheEviction)
                .evictionPolicy(evictionPolicy)
                .tpSize(tpSize)
                .tpRank(tpRank)
                .enableSpeculativeDecoding(enableSpeculativeDecoding)
                .speculativeNumTokens(speculativeNumTokens);
    }

    /**
     * 生成 TP 切分规划器（需要完整的模型维度）。
     */
    public SGLangTensorParallel tensorParallelPlanner() {
        return new SGLangTensorParallel(tpSize, tpRank,
                numHeads, numKvHeads, headDim, hiddenSize,
                intermediateSize());
    }

    /** MLP 中间层维度（从 hiddenSize 按标准 4 倍推算，或显式设置）。 */
    public int intermediateSize() {
        return hiddenSize * 4;
    }

    @Override
    public String toString() {
        return "SGLangConfig{reqs=" + maxRunningRequests
                + ", tokens=" + maxTotalTokens
                + ", chunkPrefill=" + chunkedPrefillSize
                + ", overlap=" + overlapPrefillDecode
                + ", radix=" + (enableRadixCache ? radixBlockSize : 0)
                + ", pages=" + maxPages + "x" + pageSize
                + ", layers=" + numLayers + ", heads=" + numHeads
                + ", kvHeads=" + numKvHeads + ", headDim=" + headDim
                + ", tp=" + tpRank + "/" + tpSize
                + ", specDec=" + (enableSpeculativeDecoding ? speculativeNumTokens : 0)
                + ", device=" + device + "}";
    }

    /** 调度策略。 */
    public enum SchedulePolicy {
        /** 先来先服务。 */
        FCFS,
        /** 最长公共前缀优先 —— RadixAttention 的默认策略，最大化前缀命中。 */
        LCG,
        /** 感知注意力 —— 依据请求的注意力分布估算代价。 */
        SAP
    }

    public static final class Builder {
        private int maxRunningRequests = 16;
        private int maxTotalTokens = 4096;
        private int chunkedPrefillSize = 256;
        private boolean overlapPrefillDecode = true;
        private boolean enableRadixCache = true;
        private int radixBlockSize = 16;
        private double memFractionStatic = 0.8;
        private String modelPath = "";
        private String device = "cpu";
        private int numLayers = 0;
        private int numHeads = 0;
        private int numKvHeads = 0;
        private int headDim = 0;
        private int vocabSize = 0;
        private int hiddenSize = 0;
        private int pageSize = 16;
        private int maxPages = 512;
        private String kvCacheDtype = "float16";
        private boolean enableRadixCacheEviction = true;
        private double evictionPolicy = 0.2;
        private int tpSize = 1;
        private int tpRank = 0;
        private boolean enableSpeculativeDecoding = false;
        private int speculativeNumTokens = 4;

        // ---- 企业级增强默认值 ----
        private int kvCacheNumBlocks = 4096;
        private long kvCpuCapacityBytes = 8L * 1024 * 1024 * 1024;
        private long kvDiskCapacityBytes = 0L;
        private java.nio.file.Path kvDiskDir = null;
        private double admissionRatePerSec = 1000.0;
        private double admissionBurst = 2000.0;
        private int admissionMaxConcurrent = 4096;
        private int admissionMaxQueue = 100000;
        private int numSpeculativeTokens = 0;
        private int maxWaitingRequests = 0;

        public Builder kvCacheNumBlocks(int v) { this.kvCacheNumBlocks = v; return this; }
        public Builder kvCpuCapacityBytes(long v) { this.kvCpuCapacityBytes = v; return this; }
        public Builder kvDiskCapacityBytes(long v) { this.kvDiskCapacityBytes = v; return this; }
        public Builder kvDiskDir(java.nio.file.Path v) { this.kvDiskDir = v; return this; }
        public Builder admissionRatePerSec(double v) { this.admissionRatePerSec = v; return this; }
        public Builder admissionBurst(double v) { this.admissionBurst = v; return this; }
        public Builder admissionMaxConcurrent(int v) { this.admissionMaxConcurrent = v; return this; }
        public Builder admissionMaxQueue(int v) { this.admissionMaxQueue = v; return this; }
        public Builder numSpeculativeTokens(int v) { this.numSpeculativeTokens = v; return this; }
        /** 等待队列上限（&le; 0 = 不限制）；用于背压。 */
        public Builder maxWaitingRequests(int v) { this.maxWaitingRequests = v; return this; }

        public Builder maxRunningRequests(int v) { this.maxRunningRequests = v; return this; }
        public Builder maxTotalTokens(int v) { this.maxTotalTokens = v; return this; }
        public Builder chunkedPrefillSize(int v) { this.chunkedPrefillSize = v; return this; }
        public Builder overlapPrefillDecode(boolean v) { this.overlapPrefillDecode = v; return this; }
        public Builder enableRadixCache(boolean v) { this.enableRadixCache = v; return this; }
        public Builder radixBlockSize(int v) { this.radixBlockSize = v; return this; }
        public Builder memFractionStatic(double v) { this.memFractionStatic = v; return this; }
        public Builder modelPath(String v) { this.modelPath = v == null ? "" : v; return this; }
        public Builder device(String v) { this.device = v == null ? "cpu" : v; return this; }
        public Builder numLayers(int v) { this.numLayers = v; return this; }
        public Builder numHeads(int v) { this.numHeads = v; return this; }
        public Builder numKvHeads(int v) { this.numKvHeads = v; return this; }
        public Builder headDim(int v) { this.headDim = v; return this; }
        public Builder vocabSize(int v) { this.vocabSize = v; return this; }
        public Builder hiddenSize(int v) { this.hiddenSize = v; return this; }
        public Builder pageSize(int v) { this.pageSize = v; return this; }
        public Builder maxPages(int v) { this.maxPages = v; return this; }
        public Builder kvCacheDtype(String v) { this.kvCacheDtype = v == null ? "float16" : v; return this; }
        public Builder enableRadixCacheEviction(boolean v) { this.enableRadixCacheEviction = v; return this; }
        public Builder evictionPolicy(double v) { this.evictionPolicy = v; return this; }

        /** 张量并行 world size（1 = 不启用）。 */
        public Builder tpSize(int v) { this.tpSize = v; return this; }
        /** 本卡在 TP 组内的 rank。 */
        public Builder tpRank(int v) { this.tpRank = v; return this; }
        /** 是否启用投机解码。 */
        public Builder enableSpeculativeDecoding(boolean v) { this.enableSpeculativeDecoding = v; return this; }
        /** 每轮投机生成的候选 token 数。 */
        public Builder speculativeNumTokens(int v) { this.speculativeNumTokens = v; return this; }

        public SGLangConfig build() {
            if (maxRunningRequests <= 0) {
                throw new IllegalArgumentException("maxRunningRequests must be > 0");
            }
            if (maxTotalTokens <= 0) {
                throw new IllegalArgumentException("maxTotalTokens must be > 0");
            }
            if (chunkedPrefillSize < 0) {
                throw new IllegalArgumentException("chunkedPrefillSize must be >= 0");
            }
            if (radixBlockSize <= 0) {
                throw new IllegalArgumentException("radixBlockSize must be > 0");
            }
            if (pageSize <= 0) {
                throw new IllegalArgumentException("pageSize must be > 0");
            }
            if (maxPages <= 0) {
                throw new IllegalArgumentException("maxPages must be > 0");
            }
            if (memFractionStatic <= 0 || memFractionStatic > 1.0) {
                throw new IllegalArgumentException("memFractionStatic must be in (0, 1]");
            }
            if (numKvHeads <= 0) numKvHeads = numHeads;
            if (tpSize <= 0) throw new IllegalArgumentException("tpSize must be > 0");
            if (tpRank < 0 || tpRank >= tpSize) {
                throw new IllegalArgumentException(
                        "tpRank=" + tpRank + " out of range [0," + tpSize + ")");
            }
            if (speculativeNumTokens <= 0) {
                throw new IllegalArgumentException("speculativeNumTokens must be > 0");
            }
            if (maxWaitingRequests < 0) {
                throw new IllegalArgumentException("maxWaitingRequests must be >= 0");
            }
            return new SGLangConfig(this);
        }
    }
}
