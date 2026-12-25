/*
 * oMLX 1:1 企业级复刻 —— 引擎配置。
 *
 * 对齐上游 oMLX 的 omlx/scheduler.py::SchedulerConfig 与 omlx/engine/batched.py::BatchedEngine。
 *
 * <p>上游 oMLX 是针对 Apple Silicon (Metal / MPS) 的高性能 LLM 推理框架，
 * 核心特性：
 * <ul>
 *   <li>连续批处理（Continuous Batching）—— 通过 mlx-lm 的 BatchGenerator；</li>
 *   <li>分页 KV 缓存（PagedCacheManager）—— vLLM 风格的块分配 + 引用计数；</li>
 *   <li>块感知前缀缓存（BlockAwarePrefixCache）—— 内容哈希链式前缀复用；</li>
 *   <li>分层 KV 缓存（内存热层 + SSD 冷层）—— 跨会话持久化复用；</li>
 *   <li>投机解码 / 投机 prefill；</li>
 *   <li>chunked prefill 与 decode 公平性调度（decode_fairness）。</li>
 * </ul>
 *
 * <p>本类在 Java 侧 1:1 复刻上述配置项，字段名与语义与上游保持一致，
 * 便于逐项对拍验证。</p>
 */
package org.bytedeco.pytorch.omlx;

import java.util.ArrayList;
import java.util.List;

/**
 * oMLX 引擎配置（1:1 对齐上游 {@code omlx/scheduler.py::SchedulerConfig}）。
 *
 * <p>使用 {@link Builder} 构造，与上游的 dataclass 默认值一一对应。</p>
 */
public final class OMLXConfig {

    // ==================================================================
    // 调度参数（对齐上游 SchedulerConfig）
    // ==================================================================

    /** 单批最大并发请求数（上游 {@code max_num_seqs}）。 */
    private final int maxNumSeqs;
    /** 单步最大处理 token 数（上游 {@code max_num_batched_tokens}）。 */
    private final int maxNumBatchedTokens;
    /** 调度策略（上游 {@code policy}）。 */
    private final SchedulePolicy policy;
    /** 补全批大小（上游 {@code completion_batch_size}）。 */
    private final int completionBatchSize;
    /** embedding 输入分块大小（上游 {@code embedding_batch_size}）。 */
    private final int embeddingBatchSize;
    /** prefill 分块步长（上游 {@code prefill_step_size}）。 */
    private final int prefillStepSize;
    /** 是否启用 chunked prefill（上游 {@code chunked_prefill}）。 */
    private final boolean chunkedPrefill;
    /** 是否 prefill 优先（上游 {@code prefill_speed_priority}）。 */
    private final boolean prefillSpeedPriority;
    /** decode 公平性（上游 {@code decode_fairness}）—— prefill 让位给正在 decode 的请求。 */
    private final boolean decodeFairness;
    /** 自适应 decode 份额（上游 {@code adaptive_decode_share}）。 */
    private final boolean adaptiveDecodeShare;

    // ==================================================================
    // 分页缓存参数（对齐上游 paged cache settings）
    // ==================================================================

    /** 每块 token 数（上游 {@code paged_cache_block_size}）。 */
    private final int blockSize;
    /** 最大块数（上游 {@code max_cache_blocks}，null = 按可用内存自动计算）。 */
    private final Integer maxCacheBlocks;
    /** 初始块数（上游 {@code initial_cache_blocks}）—— 动态增长到 max。 */
    private final int initialCacheBlocks;

    // ==================================================================
    // 分层缓存（内存热层 + SSD 冷层，对齐上游 paged SSD cache settings）
    // ==================================================================

    /** SSD 缓存目录（上游 {@code paged_ssd_cache_dir}，null = 禁用）。 */
    private final String pagedSsdCacheDir;
    /** 仅使用内存热层（上游 {@code hot_cache_only}）。 */
    private final boolean hotCacheOnly;
    /** 写穿透：保存即同时落盘（上游 {@code hot_cache_write_through}）。 */
    private final boolean hotCacheWriteThrough;
    /** SSD 缓存最大容量（上游 {@code paged_ssd_cache_max_size}，默认 100GB）。 */
    private final long pagedSsdCacheMaxSize;
    /** SSD 缓存自动定容（上游 {@code paged_ssd_cache_auto_size}）。 */
    private final boolean pagedSsdCacheAutoSize;
    /** 内存热层容量（字节，上游 {@code hot_cache_max_size}，0 = 禁用）。 */
    private final long hotCacheMaxSize;

    // ==================================================================
    // 模型标识（用于跨模型缓存隔离，对齐上游 model_name / model_path）
    // ==================================================================

    /** 模型名（上游 {@code model_name}）—— 参与块哈希，隔离不同模型的缓存。 */
    private final String modelName;
    /** 模型路径（上游 {@code model_path}）。 */
    private final String modelPath;
    /** 模型格式（ONNX / AOT / SafeTensors / GGUF / PT TorchScript / PT Pickle）。 */
    private final String modelFormat;

    // ==================================================================
    // 设备与内存
    // ==================================================================

    /** 设备类型（mps / cuda / cpu / auto）。 */
    private final String device;
    /** KV 缓存显存占用比例（上游按可用内存自动推算块数）。 */
    private final float kvCacheUtilization;
    /** GC 清理间隔（步数，上游 {@code gc_cleanup_interval}，0 = 禁用）。 */
    private final int gcCleanupInterval;
    /** MLX 缓存清理间隔（步数，上游 {@code mlx_cache_cleanup_interval}）。 */
    private final int mlxCacheCleanupInterval;

    // ==================================================================
    // 准入控制
    // ==================================================================

    /** 等待队列上限（超过则抛 {@link OMLXOverloadedException}）。 */
    private final int maxWaitingRequests;
    /** 投机解码：草稿模型步数（0 = 禁用）。 */
    private final int speculativeNumSteps;
    /** 投机解码：草稿模型 token 数。 */
    private final int speculativeNumDraftTokens;

    private OMLXConfig(Builder b) {
        this.maxNumSeqs = b.maxNumSeqs;
        this.maxNumBatchedTokens = b.maxNumBatchedTokens;
        this.policy = b.policy;
        this.completionBatchSize = b.completionBatchSize;
        this.embeddingBatchSize = b.embeddingBatchSize;
        this.prefillStepSize = b.prefillStepSize;
        this.chunkedPrefill = b.chunkedPrefill;
        this.prefillSpeedPriority = b.prefillSpeedPriority;
        this.decodeFairness = b.decodeFairness;
        this.adaptiveDecodeShare = b.adaptiveDecodeShare;
        this.blockSize = b.blockSize;
        this.maxCacheBlocks = b.maxCacheBlocks;
        this.initialCacheBlocks = b.initialCacheBlocks;
        this.pagedSsdCacheDir = b.pagedSsdCacheDir;
        this.hotCacheOnly = b.hotCacheOnly;
        this.hotCacheWriteThrough = b.hotCacheWriteThrough;
        this.pagedSsdCacheMaxSize = b.pagedSsdCacheMaxSize;
        this.pagedSsdCacheAutoSize = b.pagedSsdCacheAutoSize;
        this.hotCacheMaxSize = b.hotCacheMaxSize;
        this.modelName = b.modelName;
        this.modelPath = b.modelPath;
        this.modelFormat = b.modelFormat;
        this.device = b.device;
        this.kvCacheUtilization = b.kvCacheUtilization;
        this.gcCleanupInterval = b.gcCleanupInterval;
        this.mlxCacheCleanupInterval = b.mlxCacheCleanupInterval;
        this.maxWaitingRequests = b.maxWaitingRequests;
        this.speculativeNumSteps = b.speculativeNumSteps;
        this.speculativeNumDraftTokens = b.speculativeNumDraftTokens;
    }

    // ---- getters ----------------------------------------------------------

    public int maxNumSeqs() { return maxNumSeqs; }
    public int maxNumBatchedTokens() { return maxNumBatchedTokens; }
    public SchedulePolicy policy() { return policy; }
    public int completionBatchSize() { return completionBatchSize; }
    public int embeddingBatchSize() { return embeddingBatchSize; }
    public int prefillStepSize() { return prefillStepSize; }
    public boolean chunkedPrefill() { return chunkedPrefill; }
    public boolean prefillSpeedPriority() { return prefillSpeedPriority; }
    public boolean decodeFairness() { return decodeFairness; }
    public boolean adaptiveDecodeShare() { return adaptiveDecodeShare; }
    public int blockSize() { return blockSize; }
    public Integer maxCacheBlocks() { return maxCacheBlocks; }
    public int initialCacheBlocks() { return initialCacheBlocks; }
    public String pagedSsdCacheDir() { return pagedSsdCacheDir; }
    public boolean hotCacheOnly() { return hotCacheOnly; }
    public boolean hotCacheWriteThrough() { return hotCacheWriteThrough; }
    public long pagedSsdCacheMaxSize() { return pagedSsdCacheMaxSize; }
    public boolean pagedSsdCacheAutoSize() { return pagedSsdCacheAutoSize; }
    public long hotCacheMaxSize() { return hotCacheMaxSize; }
    public String modelName() { return modelName; }
    public String modelPath() { return modelPath; }
    public String modelFormat() { return modelFormat; }
    public String device() { return device; }
    public float kvCacheUtilization() { return kvCacheUtilization; }
    public int gcCleanupInterval() { return gcCleanupInterval; }
    public int mlxCacheCleanupInterval() { return mlxCacheCleanupInterval; }
    public int maxWaitingRequests() { return maxWaitingRequests; }
    public int speculativeNumSteps() { return speculativeNumSteps; }
    public int speculativeNumDraftTokens() { return speculativeNumDraftTokens; }

    /** 是否启用 SSD 冷层（对齐上游 {@code paged_ssd_cache_dir is not None}）。 */
    public boolean ssdTierEnabled() { return pagedSsdCacheDir != null && !pagedSsdCacheDir.isEmpty(); }

    /** 是否启用内存热层（对齐上游 {@code hot_cache_max_size > 0}）。 */
    public boolean hotTierEnabled() { return hotCacheMaxSize > 0L; }

    @Override
    public String toString() {
        return "OMLXConfig{"
                + "model=" + modelName
                + ", format=" + modelFormat
                + ", device=" + device
                + ", maxNumSeqs=" + maxNumSeqs
                + ", maxNumBatchedTokens=" + maxNumBatchedTokens
                + ", blockSize=" + blockSize
                + ", policy=" + policy
                + ", chunkedPrefill=" + chunkedPrefill
                + ", ssdTier=" + ssdTierEnabled()
                + ", hotTier=" + hotTierEnabled()
                + '}';
    }

    // ==================================================================
    // Builder（默认值 1:1 对齐上游 dataclass）
    // ==================================================================

    /** 调度策略（对齐上游 {@code SchedulingPolicy}）。 */
    public enum SchedulePolicy {
        /** 先来先服务（上游 {@code FCFS}）。 */
        FCFS,
        /** 最短 prefill 优先（上游 {@code SHORTEST_PREFILL}）。 */
        SHORTEST_PREFILL,
        /** 最长前缀匹配优先（上游 {@code LPM}）。 */
        LPM
    }

    public static Builder builder() { return new Builder(); }

    /** 配置构造器，默认值与上游 {@code SchedulerConfig} 完全一致。 */
    public static final class Builder {
        private int maxNumSeqs = 256;
        private int maxNumBatchedTokens = 8192;
        private SchedulePolicy policy = SchedulePolicy.FCFS;
        private int completionBatchSize = 32;
        private int embeddingBatchSize = 32;
        private int prefillStepSize = 2048;
        private boolean chunkedPrefill = false;
        private boolean prefillSpeedPriority = false;
        private boolean decodeFairness = true;
        private boolean adaptiveDecodeShare = true;
        private int blockSize = 256;
        private Integer maxCacheBlocks = null;
        private int initialCacheBlocks = 256;
        private String pagedSsdCacheDir = null;
        private boolean hotCacheOnly = false;
        private boolean hotCacheWriteThrough = false;
        private long pagedSsdCacheMaxSize = 100L * 1024L * 1024L * 1024L;
        private boolean pagedSsdCacheAutoSize = false;
        private long hotCacheMaxSize = 0L;
        private String modelName = "";
        private String modelPath = "";
        private String modelFormat = "";
        private String device = "auto";
        private float kvCacheUtilization = 0.8f;
        private int gcCleanupInterval = 0;
        private int mlxCacheCleanupInterval = 512;
        private int maxWaitingRequests = 65536;
        private int speculativeNumSteps = 0;
        private int speculativeNumDraftTokens = 0;

        public Builder maxNumSeqs(int v) { this.maxNumSeqs = v; return this; }
        public Builder maxNumBatchedTokens(int v) { this.maxNumBatchedTokens = v; return this; }
        public Builder policy(SchedulePolicy v) { this.policy = v; return this; }
        public Builder completionBatchSize(int v) { this.completionBatchSize = v; return this; }
        public Builder embeddingBatchSize(int v) { this.embeddingBatchSize = v; return this; }
        public Builder prefillStepSize(int v) { this.prefillStepSize = v; return this; }
        public Builder chunkedPrefill(boolean v) { this.chunkedPrefill = v; return this; }
        public Builder prefillSpeedPriority(boolean v) { this.prefillSpeedPriority = v; return this; }
        public Builder decodeFairness(boolean v) { this.decodeFairness = v; return this; }
        public Builder adaptiveDecodeShare(boolean v) { this.adaptiveDecodeShare = v; return this; }
        public Builder blockSize(int v) { this.blockSize = v; return this; }
        public Builder maxCacheBlocks(Integer v) { this.maxCacheBlocks = v; return this; }
        public Builder initialCacheBlocks(int v) { this.initialCacheBlocks = v; return this; }
        public Builder pagedSsdCacheDir(String v) { this.pagedSsdCacheDir = v; return this; }
        public Builder hotCacheOnly(boolean v) { this.hotCacheOnly = v; return this; }
        public Builder hotCacheWriteThrough(boolean v) { this.hotCacheWriteThrough = v; return this; }
        public Builder pagedSsdCacheMaxSize(long v) { this.pagedSsdCacheMaxSize = v; return this; }
        public Builder pagedSsdCacheAutoSize(boolean v) { this.pagedSsdCacheAutoSize = v; return this; }
        public Builder hotCacheMaxSize(long v) { this.hotCacheMaxSize = v; return this; }
        public Builder modelName(String v) { this.modelName = v; return this; }
        public Builder modelPath(String v) { this.modelPath = v; return this; }
        public Builder modelFormat(String v) { this.modelFormat = v; return this; }
        public Builder device(String v) { this.device = v; return this; }
        public Builder kvCacheUtilization(float v) { this.kvCacheUtilization = v; return this; }
        public Builder gcCleanupInterval(int v) { this.gcCleanupInterval = v; return this; }
        public Builder mlxCacheCleanupInterval(int v) { this.mlxCacheCleanupInterval = v; return this; }
        public Builder maxWaitingRequests(int v) { this.maxWaitingRequests = v; return this; }
        public Builder speculativeNumSteps(int v) { this.speculativeNumSteps = v; return this; }
        public Builder speculativeNumDraftTokens(int v) { this.speculativeNumDraftTokens = v; return this; }

        public OMLXConfig build() { return new OMLXConfig(this); }
    }

    /** 供子类/测试用的可列举字段名。 */
    public List<String> fieldNames() {
        List<String> names = new ArrayList<>();
        names.add("max_num_seqs"); names.add("max_num_batched_tokens"); names.add("policy");
        names.add("completion_batch_size"); names.add("embedding_batch_size");
        names.add("prefill_step_size"); names.add("chunked_prefill");
        names.add("prefill_speed_priority"); names.add("decode_fairness");
        names.add("adaptive_decode_share"); names.add("paged_cache_block_size");
        names.add("max_cache_blocks"); names.add("initial_cache_blocks");
        names.add("paged_ssd_cache_dir"); names.add("hot_cache_only");
        names.add("hot_cache_write_through"); names.add("paged_ssd_cache_max_size");
        names.add("paged_ssd_cache_auto_size"); names.add("hot_cache_max_size");
        names.add("model_name"); names.add("model_path");
        return names;
    }
}
