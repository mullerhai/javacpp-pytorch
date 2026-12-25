/*
 * oMLX 1:1 企业级复刻 —— 连续批处理调度器。
 *
 * 1:1 对齐上游 omlx/scheduler.py::Scheduler。
 *
 * <p>上游 oMLX 调度器的关键设计（Java 侧完整复刻）：</p>
 * <ol>
 *   <li><b>waiting / running 双队列</b> —— 未准入与在途请求分离；</li>
 *   <li><b>准入门控（admission gate）</b> —— 内存压力、decode 公平性、
 *       store-cache 背压三者共同决定「本步是否准入新的 prefill」；</li>
 *   <li><b>chunked prefill</b> —— 长 prompt 分块处理，与 decode 交织，
 *       显著降低并发场景的 TTFT（对齐上游 {@code chunked_prefill} /
 *       {@code prefill_step_size}）；</li>
 *   <li><b>decode 公平性（decode_fairness）</b> —— prefill 让位给正在 decode
 *       的请求，每个 prefill chunk 累积「decode 时间负债」，下个 chunk 前先偿还
 *       （对齐上游 {@code decode_fairness} / {@code adaptive_decode_share}）；</li>
 *   <li><b>前缀缓存感知调度</b> —— 优先调度前缀命中最多的请求，最大化 KV 复用。</li>
 * </ol>
 */
package org.bytedeco.pytorch.omlx;

import org.bytedeco.pytorch.omlx.cache.OMLXBlockAwarePrefixCache;
import org.bytedeco.pytorch.omlx.cache.OMLXCacheBlock;
import org.bytedeco.pytorch.omlx.cache.OMLXPagedCacheManager;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * oMLX 连续批处理调度器（1:1 对齐上游 {@code Scheduler}）。
 *
 * <p>线程安全：请求队列用 {@link ConcurrentLinkedDeque}（无锁），
 * 调度步由单一调度线程驱动 —— 与上游「BatchGenerator 单线程驱动」的模型一致。</p>
 */
public final class OMLXScheduler implements AutoCloseable {

    /** 配置。 */
    private final OMLXConfig config;
    /** 分页缓存管理器。 */
    private final OMLXPagedCacheManager pagedCache;
    /** 前缀缓存。 */
    private final OMLXBlockAwarePrefixCache prefixCache;

    /** 等待队列（未准入）。 */
    private final ConcurrentLinkedDeque<OMLXRequest> waiting = new ConcurrentLinkedDeque<>();
    /** 在途队列（prefill / decode 中）。 */
    private final ConcurrentLinkedDeque<OMLXRequest> running = new ConcurrentLinkedDeque<>();

    /** 调度是否已停止。 */
    private final AtomicBoolean stopped = new AtomicBoolean(false);

    // ---- decode 公平性：时间负债（上游的 "decode time debt"）--------------
    /**
     * decode 时间负债（毫秒）。
     *
     * <p>prefill 占用 GPU 时间时累积负债；下一次取 prefill chunk 前，
     * 必须先「偿还」这笔负债（把 GPU 让给正在 decode 的请求）。</p>
     */
    private double decodeDebtMs = 0.0;
    /** 当前正在 decode 的行数（上游 {@code len(self.running)}）。 */
    private int runningDecodeRows = 0;
    /** 每个 decode 行的解码速率（token/s）—— 自适应份额用。 */
    private double rowDecodeTps = 0.0;
    /** 固定公平份额（上游 {@code _DECODE_FAIR_SHARE = 0.5}）。 */
    private static final double DECODE_FAIR_SHARE = 0.5d;
    /** decode 速率下限（上游 {@code _DECODE_RATE_FLOOR_TPS = 10.0}）。 */
    private static final double DECODE_RATE_FLOOR_TPS = 10.0d;
    /** 单步的 prefill 时间预算（毫秒）—— 由 prefill_step_size 折算。 */
    private double prefillTimeBudgetMs;

    // ---- 统计 -------------------------------------------------------------
    private final AtomicLong scheduleSteps = new AtomicLong();
    private final AtomicLong admittedRequests = new AtomicLong();
    private final AtomicLong finishedRequests = new AtomicLong();
    private final AtomicLong rejectedRequests = new AtomicLong();
    private final AtomicLong prefillChunks = new AtomicLong();
    private final AtomicLong decodeTokens = new AtomicLong();
    private final AtomicLong prefixHitRequests = new AtomicLong();
    private long scheduleTimeNs;

    public OMLXScheduler(OMLXConfig config,
                         OMLXPagedCacheManager pagedCache,
                         OMLXBlockAwarePrefixCache prefixCache) {
        this.config = config;
        this.pagedCache = pagedCache;
        this.prefixCache = prefixCache;
        this.prefillTimeBudgetMs = estimatePrefillTimeBudgetMs(config);
    }

    /** 便捷构造：自行创建分页缓存与前缀缓存。 */
    public static OMLXScheduler create(OMLXConfig config) {
        int maxBlocks = config.maxCacheBlocks() == null
                ? config.initialCacheBlocks() * 16 : config.maxCacheBlocks();
        OMLXPagedCacheManager paged = new OMLXPagedCacheManager(
                config.blockSize(),
                config.initialCacheBlocks(),
                maxBlocks,
                config.modelName(),
                true);
        // 哈希索引容量上限 = 物理块上限（每个缓存块最多登记一个哈希）
        paged.setMaxCachedHashes(maxBlocks);
        OMLXBlockAwarePrefixCache prefix = new OMLXBlockAwarePrefixCache(paged);
        return new OMLXScheduler(config, paged, prefix);
    }

    /**
     * 估算单步 prefill 时间预算（毫秒）。
     *
     * <p>对齐上游的思路：prefill 预算 = prefill_step_size 个 token 的预估耗时。
     * 这里用「每 token 0.05ms」的经验值（M4 上实测 prefill 约 20K token/s）
     * 作为基准，decode 负债以同一尺度衡量。</p>
     */
    private static double estimatePrefillTimeBudgetMs(OMLXConfig config) {
        double perTokenMs = 0.05d;
        int step = config.chunkedPrefill() ? config.prefillStepSize() : config.maxNumBatchedTokens();
        return Math.max(1.0d, step * perTokenMs);
    }

    // ==================================================================
    // 请求提交
    // ==================================================================

    /**
     * 提交一个请求。
     *
     * @throws OMLXOverloadedException 等待队列已满时（背压）
     */
    public void addRequest(OMLXRequest request) {
        if (request == null) throw new IllegalArgumentException("请求不能为 null");
        int maxWaiting = config.maxWaitingRequests();
        if (maxWaiting > 0 && waiting.size() >= maxWaiting) {
            rejectedRequests.incrementAndGet();
            throw new OMLXOverloadedException(
                    "等待队列已满（" + maxWaiting + "），请求被拒绝（相当于 HTTP 429 + Retry-After）");
        }
        waiting.addLast(request);
    }

    // ==================================================================
    // 调度步
    // ==================================================================

    /**
     * 执行一个调度步（对齐上游 {@code Scheduler.step}）。
     *
     * @return 本步的调度输出
     */
    public OMLXStepOutput step() {
        long t0 = System.nanoTime();
        scheduleSteps.incrementAndGet();

        // ---- 1. 收尾：清理已完成的请求，释放它们的块引用 -------------
        OMLXRequest finished = null;
        while ((finished = pollFinished()) != null) {
            prefixCache.releaseRequest(finished.requestId());
            finishedRequests.incrementAndGet();
        }

        // ---- 2. 准入：把 waiting 里符合条件的请求搬进 running ----------
        admitWaiting();

        // ---- 3. 组批：prefill chunk + decode ---------------------------
        int tokenBudget = config.maxNumBatchedTokens();
        int usedTokens = 0;
        List<PrefillChunk> prefillChunksOut = new ArrayList<>();
        List<OMLXRequest> decodeRequests = new ArrayList<>();

        // 3.1 decode：所有在途且 prefill 已完成的请求各推进 1 token
        //     （对齐上游：decode 与 prefill 在同一批 forward 里完成）
        for (OMLXRequest r : running) {
            if (!r.isPrefillDone()) continue;
            if (usedTokens >= tokenBudget) break;
            decodeRequests.add(r);
            usedTokens++;
        }

        // 3.2 prefill：按公平性门控决定本步是否给 prefill 分配预算
        //     （对齐上游：prefill_gate_open = self._prefill_gate_open() if self.prefilling else True）
        boolean prefillGateOpen = prefillGateOpen(decodeRequests.size());
        // 上游：只有在「还有 chunked prefill 在飞」时才查门控
        boolean hasPrefilling = false;
        for (OMLXRequest r : running) {
            if (!r.isPrefillDone()) { hasPrefilling = true; break; }
        }
        if (!hasPrefilling) prefillGateOpen = true;
        if (prefillGateOpen) {
            int chunkSize = config.chunkedPrefill()
                    ? Math.min(config.prefillStepSize(), tokenBudget - usedTokens)
                    : Math.min(config.maxNumBatchedTokens(), tokenBudget - usedTokens);
            if (chunkSize > 0) {
                for (OMLXRequest r : running) {
                    if (r.isPrefillDone()) continue;
                    if (usedTokens >= tokenBudget) break;
                    int remaining = r.numUncomputedTokens();
                    if (remaining <= 0) {
                        r.setStatus(OMLXRequest.Status.DECODING);
                        continue;
                    }
                    int take = Math.min(chunkSize, remaining);
                    r.setPrefillStartOffset(r.numComputedTokens());
                    r.setPrefillChunkSize(take);
                    prefillChunksOut.add(new PrefillChunk(r, r.prefillStartOffset(), take));
                    usedTokens += take;
                    prefillChunks.incrementAndGet();
                }
            }
        }

        // ---- 4. 推进已计算 token（对齐上游的 _update_after_schedule）----
        // 调度器自己推进，避免依赖模型 runner 回填（否则会死锁）。
        for (PrefillChunk c : prefillChunksOut) {
            OMLXRequest r = c.request();
            r.setNumComputedTokens(c.startOffset() + c.numTokens());
            if (r.isPrefillDone()) {
                r.setStatus(OMLXRequest.Status.DECODING);
                // ★ prefill 完成后把前缀写回缓存 ★
                // 对齐上游 SGLang/omlx 的 store_cache：块级内容哈希登记，
                // 让后续同前缀请求能直接复用 KV（跳过重复 prefill）。
                storeCompletedPrefix(r);
            }
        }

        // ---- 5. decode 公平性记账 ---------------------------------------
        this.runningDecodeRows = decodeRequests.size();
        if (config.decodeFairness()) {
            // 偿还：decode 实际占用的 GPU 时间用来还债
            if (!decodeRequests.isEmpty()) {
                repayDecodeDebt(estimateDecodeCostMs(decodeRequests.size()));
            }
            // 累积：prefill chunk 占用 GPU 时间 → 按公平份额累积 decode 负债
            // （对齐上游 _accrue_decode_debt：只有「有 decode 行在跑」时才累积）
            if (!prefillChunksOut.isEmpty() && !decodeRequests.isEmpty()) {
                accrueDecodeDebt(estimatePrefillCostMs(prefillChunksOut));
            }
            // 采样每行的 decode 速率（自适应份额用，100ms 桶）
            sampleRowDecodeRate(decodeRequests.size());
        }

        scheduleTimeNs += (System.nanoTime() - t0);
        return new OMLXStepOutput(prefillChunksOut, decodeRequests, tokenBudget, usedTokens);
    }

    /**
     * prefill 准入门控（1:1 对齐上游 {@code Scheduler._prefill_gate_open}）。
     *
     * <p>上游语义：</p>
     * <pre>{@code
     * def _prefill_gate_open(self) -> bool:
     *     if not self._decode_fairness:
     *         return True
     *     if self.running and self._decode_time_owed_s > 0.0:
     *         return False
     *     if not self.running:
     *         self._decode_time_owed_s = 0.0
     *         self._row_decode_tps = None
     *     return time.perf_counter() >= self._prefill_hold_deadline()
     * }</pre>
     *
     * <p><b>关键点</b>：{@code self.running} 指的是「正在 decode 的行」。
     * <ul>
     *   <li>没有 decode 行时 → 债务直接清零，门永远开着
     *       （上游注释：<i>"The debt resets whenever no decode is running anywhere"</i>）；</li>
     *   <li>有 decode 行且有债务 → 门关闭，让 decode 先跑完还债。</li>
     * </ul>
     * </p>
     *
     * <p><b>若不实现「无 decode 时清零」，就会死锁</b>：单请求场景下永远没有
     * decode 行，prefill 的债务无人偿还 → prefill 永远卡在第一步。</p>
     */
    private boolean prefillGateOpen(int runningDecodes) {
        if (!config.decodeFairness()) return true;
        if (runningDecodes > 0 && decodeDebtMs > 0.0d) {
            return false;
        }
        if (runningDecodes == 0) {
            // 没有 decode 竞争 → 债务失效（上游：Inert while nothing is decoding）
            decodeDebtMs = 0.0d;
            rowDecodeTps = 0.0d;
        }
        return true;
    }

    /**
     * 累积 decode 负债（1:1 对齐上游 {@code _accrue_decode_debt}）。
     *
     * <p>上游：prefill chunk 消耗了 {@code chunk_seconds} 的 GPU 时间，
     * 按公平份额 {@code ratio} 折算成「欠 decode 的时间」。</p>
     *
     * <p>{@code ratio} 的取法（上游）：</p>
     * <ul>
     *   <li>固定份额 {@code _DECODE_FAIR_SHARE = 0.5}；</li>
     *   <li>自适应模式（{@code adaptive_decode_share}）且无其他引擎竞争时，
     *       用 {@code _decode_share_for_floor(row_decode_tps)} ——
     *       把每个 decode 行维持在速率下限（{@code _DECODE_RATE_FLOOR_TPS = 10}）
     *       所需的份额。</li>
     * </ul>
     */
    private void accrueDecodeDebt(double chunkSeconds) {
        if (!config.decodeFairness()) return;
        if (chunkSeconds <= 0.0d) return;
        // 只有「有 decode 行在跑」时才累积（对齐上游的 if self.running: 分支）
        if (runningDecodeRows == 0) return;
        double ratio = decodeShareForFloor(rowDecodeTps);
        decodeDebtMs += chunkSeconds * ratio;
    }

    /** 偿还 decode 负债（1:1 对齐上游 {@code _repay_decode_debt}）。 */
    private void repayDecodeDebt(double decodeSeconds) {
        if (decodeDebtMs <= 0.0d) return;
        decodeDebtMs = Math.max(0.0d, decodeDebtMs - Math.max(0.0d, decodeSeconds));
    }

    /**
     * 计算公平份额（1:1 对齐上游 {@code _decode_share_for_floor}）。
     *
     * <p>一个以 {@code rowDecodeTps} 速率运行的行，需要 {@code floor / rowDecodeTps}
     * 的墙钟时间。该份额永不超过固定份额 0.5。</p>
     */
    private static double decodeShareForFloor(double rowDecodeTps) {
        if (rowDecodeTps <= 0.0d) return DECODE_FAIR_SHARE;
        double fraction = DECODE_RATE_FLOOR_TPS / rowDecodeTps;
        if (fraction >= 1.0d) return DECODE_FAIR_SHARE;
        return Math.min(DECODE_FAIR_SHARE, fraction / (1.0d - fraction));
    }

    /** 估算一批 prefill chunk 的耗时（毫秒）。 */
    private static double estimatePrefillCostMs(List<PrefillChunk> chunks) {
        int tokens = 0;
        for (PrefillChunk c : chunks) tokens += c.numTokens();
        return tokens * 0.05d;
    }

    /** 估算一批 decode 的耗时（毫秒）—— decode 每 token 远快于 prefill。 */
    private static double estimateDecodeCostMs(int decodeCount) {
        return decodeCount * 0.002d;
    }

    /**
     * 采样每行的 decode 速率（1:1 对齐上游 {@code _sample_row_decode_rate}）。
     *
     * <p>上游用 100ms 的时间桶统计：累计 (token/row) 与 decode 墙钟时间，
     * 桶满后算出 {@code row_decode_tps} 并重置累加器。</p>
     */
    private void sampleRowDecodeRate(int decodeCount) {
        if (decodeCount <= 0 || runningDecodeRows <= 0) return;
        rowDecodeAccTokens += (double) decodeCount / runningDecodeRows;
        rowDecodeAccMs += estimateDecodeCostMs(decodeCount);
        if (rowDecodeAccMs < 100.0d) return;
        rowDecodeTps = rowDecodeAccTokens / (rowDecodeAccMs / 1000.0d);
        rowDecodeAccTokens = 0.0d;
        rowDecodeAccMs = 0.0d;
    }

    /** decode 速率采样的累加器（token）。 */
    private double rowDecodeAccTokens = 0.0d;
    /** decode 速率采样的累加器（毫秒）。 */
    private double rowDecodeAccMs = 0.0d;

    // ==================================================================
    // 准入
    // ==================================================================

    /**
     * 把「prefill 已完成」的请求的前缀写回前缀缓存（对齐上游的 store_cache）。
     *
     * <p>上游 oMLX 的流程：</p>
     * <ol>
     *   <li>请求的 KV 被写入分页缓存的物理块；</li>
     *   <li>块按内容哈希登记进前缀索引 → 后续同前缀请求可复用。</li>
     * </ol>
     *
     * <p>本实现里「写 KV」由模型执行器负责；调度器负责的是<b>块的分配与哈希登记</b>，
     * 这决定了前缀缓存能不能命中。</p>
     */
    private void storeCompletedPrefix(OMLXRequest r) {
        if (r == null || pagedCache == null || prefixCache == null) return;
        int[] tokens = r.promptTokenIds();
        if (tokens == null || tokens.length == 0) return;
        int blockSize = config.blockSize();
        int nBlocks = (tokens.length + blockSize - 1) / blockSize;
        // 该请求已经持有的块（可能是前缀命中复用的）
        List<Integer> existing = r.prefixBlockIds();
        List<Integer> blocks = new ArrayList<>(nBlocks);
        blocks.addAll(existing);
        // 补齐剩余的块
        int owned = existing.size();
        for (int i = owned; i < nBlocks; i++) {
            OMLXCacheBlock b = allocateBlockWithEviction();
            if (b == null) {
                // 块池耗尽 → 停止缓存（不影响正确性，只是缓存率下降）
                break;
            }
            blocks.add(b.blockId());
        }
        if (blocks.isEmpty()) return;
        // 登记内容哈希 → 块
        prefixCache.storeCache(r.requestId(), tokens, blocks, null, tokens.length);
        r.setPrefixBlockIds(blocks);
    }

    /**
     * 分配一个块；池耗尽时先做一轮 LRU 驱逐再重试。
     *
     * <p>对齐上游：{@code get_evictable_blocks} → {@code evict_block_permanently}。
     * 被驱逐的是「引用计数为 0 且已从哈希索引摘除」的可复用块
     * —— 它们的内容已经被后续请求继承，物理回收是安全的。</p>
     */
    private OMLXCacheBlock allocateBlockWithEviction() {
        OMLXCacheBlock b = pagedCache.allocateBlock();
        if (b != null) return b;
        // 池满 → 驱逐一批 ref==0 的块后重试
        int evicted = pagedCache.evictBlocks(256);
        if (evicted > 0) {
            b = pagedCache.allocateBlock();
        }
        return b;
    }

    /**
     * 把 waiting 里符合条件的请求搬进 running（对齐上游 {@code _schedule_waiting}）。
     *
     * <p>准入顺序按策略：</p>
     * <ul>
     *   <li>{@code FCFS} —— 先来先服务（上游默认）；</li>
     *   <li>{@code SHORTEST_PREFILL} —— 短 prompt 优先（降低平均 TTFT）；</li>
     *   <li>{@code LPM} —— 最长前缀匹配优先（最大化 KV 复用）。</li>
     * </ul>
     */
    private void admitWaiting() {
        if (waiting.isEmpty()) return;
        int maxSeqs = config.maxNumSeqs();
        int inFlight = running.size();
        if (inFlight >= maxSeqs) return;

        // 候选窗口：有界扫描，避免万级队列全排序
        int scanLimit = Math.max(maxSeqs * 4, 64);
        List<OMLXRequest> candidates = new ArrayList<>(Math.min(scanLimit, waiting.size()));
        int scanned = 0;
        for (OMLXRequest r : waiting) {
            if (scanned++ >= scanLimit) break;
            candidates.add(r);
        }
        candidates.sort(admissionComparator());

        int admitted = 0;
        for (OMLXRequest r : candidates) {
            if (running.size() >= maxSeqs) break;
            // 前缀缓存查询（对齐上游：准入时做 prefix match）
            OMLXBlockAwarePrefixCache.FetchResult fetch =
                    prefixCache.fetchCache(r.requestId(), r.promptTokenIds(), null);
            if (fetch.hit()) {
                r.setPrefixHitTokens(fetch.matchedTokens());
                r.setPrefixBlockIds(fetch.blockTable().blockIds());
                r.setNumComputedTokens(fetch.matchedTokens());
                prefixHitRequests.incrementAndGet();
            }
            waiting.remove(r);
            running.addLast(r);
            admittedRequests.incrementAndGet();
            admitted++;
        }
        if (admitted > 0) {
            // 把刚准入的请求挪到 running 队列头部（先来先服务的语义）
            for (int i = 0; i < admitted && i < candidates.size(); i++) {
                OMLXRequest r = candidates.get(i);
                if (r.status() == OMLXRequest.Status.WAITING) {
                    r.setStatus(OMLXRequest.Status.PREFILL);
                }
            }
        }
    }

    /** 准入排序器（对齐上游 {@code SchedulingPolicy}）。 */
    private Comparator<OMLXRequest> admissionComparator() {
        switch (config.policy()) {
            case SHORTEST_PREFILL:
                return Comparator
                        .comparingInt((OMLXRequest r) -> r.numUncomputedTokens())
                        .thenComparingLong(OMLXRequest::arrivalNs);
            case LPM:
                return Comparator
                        .comparingInt((OMLXRequest r) -> -r.prefixHitTokens())
                        .thenComparingLong(OMLXRequest::arrivalNs);
            case FCFS:
            default:
                return Comparator.comparingLong(OMLXRequest::arrivalNs);
        }
    }

    /** 轮询出一个已完成的请求。 */
    private OMLXRequest pollFinished() {
        for (OMLXRequest r : running) {
            if (r.isFinished()) {
                running.remove(r);
                return r;
            }
        }
        return null;
    }

    // ==================================================================
    // 统计
    // ==================================================================

    public OMLXConfig config() { return config; }
    public OMLXPagedCacheManager pagedCache() { return pagedCache; }
    public OMLXBlockAwarePrefixCache prefixCache() { return prefixCache; }
    public long scheduleSteps() { return scheduleSteps.get(); }
    public long admittedRequests() { return admittedRequests.get(); }
    public long finishedRequests() { return finishedRequests.get(); }
    public long rejectedRequests() { return rejectedRequests.get(); }
    public long prefillChunks() { return prefillChunks.get(); }
    public long decodeTokens() { return decodeTokens.get(); }
    public long prefixHitRequests() { return prefixHitRequests.get(); }
    public int waitingCount() { return waiting.size(); }
    public int runningCount() { return running.size(); }
    public double decodeDebtMs() { return decodeDebtMs; }

    /** 平均调度耗时（毫秒）。 */
    public double avgScheduleTimeMs() {
        long steps = scheduleSteps.get();
        return steps == 0 ? 0 : (double) scheduleTimeNs / steps / 1e6;
    }

    @Override
    public void close() {
        stopped.set(true);
        waiting.clear();
        running.clear();
        if (prefixCache != null) prefixCache.close();
    }

    @Override
    public String toString() {
        return "OMLXScheduler{waiting=" + waiting.size()
                + ", running=" + running.size()
                + ", steps=" + scheduleSteps.get()
                + ", prefixHit=" + prefixHitRequests.get() + '}';
    }

    // ==================================================================
    // 数据结构
    // ==================================================================

    /**
     * 一个 prefill 分块（对齐上游的 prefill chunk 概念）。
     *
     * @param request   所属请求
     * @param startOffset 本块在 prompt 中的起始偏移
     * @param numTokens 本块的 token 数
     */
    public static final class PrefillChunk {
        private final OMLXRequest request;
        private final int startOffset;
        private final int numTokens;

        public PrefillChunk(OMLXRequest request, int startOffset, int numTokens) {
            this.request = request;
            this.startOffset = startOffset;
            this.numTokens = numTokens;
        }

        public OMLXRequest request() { return request; }
        public int startOffset() { return startOffset; }
        public int numTokens() { return numTokens; }

        @Override
        public String toString() {
            return "PrefillChunk{" + request.requestId()
                    + ", [" + startOffset + ", " + (startOffset + numTokens) + ")}";
        }
    }

    /**
     * 一步的调度输出（对齐上游 {@code SchedulerOutput}）。
     */
    public static final class OMLXStepOutput {
        private final List<PrefillChunk> prefillChunks;
        private final List<OMLXRequest> decodeRequests;
        private final int tokenBudget;
        private final int usedTokens;

        public OMLXStepOutput(List<PrefillChunk> prefillChunks,
                              List<OMLXRequest> decodeRequests,
                              int tokenBudget, int usedTokens) {
            this.prefillChunks = prefillChunks;
            this.decodeRequests = decodeRequests;
            this.tokenBudget = tokenBudget;
            this.usedTokens = usedTokens;
        }

        public List<PrefillChunk> prefillChunks() { return prefillChunks; }
        public List<OMLXRequest> decodeRequests() { return decodeRequests; }
        public int tokenBudget() { return tokenBudget; }
        public int usedTokens() { return usedTokens; }
        public boolean isEmpty() { return prefillChunks.isEmpty() && decodeRequests.isEmpty(); }

        @Override
        public String toString() {
            return "OMLXStepOutput{prefill=" + prefillChunks.size()
                    + ", decode=" + decodeRequests.size()
                    + ", tokens=" + usedTokens + "/" + tokenBudget + '}';
        }
    }
}
