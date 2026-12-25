package org.bytedeco.pytorch.llm.serving;

import java.util.concurrent.atomic.AtomicLong;

/**
 * 轻量级显存回收器（有状态、可复用）。
 *
 * <p><b>为什么需要一个专门的回收器</b></p>
 *
 * <p>朴素的「每 N 步查一次显存，超阈值就 GC」有两个致命问题：</p>
 *
 * <ol>
 *   <li>在 CUDA 上查显存是<b>起子进程</b>跑 {@code nvidia-smi} —— <b>单次 ~100ms</b>。
 *       在热路径上每 8 步调一次，光查显存就把吞吐打崩。
 *       实测：用「每 8 步查一次显存 + 超阈值就 GC」的朴素实现，
 *       sglang 的吞吐只有 <b>1.8~3.9 tok/s</b>（原生引擎是 51~71 tok/s）。</li>
 *   <li>{@code emptyCache()} 会<b>同步所有 CUDA 流</b>（~5ms），也不是免费的。</li>
 * </ol>
 *
 * <p><b>本回收器的策略</b></p>
 *
 * <p><b>1. 用「累计分配量」而不是「查显存」来判断压力</b></p>
 *
 * <p>我们不需要精确知道显存占用 —— 只需要知道「自上次回收以来又分配了多少」。
 * 而这个量是<b>我们自己能算的</b>：每步 forward 大约分配 4~6MB。
 * 所以用<b>计数器</b>代替 {@code nvidia-smi} 查询。</p>
 *
 * <p><b>2. {@code emptyCache()} 也做步数门控</b></p>
 *
 * <p>便宜的操作也要节制 —— 每 {@code cacheInterval} 步才调一次。</p>
 *
 * <p><b>3. GC 是「兜底」而不是「日常」</b></p>
 *
 * <p>{@code System.gc()} 是全堆 STW，代价大。靠上面的计数器控制频率，让它变得<b>罕见</b>。</p>
 */
public final class MemoryReclaimer {

    /**
     * 显存占用率阈值（超过就触发完整 GC）。
     *
     * <p>默认 0.7。8GB 卡上可用约 7.46GB，0.7 ≈ 5.2GB ——
     * 留够余量让 GC 期间的新分配不会撞上 OOM，
     * 同时又足够早介入，不至于等到 7GB 才救火。</p>
     */
    public static final double GC_THRESHOLD_RATIO = 0.7;

    /**
     * 两次完整 GC 之间允许累计的分配量。
     *
     * <p><b>为什么是 128MB（不是 256MB）</b></p>
     *
     * <p>实测（批量 decode，16 请求/步）：每步分配 ~35MB。</p>
     *
     * <p>原来按<b>串行</b> decode 的分配量（~5MB/步）定的 256MB 预算，
     * 于是批量 decode 下：256MB 预算 ÷ 35MB/步 ≈ <b>7 步</b>才 GC 一次；
     * 但 {@code emptyCache()} 的间隔是 <b>32 步</b> ——
     * 也就是说有 25 步的窗口里，PyTorch 的缓存块<b>只涨不还</b>；
     * 32 步 × 35MB ≈ <b>1.1GB</b>，8GB 卡上跑到一半就爆。</p>
     *
     * <p>实测 {@code strata} / {@code tensorfold} 跑到 72/200 就
     * {@code CUDA out of memory}（显存 7.23GB / 8GB）。</p>
     *
     * <p><b>现在的取值</b>：128MB ≈ 批量 decode 下每 <b>3~4 步</b>回收一次 ——
     * GC 之后显存实测稳在 ~980MB（几乎不涨）。
     * 太小 → GC 太频繁（吞吐掉一个数量级）；太大 → 显存涨得太多，容易撞上 OOM。</p>
     */
    public static final long GC_BUDGET_BYTES = 128L * 1024 * 1024;

    /**
     * {@code emptyCache()} 的步数间隔。
     *
     * <p><b>为什么是 8 步（不是 32）</b>：{@code emptyCache()} 会同步所有 CUDA 流
     * （~5ms），不能太频繁；但批量 decode 下每步就分配 ~35MB ——
     * 32 步的间隔意味着缓存块峰值能堆到 1.1GB。8 步 ≈ 280MB 的缓存峰值，安全。</p>
     */
    public static final int GC_CACHE_INTERVAL = 8;

    /**
     * 每步大约的分配量（经验值）。
     *
     * <p>细粒度显存探针显示：每次 {@code model.forward}（{@code [1, 1]} 的 decode 步）
     * 让显存涨 <b>4~6MB</b>（16 并发时是所有请求的合计）。
     * 单个请求的一次 forward 约 <b>300KB</b>。</p>
     *
     * <p><b>但批量 decode 下这个值要放大</b>：16 请求一批的 decode 步每步分配约 <b>35MB</b>
     * —— 因为要给 16 个请求各 {@code clone} 一份 KV（{@code B × S × H_kv × D}）。</p>
     *
     * <p>这里取 <b>32MB</b> 作为「一个后端步」的估计值 ——
     * 它只用来决定 GC 的频率，取个大概就行。
     * 宁可<b>高估</b>（GC 早一点），也不要低估（撞 OOM）。</p>
     */
    public static final long PER_STEP_ALLOC_BYTES = 32L * 1024 * 1024;

    private final long budgetBytes;
    private final int cacheInterval;
    private final AtomicLong stepsSinceGc = new AtomicLong(0);
    private final AtomicLong stepsSinceCache = new AtomicLong(0);
    private final AtomicLong bytesSinceGc = new AtomicLong(0);
    private final AtomicLong totalGcCount = new AtomicLong(0);
    private final AtomicLong totalCacheCount = new AtomicLong(0);

    public MemoryReclaimer() {
        this(GC_BUDGET_BYTES, GC_CACHE_INTERVAL);
    }

    public MemoryReclaimer(long budgetBytes, int cacheInterval) {
        this.budgetBytes = budgetBytes;
        this.cacheInterval = Math.max(1, cacheInterval);
    }

    /**
     * 记录一步的分配量（由调用方按经验值填，比如 32MB）。
     *
     * @param bytes 这一步大约分配了多少字节。
     */
    public void accrue(long bytes) {
        bytesSinceGc.addAndGet(bytes);
        stepsSinceGc.incrementAndGet();
        stepsSinceCache.incrementAndGet();
    }

    /**
     * 记录一步的分配量（用默认的 {@link #PER_STEP_ALLOC_BYTES}）。
     */
    public void accrue() {
        accrue(PER_STEP_ALLOC_BYTES);
    }

    /**
     * 需要时执行回收。
     *
     * @return 本次是否做了完整 GC。
     */
    public boolean maybeReclaim() {
        // 便宜的 emptyCache()（按步数门控）
        if (stepsSinceCache.get() >= cacheInterval) {
            stepsSinceCache.set(0);
            emptyCache();
            totalCacheCount.incrementAndGet();
        }
        // 贵的完整 GC（按累计分配量门控）
        if (bytesSinceGc.get() >= budgetBytes) {
            bytesSinceGc.set(0);
            stepsSinceGc.set(0);
            try { System.gc(); } catch (Throwable ignored) { }
            try { org.bytedeco.javacpp.Pointer.trimMemory(); } catch (Throwable ignored) { }
            // 再清一次 —— GC 释放了 native storage 后，
            // PyTorch 的 allocator 里那些块才变成"空闲"，这时才还得上。
            emptyCache();
            totalGcCount.incrementAndGet();
            return true;
        }
        return false;
    }

    /** 累计分配的字节数（自上次完整 GC 以来）。 */
    public long bytesSinceGc() {
        return bytesSinceGc.get();
    }

    /** 累计执行的完整 GC 次数。 */
    public long totalGcCount() {
        return totalGcCount.get();
    }

    /** 累计执行的 {@code emptyCache()} 次数。 */
    public long totalCacheCount() {
        return totalCacheCount.get();
    }

    /** 重置计数（用于新一轮压测）。 */
    public void reset() {
        stepsSinceGc.set(0);
        stepsSinceCache.set(0);
        bytesSinceGc.set(0);
    }

    private static void emptyCache() {
        try {
            org.bytedeco.pytorch.global.torch.emptyCache();
        } catch (Throwable ignored) { }
    }
}
