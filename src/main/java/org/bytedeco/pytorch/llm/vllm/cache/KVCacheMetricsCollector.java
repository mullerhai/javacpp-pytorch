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
package org.bytedeco.pytorch.llm.vllm.cache;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * <b>KV Cache 驻留指标采集器</b> —— 对齐 vLLM v1 的
 * {@code vllm/v1/core/kv_cache_metrics.py}。
 *
 * <p>上游解决的问题是：<b>「缓存块被驱逐之前，它的价值有多大？」</b>。
 * 光看命中率不够 —— 一个块可能命中了 100 次才被驱逐（很有价值），
 * 也可能一次都没命中就被驱逐（纯浪费）。</p>
 *
 * <p>上游为每个块维护 {@code BlockMetricsState}：</p>
 * <ul>
 *   <li>{@code birth_time_ns} —— 块被分配的时刻；</li>
 *   <li>{@code last_access_ns} —— 最后一次被访问的时刻；</li>
 *   <li>{@code access_history} —— 最近 4 次访问的时间戳（<b>有界</b>，
 *       防止高频访问的块导致内存无界增长）。</li>
 * </ul>
 * <p>块被驱逐时，记录一个 {@code KVCacheEvictionEvent}：
 * 生命周期、空闲时长、复用间隔（相邻两次访问之间的间隔）。</p>
 *
 * <h2>为什么必须采样</h2>
 * <p>百万并发下可能有几十万个 KV 块，给每个块都维护指标的开销不可接受。
 * 上游默认采样率 {@code 1%}（{@code sample_rate}）——
 * 只需要统计意义上的结论，不需要逐块的精确值。</p>
 *
 * <h2>怎么用这些指标做决策</h2>
 * <ul>
 *   <li><b>复用间隔大</b> → 这个块很久没被复用 → 提高它的驱逐优先级；</li>
 *   <li><b>生命周期长但命中 0 次</b> → 说明它占着显存却没价值 → 应该更早驱逐；</li>
 *   <li><b>命中率下降</b> → 缓存池太小，或工作集发生了漂移 → 建议扩容。</li>
 * </ul>
 */
public final class KVCacheMetricsCollector {

    /**
     * 单个 KV 块的生命周期状态。
     *
     * <p>对齐上游 {@code BlockMetricsState}。</p>
     */
    public static final class BlockMetricsState {
        final long birthTimeNs;
        volatile long lastAccessNs;
        /** 最近 4 次访问的时间戳（有界，防止内存无界增长）。 */
        final Deque<Long> accessHistory = new ArrayDeque<>(4);

        BlockMetricsState(long nowNs) {
            this.birthTimeNs = nowNs;
            this.lastAccessNs = nowNs;
        }

        void recordAccess(long nowNs) {
            this.lastAccessNs = nowNs;
            synchronized (accessHistory) {
                if (accessHistory.size() >= 4) accessHistory.removeFirst();
                accessHistory.addLast(nowNs);
            }
        }

        /** 块存活时长（秒）。 */
        public double lifetimeSeconds(long nowNs) {
            return (nowNs - birthTimeNs) / 1e9;
        }

        /** 块空闲时长（秒）—— 距最后一次访问。 */
        public double idleSeconds(long nowNs) {
            return (nowNs - lastAccessNs) / 1e9;
        }

        /** 相邻两次访问之间的间隔（秒）。 */
        public double[] reuseGapsSeconds() {
            List<Long> h;
            synchronized (accessHistory) {
                h = new ArrayList<>(accessHistory);
            }
            if (h.size() < 2) return new double[0];
            double[] out = new double[h.size() - 1];
            for (int i = 1; i < h.size(); i++) {
                out[i - 1] = (h.get(i) - h.get(i - 1)) / 1e9;
            }
            return out;
        }

        /** 访问次数（受有界历史限制，最多 4）。 */
        public int accessCount() {
            synchronized (accessHistory) { return accessHistory.size(); }
        }
    }

    /**
     * 驱逐事件。
     *
     * <p>对齐上游 {@code KVCacheEvictionEvent}。</p>
     */
    public static final class KVCacheEvictionEvent {
        public final long blockId;
        public final double lifetimeSeconds;
        public final double idleSeconds;
        public final double[] reuseGapsSeconds;

        public KVCacheEvictionEvent(long blockId, double lifetimeSeconds,
                                   double idleSeconds, double[] reuseGapsSeconds) {
            this.blockId = blockId;
            this.lifetimeSeconds = lifetimeSeconds;
            this.idleSeconds = idleSeconds;
            this.reuseGapsSeconds = reuseGapsSeconds;
        }

        @Override
        public String toString() {
            return String.format("驱逐事件{block=%d 存活=%.2fs 空闲=%.2fs 复用间隔=%d}",
                    blockId, lifetimeSeconds, idleSeconds, reuseGapsSeconds.length);
        }
    }

    private final double sampleRate;
    private final Map<Integer, BlockMetricsState> blockMetrics = new ConcurrentHashMap<>();
    private final List<KVCacheEvictionEvent> evictionEvents =
            java.util.Collections.synchronizedList(new ArrayList<>());

    private final AtomicLong allocated = new AtomicLong();
    private final AtomicLong accessed = new AtomicLong();
    private final AtomicLong evicted = new AtomicLong();
    private final AtomicLong sampledIn = new AtomicLong();
    private final AtomicLong sampledOut = new AtomicLong();

    /** 默认采样率 1%（与上游一致）。 */
    public KVCacheMetricsCollector() {
        this(0.01);
    }

    /**
     * @param sampleRate 采样率，(0, 1]
     */
    public KVCacheMetricsCollector(double sampleRate) {
        if (sampleRate <= 0 || sampleRate > 1.0) {
            throw new IllegalArgumentException("sampleRate 必须在 (0, 1] 范围内，实际 " + sampleRate);
        }
        this.sampleRate = sampleRate;
    }

    public double sampleRate() { return sampleRate; }

    /** 是否采样这个块（基于采样率 + 块 id 哈希，保证同一块的结果稳定）。 */
    private boolean shouldSample(int blockId) {
        // 用块 id 做确定性哈希 —— 同一个块每次的采样决策一致，
        // 避免「分配时采样了、驱逐时没采样」导致事件丢失。
        long h = (blockId * 0x9E3779B97F4A7C15L) >>> 11;
        double v = (h % 1_000_000) / 1_000_000.0;
        return v < sampleRate;
    }

    /** 块被分配。 */
    public void onBlockAllocated(int blockId) {
        allocated.incrementAndGet();
        if (!shouldSample(blockId)) { sampledOut.incrementAndGet(); return; }
        sampledIn.incrementAndGet();
        blockMetrics.put(blockId, new BlockMetricsState(System.nanoTime()));
    }

    /** 块被访问（命中缓存时）。 */
    public void onBlockAccessed(int blockId) {
        accessed.incrementAndGet();
        BlockMetricsState st = blockMetrics.get(blockId);
        if (st != null) st.recordAccess(System.nanoTime());
    }

    /** 块被驱逐。 */
    public void onBlockEvicted(int blockId) {
        evicted.incrementAndGet();
        BlockMetricsState st = blockMetrics.remove(blockId);
        if (st == null) return;
        long now = System.nanoTime();
        evictionEvents.add(new KVCacheEvictionEvent(
                blockId,
                st.lifetimeSeconds(now),
                st.idleSeconds(now),
                st.reuseGapsSeconds()));
    }

    /** 重置所有状态。 */
    public void reset() {
        blockMetrics.clear();
        evictionEvents.clear();
        allocated.set(0);
        accessed.set(0);
        evicted.set(0);
        sampledIn.set(0);
        sampledOut.set(0);
    }

    /** 取出并清空驱逐事件。 */
    public List<KVCacheEvictionEvent> drainEvents() {
        synchronized (evictionEvents) {
            List<KVCacheEvictionEvent> out = new ArrayList<>(evictionEvents);
            evictionEvents.clear();
            return out;
        }
    }

    /** 当前被跟踪的块数。 */
    public int trackedBlocks() { return blockMetrics.size(); }

    /** 汇总统计。 */
    public Map<String, Object> summary() {
        Map<String, Object> m = new java.util.LinkedHashMap<>();
        m.put("已分配块", allocated.get());
        m.put("访问次数", accessed.get());
        m.put("已驱逐块", evicted.get());
        m.put("采样块", sampledIn.get());
        m.put("未采样块", sampledOut.get());
        m.put("跟踪中块", blockMetrics.size());
        m.put("驱逐事件", evictionEvents.size());
        return m;
    }

    @Override
    public String toString() {
        return String.format(
                "KVCacheMetrics{采样率=%.3f%% 分配=%d 访问=%d 驱逐=%d 跟踪=%d 事件=%d}",
                sampleRate * 100, allocated.get(), accessed.get(), evicted.get(),
                blockMetrics.size(), evictionEvents.size());
    }
}
