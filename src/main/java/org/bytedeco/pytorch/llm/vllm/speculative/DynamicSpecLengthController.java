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
package org.bytedeco.pytorch.llm.vllm.speculative;

import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * <b>动态投机长度控制器</b>（Dynamic Speculative Length）。
 *
 * <p>对齐 vLLM v1 {@code vllm/v1/spec_decode/} 的动态 $k$ 调整策略。</p>
 *
 * <h2>为什么要动态调整 $k$</h2>
 * <p>投机解码每轮要生成 $k$ 个候选 token，然后用 target 模型一次性验证。
 * $k$ 的取舍是典型的「边际收益递减」：</p>
 * <ul>
 *   <li>$k$ 太小 → target 前向的「一次验证多个 token」的收益不足，
 *       每轮 target 前向的固定开销摊不平；</li>
 *   <li>$k$ 太大 → 一旦被拒绝，<b>被拒绝位置之后的候选全部作废</b>，
 *       白算了；draft 模型本身也慢，前向次数上升会拖慢整体。</li>
 * </ul>
 *
 * <p>最优 $k$ 取决于<b>实际接受率</b>：接受率高就加大 $k$，接受率低就减小 $k$。
 * 接受率是运行时才知道的，所以必须动态调整 —— 这正是 vLLM v1 的做法。</p>
 *
 * <h2>调整算法（带滞回，避免抖动）</h2>
 * <pre>
 *   若 接受率 &gt; 上阈值 且 k &lt; kMax  → k += 1
 *   若 接受率 &lt; 下阈值 且 k &gt; kMin  → k -= 1
 *   否则保持不变
 * </pre>
 * <p>使用<b>双阈值</b>（滞回）而不是单阈值，是为了避免接受率在阈值附近抖动时
 * $k$ 来回跳变 —— 那会引入额外的 draft 前向开销，反而降低吞吐。</p>
 *
 * <h2>观察窗口</h2>
 * <p>每积累 {@code windowSize} 轮才调整一次 $k$，用窗口内的平均接受率做判断。
 * 单轮的接受率方差很大（有时 0/4，有时 4/4），单轮判断会导致 $k$ 剧烈抖动。</p>
 *
 * <p><b>线程安全</b>：全部方法线程安全（多个工作线程可并发上报统计）。</p>
 */
public final class DynamicSpecLengthController {

    /** 统计结果。 */
    public static final class Stats {
        private final AtomicLong rounds = new AtomicLong();
        private final AtomicLong draftTokens = new AtomicLong();
        private final AtomicLong acceptedTokens = new AtomicLong();
        private final AtomicLong targetForwards = new AtomicLong();
        private final AtomicLong adjustments = new AtomicLong();

        public long rounds() { return rounds.get(); }
        public long draftTokens() { return draftTokens.get(); }
        public long acceptedTokens() { return acceptedTokens.get(); }
        public long targetForwards() { return targetForwards.get(); }
        public long adjustments() { return adjustments.get(); }

        /** 平均接受率（0~1）。 */
        public double acceptanceRate() {
            long d = draftTokens.get();
            return d == 0 ? 0.0 : (double) acceptedTokens.get() / d;
        }

        /** 平均每轮接受的 token 数。 */
        public double avgAcceptedPerRound() {
            long r = rounds.get();
            return r == 0 ? 0.0 : (double) acceptedTokens.get() / r;
        }

        /** 投机带来的加速比（理论上限）。 */
        public double speedup() {
            long r = rounds.get();
            long tf = targetForwards.get();
            if (r == 0 || tf == 0) return 1.0;
            // 每轮 target 前向验证了 k 个位置，实际只提交 accepted 个
            return (double) acceptedTokens.get() / tf;
        }

        @Override
        public String toString() {
            return String.format(
                "轮数=%d 候选=%d 接受=%d 接受率=%.1f%% 平均每轮接受=%.2f 加速比=%.2fx 调整次数=%d",
                rounds.get(), draftTokens.get(), acceptedTokens.get(),
                acceptanceRate() * 100, avgAcceptedPerRound(), speedup(), adjustments.get());
        }
    }

    private final int minK;
    private final int maxK;
    private final int windowSize;
    private final double upperThreshold;
    private final double lowerThreshold;

    private final ReentrantLock lock = new ReentrantLock();
    private final Stats stats = new Stats();

    /** 当前投机长度。 */
    private int currentK;
    /** 窗口内的累计。 */
    private int windowRounds;
    private long windowDraft;
    private long windowAccepted;

    /**
     * 构造控制器。
     *
     * @param minK           最小投机长度
     * @param maxK           最大投机长度
     * @param windowSize     调整窗口大小（轮）
     * @param upperThreshold 接受率上阈值（超过则增大 k）
     * @param lowerThreshold 接受率下阈值（低于则减小 k）
     */
    public DynamicSpecLengthController(int minK, int maxK, int windowSize,
                                      double upperThreshold, double lowerThreshold) {
        if (minK < 1) throw new IllegalArgumentException("minK 必须 >= 1");
        if (maxK < minK) throw new IllegalArgumentException("maxK 必须 >= minK");
        if (upperThreshold <= lowerThreshold) {
            throw new IllegalArgumentException("上阈值必须大于下阈值（需要滞回）");
        }
        this.minK = minK;
        this.maxK = maxK;
        this.windowSize = Math.max(1, windowSize);
        this.upperThreshold = upperThreshold;
        this.lowerThreshold = lowerThreshold;
        this.currentK = minK;
    }

    /** 默认配置：k ∈ [1, 8]，窗口 16 轮，阈值 0.8 / 0.5。 */
    public static DynamicSpecLengthController defaults() {
        return new DynamicSpecLengthController(1, 8, 16, 0.80, 0.50);
    }

    /** 当前投机长度 $k$。 */
    public int currentK() {
        lock.lock();
        try { return currentK; } finally { lock.unlock(); }
    }

    /**
     * 上报一轮投机结果，并按需调整 $k$。
     *
     * @param numDraftTokens  本轮 draft 提出的候选数
     * @param numAccepted     本轮被接受的候选数
     * @return 调整后的 $k$（本轮及之后应使用的值）
     */
    public int observe(int numDraftTokens, int numAccepted) {
        lock.lock();
        try {
            stats.rounds.incrementAndGet();
            stats.draftTokens.addAndGet(numDraftTokens);
            stats.acceptedTokens.addAndGet(numAccepted);
            stats.targetForwards.incrementAndGet();

            windowRounds++;
            windowDraft += numDraftTokens;
            windowAccepted += numAccepted;

            if (windowRounds >= windowSize) {
                double rate = windowDraft == 0 ? 0.0 : (double) windowAccepted / windowDraft;
                if (rate > upperThreshold && currentK < maxK) {
                    currentK++;
                    stats.adjustments.incrementAndGet();
                } else if (rate < lowerThreshold && currentK > minK) {
                    currentK--;
                    stats.adjustments.incrementAndGet();
                }
                windowRounds = 0;
                windowDraft = 0;
                windowAccepted = 0;
            }
            return currentK;
        } finally {
            lock.unlock();
        }
    }

    /** 手动设置 $k$（例如切换模型或重置时）。 */
    public void reset(int k) {
        lock.lock();
        try {
            this.currentK = Math.max(minK, Math.min(maxK, k));
            this.windowRounds = 0;
            this.windowDraft = 0;
            this.windowAccepted = 0;
        } finally {
            lock.unlock();
        }
    }

    /** 统计。 */
    public Stats stats() { return stats; }

    public int minK() { return minK; }
    public int maxK() { return maxK; }
    public int windowSize() { return windowSize; }
}
