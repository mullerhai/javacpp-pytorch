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

import java.util.ArrayList;
import java.util.List;

/**
 * <b>KV Cache 协调器</b> —— 对齐 vLLM v1 的
 * {@code vllm/v1/core/kv_cache_coordinator.py} 与
 * {@code vllm/v1/core/single_type_kv_cache_manager.py}。
 *
 * <h2>为什么需要「协调器」</h2>
 * <p>现代大模型的注意力层<b>不是同一种类型</b>。典型的混合模型：</p>
 * <ul>
 *   <li><b>全注意力层</b>（full attention）—— 每个 token 都要 attend 全部历史，
 *       KV 必须<b>永久保留</b>；</li>
 *   <li><b>滑动窗口层</b>（sliding window，如 Mistral / Gemma）—— 每个 token 只 attend
 *       最近 $W$ 个 token，超出窗口的 KV <b>可以丢弃</b>。</li>
 * </ul>
 * <p>上游把它们分成多个 <b>KV Cache Group</b>，每个 group 由一个
 * {@code SingleTypeKVCacheManager} 管理，再由 {@code KVCacheCoordinator} 统一协调：</p>
 *
 * <pre>
 *   Coordinator
 *     ├─ FullAttentionManager    (group 0) —— 块必须一直留着
 *     └─ SlidingWindowManager   (group 1) —— 窗口外的块可以回收
 * </pre>
 *
 * <h2>协调器的核心职责</h2>
 * <ol>
 *   <li><b>找最长缓存命中</b>：不同 group 的命中长度<b>不一定相同</b> ——
 *       滑动窗口组可能比全注意力组命中更多（因为它只看最近窗口）。
 *       协调器取各组的<b>最小值</b>作为「公共可复用前缀」，
 *       否则就会出现「全注意力组没有这段 KV，但滑动窗口组有」的错配。</li>
 *   <li><b>分配 / 释放块</b>：每个 group 独立分配自己的物理块。</li>
 *   <li><b>块命中对齐</b>：滑动窗口组的命中必须<b>连续</b>（$cdiv(W-1, block\_size)$ 块），
 *       否则窗口里的 token 会缺失。</li>
 * </ol>
 *
 * <h2>滑动窗口命中的关键算法</h2>
 * <p>上游 {@code SlidingWindowManager.find_longest_cache_hit} 的做法是：</p>
 * <ol>
 *   <li>从<b>右往左</b>扫块哈希；</li>
 *   <li>连续命中到 {@code cdiv(W-1, blockSize)} 块时，认为命中成立；</li>
 *   <li>把<b>尾部多余的块裁掉</b>（只保留窗口覆盖的那些块）。</li>
 * </ol>
 * <p>原因是：滑动窗口只需要最近 $W$ 个 token 的 KV，早期的块<b>根本用不到</b>，
 * 保留它们只会浪费显存。命中后要立刻释放前面的块（{@code remove_skipped_blocks}）。</p>
 */
public final class KVCacheCoordinator implements AutoCloseable {

    /** 单个 KV Cache Group 的类型。 */
    public enum GroupType {
        /** 全注意力 —— KV 永久保留。 */
        FULL_ATTENTION,
        /** 滑动窗口 —— 窗口外的 KV 可回收。 */
        SLIDING_WINDOW
    }

    /**
     * 单类型 KV 管理器。
     *
     * <p>对应上游的 {@code SingleTypeKVCacheManager} 家族。</p>
     */
    public static final class SingleTypeKVCacheManager {
        private final GroupType type;
        private final int blockSize;
        /** 滑动窗口大小（全注意力时为 0）。 */
        private final int slidingWindow;
        /** 该组分配的物理块 id（按请求顺序）。 */
        private final List<Integer> blockIds = new ArrayList<>();

        public SingleTypeKVCacheManager(GroupType type, int blockSize, int slidingWindow) {
            this.type = type;
            this.blockSize = blockSize;
            this.slidingWindow = slidingWindow;
        }

        public GroupType type() { return type; }
        public int blockSize() { return blockSize; }
        public int slidingWindow() { return slidingWindow; }
        public List<Integer> blockIds() { return blockIds; }

        /**
         * 滑动窗口命中需要的<b>连续块数</b>。
         *
         * <p>对齐上游的 {@code _contiguous_blocks_for_hit}：
         * {@code cdiv(slidingWindow - 1, blockSize)}。</p>
         *
         * <p>为什么是 $W-1$ 而不是 $W$：窗口大小 $W$ 意味着 token $i$ attend
         * $[i-W+1, i]$，共 $W$ 个位置；为了凑满块（块内是一个整体），
         * 需要能覆盖 $W-1$ 个「之前的」位置。</p>
         */
        public int contiguousBlocksForHit() {
            if (type != GroupType.SLIDING_WINDOW) return Integer.MAX_VALUE;
            return (slidingWindow - 1 + blockSize - 1) / blockSize;
        }

        /**
         * 该组能被「跳过」的 token 数（滑动窗口组专用）。
         *
         * <p>对齐上游 {@code get_num_skipped_tokens}：滑动窗口组在位置
         * {@code numComputedTokens} 处，只关心最近 {@code W} 个 token 的 KV，
         * 更早的块可以释放。</p>
         */
        public int skippedTokens(int numComputedTokens) {
            if (type != GroupType.SLIDING_WINDOW) return 0;
            int keep = Math.min(numComputedTokens, slidingWindow);
            return Math.max(0, numComputedTokens - keep);
        }
    }

    private final List<SingleTypeKVCacheManager> managers = new ArrayList<>();
    private final int blockSize;

    public KVCacheCoordinator(int blockSize) {
        this.blockSize = blockSize;
    }

    /**
     * 添加一个全注意力组。
     */
    public SingleTypeKVCacheManager addFullAttentionGroup() {
        SingleTypeKVCacheManager m = new SingleTypeKVCacheManager(
                GroupType.FULL_ATTENTION, blockSize, 0);
        managers.add(m);
        return m;
    }

    /**
     * 添加一个滑动窗口组。
     *
     * @param slidingWindow 窗口大小（token 数）
     */
    public SingleTypeKVCacheManager addSlidingWindowGroup(int slidingWindow) {
        if (slidingWindow <= 0) throw new IllegalArgumentException("slidingWindow 必须为正");
        SingleTypeKVCacheManager m = new SingleTypeKVCacheManager(
                GroupType.SLIDING_WINDOW, blockSize, slidingWindow);
        managers.add(m);
        return m;
    }

    public List<SingleTypeKVCacheManager> managers() { return managers; }

    public int blockSize() { return blockSize; }

    /**
     * <b>找最长公共缓存命中</b> —— 对齐上游
     * {@code KVCacheCoordinator.find_longest_cache_hit}。
     *
     * <p>核心语义：各组的命中长度<b>取最小值</b>。原因是公共前缀必须
     * <b>所有组都有</b>才能安全复用 —— 全注意力组缺一段 KV，模型算出来的结果就是错的。</p>
     *
     * @param perGroupHits 每个组的命中 token 数
     * @return 公共可复用的 token 数
     */
    public int longestCommonCacheHit(List<Integer> perGroupHits) {
        if (perGroupHits == null || perGroupHits.isEmpty()) return 0;
        int min = Integer.MAX_VALUE;
        for (int h : perGroupHits) min = Math.min(min, h);
        return min == Integer.MAX_VALUE ? 0 : min;
    }

    /**
     * 计算滑动窗口组的<b>连续命中块数</b>。
     *
     * <p>对齐上游 {@code _contiguous_blocks_for_hit}。</p>
     */
    public static int contiguousBlocksForHit(int slidingWindow, int blockSize) {
        return (slidingWindow - 1 + blockSize - 1) / blockSize;
    }

    /**
     * 计算滑动窗口组可以<b>跳过</b>（释放）的 token 数。
     *
     * <p>对齐上游 {@code SlidingWindowManager.get_num_skipped_tokens}：</p>
     * <pre>
     *   skipped = max(0, numComputedTokens - min(numComputedTokens, windowSize))
     * </pre>
     * <p>即：只保留最近 {@code windowSize} 个 token 的 KV，更早的可以释放。</p>
     *
     * @param numComputedTokens 已计算的 token 数
     * @param slidingWindow      窗口大小
     */
    public static int skippedTokens(int numComputedTokens, int slidingWindow) {
        int keep = Math.min(numComputedTokens, slidingWindow);
        return Math.max(0, numComputedTokens - keep);
    }

    @Override
    public void close() {
        managers.clear();
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder("KVCacheCoordinator{groups=");
        for (int i = 0; i < managers.size(); i++) {
            SingleTypeKVCacheManager m = managers.get(i);
            if (i > 0) sb.append(", ");
            sb.append(m.type()).append("(blockSize=").append(m.blockSize());
            if (m.type() == GroupType.SLIDING_WINDOW) {
                sb.append(", window=").append(m.slidingWindow())
                  .append(", 命中需连续块=").append(m.contiguousBlocksForHit());
            }
            sb.append(')');
        }
        return sb.append('}').toString();
    }
}
