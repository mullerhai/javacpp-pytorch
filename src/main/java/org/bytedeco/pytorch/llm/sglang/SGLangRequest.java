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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * SGLang 的一个请求（{@code ReqState}）。
 *
 * <p>与 vLLM 的 {@link org.bytedeco.pytorch.llm.vllm.Sequence} 相比，
 * 多了几个 SGLang 特有的字段：</p>
 *
 * <ul>
 *   <li>{@link #prefixHitTokens()} —— 前缀命中的 token 数（RadixAttention 的功劳）；</li>
 *   <li>{@link #chunkedPrefillRemaining()} —— 分块 prefill 时还剩多少 chunk；</li>
 *   <li>{@link #streamingTokens()} —— 流式输出的 token 缓冲。</li>
 * </ul>
 */
public final class SGLangRequest {

    private static final AtomicLong NEXT_ID = new AtomicLong(1);

    /** 请求状态机。 */
    public enum Status {
        /** 排队中。 */
        WAITING,
        /** 正在 prefill（可能分多块）。 */
        PREFILLING,
        /** prefill 完成，进入 decode。 */
        DECODING,
        /** 已完成。 */
        FINISHED,
        /** 被取消。 */
        ABORTED
    }

    private final long requestId;
    private final int[] promptTokenIds;
    private final SGLangSamplingParams samplingParams;
    private final long arrivalNs;

    private final List<Integer> outputTokenIds = new ArrayList<>();
    private Status status = Status.WAITING;

    /** 已经算过 KV 的 token 数（含前缀命中部分）。 */
    private int numComputedTokens = 0;
    /** RadixAttention 前缀命中的 token 数。 */
    private int prefixHitTokens = 0;
    /** 命中的物理页。 */
    private List<Integer> prefixPages = List.of();

    /**
     * LCP（最长公共前缀）排序键的缓存值。
     *
     * <p>调度器用它做「最长前缀匹配优先」的排序。上游 SGLang 用的是
     * {@code num_matched_prefix_tokens}（RadixCache 已算好的值）。</p>
     *
     * <p>缓存的原因：不缓存的话 comparator 每次比较都要重新遍历
     * running 队列求 LCP → $O(n^2 \log n)$，万级并发下每步几百毫秒。</p>
     */
    private int lcpSortKey = -1;

    /** LCP 排序键所属的「世代号」（-1 = 尚未计算）。 */
    private int lcpSortEpoch = -1;

    private long firstTokenNs = -1L;
    private long finishedNs = -1L;
    private String finishReason = null;

    public SGLangRequest(int[] promptTokenIds, SGLangSamplingParams samplingParams) {
        this.requestId = NEXT_ID.getAndIncrement();
        this.promptTokenIds = Objects.requireNonNull(promptTokenIds, "promptTokenIds").clone();
        this.samplingParams = Objects.requireNonNull(samplingParams, "samplingParams");
        this.arrivalNs = System.nanoTime();
    }

    public long requestId() { return requestId; }
    public int[] promptTokenIds() { return promptTokenIds.clone(); }
    public int promptLen() { return promptTokenIds.length; }
    public SGLangSamplingParams samplingParams() { return samplingParams; }
    public Status status() { return status; }
    public void setStatus(Status s) { this.status = Objects.requireNonNull(s); }
    public long arrivalNs() { return arrivalNs; }
    public long firstTokenNs() { return firstTokenNs; }
    public long finishedNs() { return finishedNs; }
    public String finishReason() { return finishReason; }

    public int numComputedTokens() { return numComputedTokens; }
    public void setNumComputedTokens(int n) { this.numComputedTokens = n; }

    public int prefixHitTokens() { return prefixHitTokens; }
    public void setPrefixHitTokens(int n) { this.prefixHitTokens = n; }

    public List<Integer> prefixPages() { return prefixPages; }
    public void setPrefixPages(List<Integer> pages) {
        this.prefixPages = pages == null ? List.of() : List.copyOf(pages);
    }

    /** LCP 排序键的缓存值（-1 = 尚未计算）。 */
    public int lcpSortKey() { return lcpSortKey; }
    /** LCP 排序键所属的世代号（-1 = 尚未计算）。 */
    public int lcpSortEpoch() { return lcpSortEpoch; }
    /** 同时设置 LCP 排序键与世代号。 */
    public void setLcpSortKey(int v, int epoch) {
        this.lcpSortKey = v;
        this.lcpSortEpoch = epoch;
    }

    public List<Integer> outputTokenIds() { return Collections.unmodifiableList(outputTokenIds); }
    public int numOutputTokens() { return outputTokenIds.size(); }
    public int totalTokens() { return promptTokenIds.length + outputTokenIds.size(); }

    /** 还没算 KV 的 prompt token 数。 */
    public int numUncomputedTokens() {
        return Math.max(0, promptTokenIds.length - numComputedTokens);
    }

    /** prefill 是否已完成。 */
    public boolean isPrefillDone() { return numComputedTokens >= promptTokenIds.length; }

    public boolean isFinished() {
        return status == Status.FINISHED || status == Status.ABORTED;
    }

    /** 追加一个采样出来的 token。 */
    public void appendToken(int tokenId) {
        outputTokenIds.add(tokenId);
        if (firstTokenNs < 0) firstTokenNs = System.nanoTime();
    }

    public void markFinished(String reason) {
        this.status = Status.FINISHED;
        this.finishReason = reason == null ? "stop" : reason;
        this.finishedNs = System.nanoTime();
    }

    public void markAborted() {
        this.status = Status.ABORTED;
        this.finishReason = "abort";
        this.finishedNs = System.nanoTime();
    }

    /** prompt + 输出的全部 token（给 repetition penalty 用）。 */
    public List<Integer> allTokenIds() {
        List<Integer> all = new ArrayList<>(promptTokenIds.length + outputTokenIds.size());
        for (int id : promptTokenIds) all.add(id);
        all.addAll(outputTokenIds);
        return all;
    }

    public int[] outputTokenIdsArray() {
        int[] a = new int[outputTokenIds.size()];
        for (int i = 0; i < a.length; i++) a[i] = outputTokenIds.get(i);
        return a;
    }

    /** 首 token 延迟（TTFT）。 */
    public double ttftMs() {
        if (firstTokenNs < 0) return -1;
        return (firstTokenNs - arrivalNs) / 1_000_000.0;
    }

    /** 总延迟。 */
    public double latencyMs() {
        long end = finishedNs > 0 ? finishedNs : System.nanoTime();
        return (end - arrivalNs) / 1_000_000.0;
    }

    /**
     * 分块 prefill 还需要几个 chunk。
     *
     * @param chunkSize 每块多少 token（0 = 不分块，返回 1）
     */
    public int chunkedPrefillRemaining(int chunkSize) {
        if (chunkSize <= 0) return isPrefillDone() ? 0 : 1;
        int remaining = numUncomputedTokens();
        return (remaining + chunkSize - 1) / chunkSize;
    }

    @Override
    public String toString() {
        return "SGLangRequest{id=" + requestId + ", status=" + status
                + ", prompt=" + promptTokenIds.length
                + ", out=" + outputTokenIds.size()
                + ", computed=" + numComputedTokens
                + ", prefixHit=" + prefixHitTokens + "}";
    }
}
