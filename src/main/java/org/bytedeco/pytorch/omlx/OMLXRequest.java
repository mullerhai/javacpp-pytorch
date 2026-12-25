/*
 * oMLX 1:1 企业级复刻 —— 请求对象。
 *
 * 对齐上游 omlx/request.py::Request。
 */
package org.bytedeco.pytorch.omlx;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * oMLX 请求（对齐上游 {@code Request}）。
 *
 * <p>请求在调度器里经历三个阶段：</p>
 * <ol>
 *   <li>{@code WAITING} —— 等待准入；</li>
 *   <li>{@code PREFILL} —— 分块 prefill 中（chunked prefill）；</li>
 *   <li>{@code DECODING} —— 逐 token 解码中。</li>
 * </ol>
 */
public final class OMLXRequest {

    /** 请求状态（对齐上游 {@code RequestStatus}）。 */
    public enum Status {
        WAITING, PREFILL, DECODING, FINISHED
    }

    /** 请求唯一 ID。 */
    private final String requestId;
    /** prompt token 序列。 */
    private final int[] promptTokenIds;
    /** 采样参数。 */
    private final OMLXSamplingParams samplingParams;

    /** 当前状态。 */
    private volatile Status status = Status.WAITING;
    /** 已计算的 token 数（prefill + decode 累计）。 */
    private volatile int numComputedTokens;
    /** 本轮 prefill 的起始偏移。 */
    private volatile int prefillStartOffset;
    /** 本轮 prefill 的分块大小。 */
    private volatile int prefillChunkSize;
    /** 已生成的 token。 */
    private final List<Integer> outputTokenIds = new ArrayList<>();
    /** 前缀缓存命中的 token 数。 */
    private volatile int prefixHitTokens;
    /** 前缀缓存命中的物理块。 */
    private volatile List<Integer> prefixBlockIds = List.of();
    /** 到达时刻（纳秒）—— FCFS 排序用。 */
    private final long arrivalNs;
    /** 首 token 延迟（毫秒）—— -1 表示尚未产出。 */
    private volatile long firstTokenMs = -1L;
    /** 结束原因。 */
    private volatile String finishReason;
    /** 本请求分配的物理块。 */
    private final List<Integer> allocatedBlockIds = new ArrayList<>();
    /** 请求 ID 自增器。 */
    private static final AtomicInteger SEQ = new AtomicInteger(0);

    public OMLXRequest(int[] promptTokenIds, OMLXSamplingParams samplingParams) {
        this.requestId = "omlx-" + SEQ.incrementAndGet();
        this.promptTokenIds = promptTokenIds == null ? new int[0] : promptTokenIds.clone();
        this.samplingParams = samplingParams == null ? OMLXSamplingParams.greedy() : samplingParams;
        this.arrivalNs = System.nanoTime();
    }

    public String requestId() { return requestId; }
    public int[] promptTokenIds() { return promptTokenIds; }
    public OMLXSamplingParams samplingParams() { return samplingParams; }
    public Status status() { return status; }
    public void setStatus(Status s) { this.status = s; }
    public int numComputedTokens() { return numComputedTokens; }
    public void setNumComputedTokens(int v) { this.numComputedTokens = v; }
    public int prefillStartOffset() { return prefillStartOffset; }
    public void setPrefillStartOffset(int v) { this.prefillStartOffset = v; }
    public int prefillChunkSize() { return prefillChunkSize; }
    public void setPrefillChunkSize(int v) { this.prefillChunkSize = v; }
    public List<Integer> outputTokenIds() { return outputTokenIds; }
    public int prefixHitTokens() { return prefixHitTokens; }
    public void setPrefixHitTokens(int v) { this.prefixHitTokens = v; }
    public List<Integer> prefixBlockIds() { return prefixBlockIds; }
    public void setPrefixBlockIds(List<Integer> v) { this.prefixBlockIds = v == null ? List.of() : List.copyOf(v); }
    public long arrivalNs() { return arrivalNs; }
    public long firstTokenMs() { return firstTokenMs; }
    public void setFirstTokenMs(long v) { this.firstTokenMs = v; }
    public String finishReason() { return finishReason; }
    public List<Integer> allocatedBlockIds() { return allocatedBlockIds; }

    /** 尚未计算的 token 数。 */
    public int numUncomputedTokens() {
        return Math.max(0, promptTokenIds.length - numComputedTokens);
    }

    /** prefill 是否已完成。 */
    public boolean isPrefillDone() { return numComputedTokens >= promptTokenIds.length; }

    /** 是否已生成足够多的 token。 */
    public boolean isFinished() { return status == Status.FINISHED; }

    /** 追加一个生成的 token。 */
    public void appendToken(int tokenId) {
        outputTokenIds.add(tokenId);
        numComputedTokens++;
    }

    /**
     * 标记请求结束。
     *
     * <p>同时唤醒等待该请求的客户端线程（虚拟线程场景下自旋会占满
     * ForkJoinPool 的载体线程，导致调度线程被饿死 → 在途数上不去）。</p>
     */
    public void markFinished(String reason) {
        this.status = Status.FINISHED;
        this.finishReason = reason;
        signalCompletion();
    }

    // ==================================================================
    // 完成通知（避免客户端自旋等待饿死载体线程）
    // ==================================================================

    /** 完成信号（供客户端 await）。 */
    private final java.util.concurrent.CompletableFuture<Void> completion =
            new java.util.concurrent.CompletableFuture<>();

    /** 唤醒等待者。 */
    private void signalCompletion() {
        completion.complete(null);
    }

    /**
     * 等待请求完成。
     *
     * @param timeoutMs 最长等待毫秒数
     * @return true 表示已完成
     */
    public boolean awaitCompletion(long timeoutMs) {
        try {
            completion.get(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS);
            return true;
        } catch (java.util.concurrent.TimeoutException te) {
            return false;
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            return false;
        } catch (java.util.concurrent.ExecutionException ee) {
            return isFinished();
        }
    }

    @Override
    public String toString() {
        return "OMLXRequest{" + requestId
                + ", status=" + status
                + ", computed=" + numComputedTokens + "/" + promptTokenIds.length
                + ", out=" + outputTokenIds.size()
                + ", prefixHit=" + prefixHitTokens + '}';
    }
}
