/*
 * oMLX 1:1 企业级复刻 —— 过载异常（背压）。
 *
 * 对齐上游的准入拒绝路径（HTTP 429 Too Many Requests + Retry-After 语义）。
 */
package org.bytedeco.pytorch.omlx;

/**
 * 调度器过载异常 —— 请求被准入控制拒绝。
 *
 * <p>当等待队列达到上限（{@code max_waiting_requests}）时抛出，
 * 调用方应按 429 的语义退避重试，而不是无限堆积（否则 JVM 堆会 OOM）。</p>
 */
public class OMLXOverloadedException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /** 建议的重试等待时间（毫秒）。 */
    private final long retryAfterMs;

    public OMLXOverloadedException(String message) {
        this(message, 50L);
    }

    public OMLXOverloadedException(String message, long retryAfterMs) {
        super(message);
        this.retryAfterMs = retryAfterMs;
    }

    /** 建议的重试等待时间（毫秒）—— 对应 HTTP 的 {@code Retry-After} 头。 */
    public long retryAfterMs() { return retryAfterMs; }
}
