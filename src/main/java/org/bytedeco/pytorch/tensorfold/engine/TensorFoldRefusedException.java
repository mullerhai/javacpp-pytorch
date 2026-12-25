/*
 * TensorFold 1:1 企业级复刻 —— 准入拒绝异常。
 *
 * 对齐上游 zig/src/server/request_admission.zig::Refusal 与
 * zig/src/server/engine_refusal.zig 的 HTTP 语义。
 *
 * <p>上游把拒绝映射成 HTTP 429（Too Many Requests）+ {@code Retry-After}，
 * 响应体带机器可读的 {@code code}（见 {@link TensorFoldAdmission.Refusal#code()}）。</p>
 */
package org.bytedeco.pytorch.tensorfold.engine;

/**
 * 准入拒绝异常（对应 HTTP 429 + Retry-After）。
 */
public class TensorFoldRefusedException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    private final transient TensorFoldAdmission.Refusal refusal;

    public TensorFoldRefusedException(TensorFoldAdmission.Refusal refusal) {
        super(refusal == null ? "请求被拒绝" : refusal.code() + "：" + refusal.message());
        this.refusal = refusal;
    }

    /** 拒绝详情。 */
    public TensorFoldAdmission.Refusal refusal() { return refusal; }

    /** HTTP 状态码（上游统一 429）。 */
    public int httpStatus() { return 429; }

    /** {@code Retry-After} 秒数。 */
    public int retryAfterSeconds() {
        return refusal == null ? 1 : refusal.retryAfterSeconds();
    }
}
