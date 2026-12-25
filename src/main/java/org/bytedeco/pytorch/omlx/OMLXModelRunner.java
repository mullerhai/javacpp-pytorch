/*
 * oMLX 1:1 企业级复刻 —— 模型执行器接口。
 *
 * 对齐上游 omlx 的 BatchGenerator 角色：把调度输出转成真实的模型前向。
 */
package org.bytedeco.pytorch.omlx;

/**
 * 模型执行器（对齐上游 {@code BatchGenerator} 的角色）。
 *
 * <p>实现类负责：</p>
 * <ol>
 *   <li>把 {@link OMLXScheduler.OMLXStepOutput} 里的 prefill chunk 与 decode
 *       组织成一次批前向；</li>
 *   <li>把 KV 写回 {@link OMLXMpsKvCache}；</li>
 *   <li>产出下一个 token 的 logits。</li>
 * </ol>
 */
public interface OMLXModelRunner {

    /**
     * 执行一次前向。
     *
     * @param output 调度器本步的输出
     */
    void run(OMLXScheduler.OMLXStepOutput output);

    /**
     * 取某请求下一次解码的 logits（长度 = vocabSize）。
     *
     * @param requestId 请求 ID
     * @return logits 数组；无则返回 null
     */
    float[] nextLogits(String requestId);

    /** 释放资源。 */
    default void close() { }
}
