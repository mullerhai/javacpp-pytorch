/*
 * 让 {@link EagerProfile} 复用 {@code SixBackendRealGen} 的核心推理路径。
 *
 * <p>放在同一个包里，才能访问 package-private 的 {@code cachedForward}
 * （它对 Qwen3 / Qwen2 / Llama / GLM 做了架构分发）。</p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult;

public final class SixBackendRealGenBridge {

    private SixBackendRealGenBridge() {}

    public static CachedForwardResult cachedForward(Module model, Tensor ids, long pos,
                                                   Tensor[] pastKs, Tensor[] pastVs) {
        return SixBackendRealGen.cachedForward(model, ids, pos, pastKs, pastVs);
    }

    public static Tensor catDim2(Tensor a, Tensor b) {
        return SixBackendRealGen.catDim2(a, b);
    }

    /** 取最后一列 logits 的 argmax（与 SixBackendRealGen 同源）。 */
    public static int argmaxLast(Tensor logits) {
        return SixBackendRealGen.argmaxLastImpl(logits);
    }

    /**
     * 把问题编码成 token ids（走 chat template）。
     *
     * <p>与 {@code SixBackendRealGen.encode} 同源，但公开出来供评测工具复用。</p>
     */
    public static int[] encodePrompt(
            org.bytedeco.pytorch.llm.tokenizers.FastTokenizer tok,
            org.bytedeco.pytorch.llm.transformers.tokenization.ChatTemplate ct,
            String question) {
        return SixBackendRealGen.encodeImpl(tok, ct, question);
    }
}
