/*
 * SGLang 后端的模型加载器。
 *
 * <p><b>SGLang 的特色</b>：<b>RadixAttention</b> —— 基于 token 前缀树的 KV 复用。
 * 多条请求共享相同前缀时，只算一次 prefill，后续请求直接命中前缀。</p>
 *
 * <p>RadixAttention 的性能含义：</p>
 * <pre>
 *   ✓ 优势：多请求共享前缀的场景下，prefill 成本可摊薄到接近 0
 *   ✗ 代价：KV 按 token 粒度切分到不同 block，读历史需要按前缀链 gather
 * </pre>
 *
 * <p>所以 SGLang 路径的特点是：<b>prefill 极快（可命中），decode 略慢于稠密</b>。</p>
 *
 * <p><b>本加载器的优化点</b>：</p>
 * <ul>
 *   <li>权重 device-direct 加载（峰值 = 1× 模型）；</li>
 *   <li>量化 checkpoint 分块反量化；</li>
 *   <li>radix block size 与 vLLM 保持一致（64），减少前缀树节点数；</li>
 *   <li>预分配 {@link org.bytedeco.pytorch.llm.sglang.RadixAttention}。</li>
 * </ul>
 */
package org.bytedeco.pytorch.llm.sglang.loading;

import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.sglang.RadixAttention;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;

/** SGLang 后端加载器：RadixAttention 前缀树路径。 */
public final class SglangModelLoader extends ModelLoader {

    /** radix 前缀树的 block 大小（token / block）。 */
    private int radixBlockSize = 64;
    /** 前缀缓存条目上限。 */
    private int maxPrefixCacheEntries = 4096;

    public SglangModelLoader(java.nio.file.Path modelDir, String deviceSpec,
                             org.bytedeco.pytorch.global.torch.ScalarType forceDtype) {
        super(modelDir, deviceSpec, forceDtype);
    }

    public SglangModelLoader withRadixBlockSize(int n) { this.radixBlockSize = n; return this; }
    public SglangModelLoader withMaxPrefixCacheEntries(int n) {
        this.maxPrefixCacheEntries = n; return this;
    }

    @Override
    protected String backendName() { return "sglang"; }

    @Override
    protected Module createModule(PretrainedConfig cfg, boolean quantized)
            throws IOException {
        org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions lopt =
                new org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions();
        // ★ 量化 checkpoint：权重由 QuantizedWeightLoader 提供，这里不加载 ★
        //   否则会在 MPS 上多分配一整份权重（内存翻倍）。
        lopt.loadWeights(!quantized);
        lopt.device(deviceSpec);
        org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.Bundle b =
                org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM
                        .fromLocal(modelDir.toString(), lopt);
        Module m = b.model();
        m.eval();
        return m;
    }

    @Override
    protected AutoCloseable createBackendResource(Module model, PretrainedConfig cfg) {
        try {
            RadixAttention radix = new RadixAttention(radixBlockSize);
            // ★ cache 几何由 resolveKvCacheHeads 统一决定（默认原生 GQA）★
            resolveKvCacheHeads(model, cfg);
            return new SglangResources(radix);
        } catch (Throwable t) {
            System.err.println("[sglang] 创建 RadixAttention 失败: " + t);
            return new EmptyResource();
        }
    }

    /** SGLang 的 radix 资源。 */
    static final class SglangResources implements AutoCloseable {
        final RadixAttention radix;

        SglangResources(RadixAttention radix) { this.radix = radix; }

        public RadixAttention radix() { return radix; }

        @Override public void close() {}
    }
}
