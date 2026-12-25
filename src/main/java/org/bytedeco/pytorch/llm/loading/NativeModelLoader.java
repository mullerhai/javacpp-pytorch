/*
 * native 后端的模型加载器。
 *
 * <p><b>native 的特色</b>：最朴素的路径 —— eager 模块 + <b>稠密</b> KV cache。
 * 不做分页、不做前缀树、不做分层，因为 native 的定位就是
 * 「单序列低延迟」—— 稠密 cache 的 O(1) 追加 + 零拷贝视图最快。</p>
 *
 * <p><b>加载优化点</b>：</p>
 * <ul>
 *   <li>权重 device-direct 加载（checkpoint 字节直接落显存，
 *       峰值内存 = 1× 模型，不是 2×）；</li>
 *   <li>量化 checkpoint 走分块反量化（峰值 ~几 MB）；</li>
 *   <li>稠密 KV cache 预分配（避免每 token 的 168 次 cat）。</li>
 * </ul>
 */
package org.bytedeco.pytorch.llm.loading;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.kvcache.DenseKvCache;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;

/** native 后端加载器：稠密 KV cache 路径。 */
public final class NativeModelLoader extends ModelLoader {

    /** 预分配的 KV cache 上下文长度。 */
    private int kvContextLength = 2048;

    public NativeModelLoader(java.nio.file.Path modelDir, String deviceSpec,
                             org.bytedeco.pytorch.global.torch.ScalarType forceDtype) {
        super(modelDir, deviceSpec, forceDtype);
    }

    /** 设置 KV cache 的最大上下文长度。 */
    public NativeModelLoader withContextLength(int len) {
        this.kvContextLength = len;
        return this;
    }

    @Override
    protected String backendName() { return "native"; }

    @Override
    protected Module createModule(PretrainedConfig cfg, boolean quantized)
            throws IOException {
        // 复用 AutoModelForCausalLM 的建模逻辑（含 tied embedding 等）。
        // ★ 量化 checkpoint 时不加载权重（由 QuantizedWeightLoader 提供）★
        //   否则 MPS 上会多分配一整份权重 —— 内存直接翻倍。
        org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions lopt =
                new org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM.LoadOptions();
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
            int nLayer = cfg.numHiddenLayers();
            // ★ cache 几何由 resolveKvCacheHeads 统一决定（默认原生 GQA：
            //   cache 存 nKvHeads 个头，注意力内核内部广播，省掉 repeatKv 拷贝）★
            int cacheHeads = resolveKvCacheHeads(model, cfg);
            int headDim = cfg.headDim() > 0 ? cfg.headDim()
                    : cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads());
            Device dev = resolveDevice();
            org.bytedeco.pytorch.global.torch.ScalarType dt = resolveDtype(cfg);
            return new DenseKvCache(nLayer, cacheHeads, headDim, kvContextLength, dev, dt);
        } catch (Throwable t) {
            return new EmptyResource();
        }
    }
}
