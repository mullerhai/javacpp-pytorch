/*
 * vLLM 后端的模型加载器。
 *
 * <p><b>vLLM 的特色</b>：<b>分页 KV cache</b>（PagedAttention）+ 连续批处理。</p>
 *
 * <p>分页带来的性能影响（必须正视）：</p>
 * <pre>
 *   分页 cache 的每步「读历史」需要 gather —— 把散落在各 block 的
 *   KV 收集成连续张量。这是一次 O(n) 的拷贝 + 一次分配。
 *
 *   稠密 cache 则是 narrow(0, pos) 的零拷贝 view。
 * </pre>
 *
 * <p>所以 vLLM 路径的单序列延迟<b>天生比 native 差</b> ——
 * 这是 PagedAttention 用显存碎片换来的代价，不是 bug。
 * 但我们仍然可以优化掉<b>分配</b>这一块：复用 gather 的目标 buffer。</p>
 *
 * <p><b>本加载器的优化点</b>：</p>
 * <ul>
 *   <li>权重 device-direct 加载（峰值 = 1× 模型）；</li>
 *   <li>量化 checkpoint 分块反量化；</li>
 *   <li>预分配 {@link org.bytedeco.pytorch.llm.vllm.cache.CacheEngine}
 *       + {@link org.bytedeco.pytorch.llm.vllm.cache.BlockPool}；</li>
 *   <li>把 block size 调大（默认 16 → 64），减少 block 表项与 gather 次数。</li>
 * </ul>
 */
package org.bytedeco.pytorch.llm.vllm.loading;

import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.llm.vllm.EngineConfig;
import org.bytedeco.pytorch.llm.vllm.cache.BlockPool;
import org.bytedeco.pytorch.llm.vllm.cache.CacheEngine;
import org.bytedeco.pytorch.nn.Module;

import java.io.IOException;

/** vLLM 后端加载器：分页 KV cache + 连续批处理。 */
public final class VllmModelLoader extends ModelLoader {

    /** KV block 大小（token / block）。 */
    private int blockSize = 64;
    /** KV block 总数。 */
    private int numKvBlocks = 2048;
    /** 同时处理的请求数。 */
    private int maxNumSeqs = 32;

    public VllmModelLoader(java.nio.file.Path modelDir, String deviceSpec,
                           org.bytedeco.pytorch.global.torch.ScalarType forceDtype) {
        super(modelDir, deviceSpec, forceDtype);
    }

    public VllmModelLoader withBlockSize(int n) { this.blockSize = n; return this; }
    public VllmModelLoader withNumKvBlocks(int n) { this.numKvBlocks = n; return this; }
    public VllmModelLoader withMaxNumSeqs(int n) { this.maxNumSeqs = n; return this; }

    @Override
    protected String backendName() { return "vllm"; }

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
            int nLayer = cfg.numHiddenLayers();
            // ★ cache 几何由 resolveKvCacheHeads 统一决定（默认原生 GQA）★
            int nHeads = resolveKvCacheHeads(model, cfg);
            int headDim = cfg.headDim() > 0 ? cfg.headDim()
                    : cfg.hiddenSize() / Math.max(1, cfg.numAttentionHeads());
            int vocab = cfg.vocabSize();

            EngineConfig ec = EngineConfig.builder()
                    .blockSize(blockSize)
                    .numKvBlocks(numKvBlocks)
                    .kvBlockSize(blockSize)
                    .maxBlocks(numKvBlocks)
                    .maxNumSeqs(maxNumSeqs)
                    .numLayers(nLayer)
                    .numHeads(nHeads)
                    .headDim(headDim)
                    .vocabSize(vocab)
                    .device(deviceSpec)
                    .kvDtype(resolveDtype(cfg).toString())
                    .enablePrefixCaching(true)
                    .build();

            CacheEngine cache = new CacheEngine(ec);
            BlockPool pool = new BlockPool(numKvBlocks, blockSize, 0);

            // 组合成一个可关闭的资源
            return new VllmResources(cache, pool);
        } catch (Throwable t) {
            System.err.println("[vllm] 创建分页 cache 失败: " + t);
            return new EmptyResource();
        }
    }

    /** vLLM 的分页资源组合。 */
    static final class VllmResources implements AutoCloseable {
        final CacheEngine cache;
        final BlockPool pool;

        VllmResources(CacheEngine cache, BlockPool pool) {
            this.cache = cache;
            this.pool = pool;
        }

        public CacheEngine cache() { return cache; }
        public BlockPool pool() { return pool; }

        @Override public void close() {
            try { if (cache != null) cache.close(); } catch (Throwable ignored) {}
        }
    }
}
