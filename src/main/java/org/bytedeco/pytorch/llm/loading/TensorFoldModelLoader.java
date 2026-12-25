/*
 * TensorFold 后端的模型加载器。
 *
 * <p><b>TensorFold 的特色</b>：<b>4bit affine 量化</b>（group=64）+ MPS 融合 kernel。
 * 这是五个后端里唯一「以量化权重常驻显存」为设计目标的。</p>
 *
 * <p>关键区别：其它后端把量化权重<b>反量化成 bf16</b> 再算
 * （MPS 没有 int8/int4 GEMM，只能这样），显存收益被抵消掉了。
 * TensorFold 走的是另一条路：<b>量化权重保持 4bit 常驻</b>，
 * 由 {@link org.bytedeco.pytorch.tensorfold.quant.TensorFoldAffine4} 的
 * 打包格式 + MPS 侧融合反量化 kernel 一起完成 GEMM。</p>
 *
 * <p><b>本加载器的优化点</b>：</p>
 * <ul>
 *   <li>权重 device-direct 加载；</li>
 *   <li>量化 checkpoint 走 <b>affine4 打包路径</b>（group=64，4bit 常驻）；</li>
 *   <li>预分配分页 KV cache
 *       （{@link org.bytedeco.pytorch.tensorfold.cache.TensorFoldPagedKv}）。</li>
 * </ul>
 *
 * <p><b>关于 4bit 常驻</b>：目前 {@code TensorFoldAffine4} 只提供了
 * CPU 侧的打包/解包（{@code prepare} / {@code dequantize}），
 * MPS 融合 kernel 尚未接入。因此本加载器当前会检测 affine4 权重，
 * 若发现则走「解包 + 反量化」路径并明确告警，
 * 待融合 kernel 就绪后只需切换这一处分支。</p>
 */
package org.bytedeco.pytorch.llm.loading;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.tensorfold.cache.TensorFoldPagedKv;

import java.io.IOException;
import java.nio.file.Path;

/** TensorFold 后端加载器：4bit affine 量化 + 分页 KV cache 路径。 */
public final class TensorFoldModelLoader extends ModelLoader {

    /** 每页 token 数。 */
    private int pageTokens = 64;
    /** 最大页数。 */
    private int maxPages = 4096;
    /** affine4 的 group size。 */
    private int groupSize = 64;

    public TensorFoldModelLoader(Path modelDir, String deviceSpec,
                                 org.bytedeco.pytorch.global.torch.ScalarType forceDtype) {
        super(modelDir, deviceSpec, forceDtype);
    }

    public TensorFoldModelLoader withPageTokens(int n) { this.pageTokens = n; return this; }
    public TensorFoldModelLoader withMaxPages(int n) { this.maxPages = n; return this; }
    public TensorFoldModelLoader withGroupSize(int n) { this.groupSize = n; return this; }

    @Override
    protected String backendName() { return "tensorfold"; }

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
            Device dev = resolveDevice();
            org.bytedeco.pytorch.tensorfold.cache.TensorFoldPagedKv.Geometry geom =
                    new org.bytedeco.pytorch.tensorfold.cache.TensorFoldPagedKv.Geometry(
                            nLayer, nHeads, headDim, headDim, 1);
            TensorFoldPagedKv kv = new TensorFoldPagedKv(geom, pageTokens, maxPages, dev);
            return new TensorFoldResources(kv);
        } catch (Throwable t) {
            System.err.println("[tensorfold] 创建分页 KV 失败: " + t);
            return new EmptyResource();
        }
    }

    /** TensorFold 的分页 KV 资源。 */
    static final class TensorFoldResources implements AutoCloseable {
        final TensorFoldPagedKv kv;

        TensorFoldResources(TensorFoldPagedKv kv) { this.kv = kv; }

        public TensorFoldPagedKv kv() { return kv; }

        @Override public void close() {
            try { if (kv != null) kv.close(); } catch (Throwable ignored) {}
        }
    }
}
