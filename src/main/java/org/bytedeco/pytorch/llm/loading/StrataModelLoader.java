/*
 * Strata 后端的模型加载器。
 *
 * <p><b>Strata 的特色</b>：<b>分层 KV 驻留</b> —— 热块在 GPU（MPS/CUDA），
 * 冷块溢写到磁盘（NVMe）。目标是让「显存装不下的长上下文」也能跑。</p>
 *
 * <p>分层带来的性能影响：</p>
 * <pre>
 *   ✓ 优势：显存占用可控，支持超长上下文 + 多租户
 *   ✗ 代价：冷块命中时要走 PCIe / NVMe I/O（比 GPU 读慢 10~100 倍）
 * </pre>
 *
 * <p>所以 Strata 路径必须做<b>温度感知</b>：热点应该尽量留在 GPU。</p>
 *
 * <p><b>本加载器的优化点</b>：</p>
 * <ul>
 *   <li>权重 device-direct 加载；</li>
 *   <li>量化 checkpoint 分块反量化（长上下文场景下显存尤其宝贵）；</li>
 *   <li>预分配 {@link org.bytedeco.pytorch.strata.cache.StrataTieredKv}
 *       —— 冷存目录挂在模型目录旁，避免每次重写目录树。</li>
 * </ul>
 */
package org.bytedeco.pytorch.llm.loading;

import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.strata.cache.StrataTieredKv;

import java.io.IOException;
import java.nio.file.Path;

/** Strata 后端加载器：分层（GPU/磁盘）KV 驻留路径。 */
public final class StrataModelLoader extends ModelLoader {

    /** 热块上限（GPU 上保留多少 KV block）。 */
    private int maxHotBlocks = 512;
    /** 冷存上限（字节）。 */
    private long maxColdBytes = 8L * 1024 * 1024 * 1024;

    public StrataModelLoader(Path modelDir, String deviceSpec,
                             org.bytedeco.pytorch.global.torch.ScalarType forceDtype) {
        super(modelDir, deviceSpec, forceDtype);
    }

    public StrataModelLoader withHotBlocks(int n) { this.maxHotBlocks = n; return this; }
    public StrataModelLoader withMaxColdBytes(long n) { this.maxColdBytes = n; return this; }

    @Override
    protected String backendName() { return "strata"; }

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
            // 冷存目录：放在模型目录旁边的 .strata_kv 下，复用已有目录树
            Path coldDir = modelDir.resolveSibling(modelDir.getFileName() + ".strata_kv");
            org.bytedeco.pytorch.Device dev = resolveDevice();
            // ★ cache 几何由 resolveKvCacheHeads 统一决定（默认原生 GQA）★
            resolveKvCacheHeads(model, cfg);
            StrataTieredKv kv = new StrataTieredKv(coldDir, maxHotBlocks, maxColdBytes, dev);
            return new StrataResources(kv);
        } catch (Throwable t) {
            System.err.println("[strata] 创建分层 KV 失败: " + t);
            return new EmptyResource();
        }
    }

    /** Strata 的分层 KV 资源。 */
    static final class StrataResources implements AutoCloseable {
        final StrataTieredKv kv;

        StrataResources(StrataTieredKv kv) { this.kv = kv; }

        public StrataTieredKv kv() { return kv; }

        @Override public void close() {
            try { if (kv != null) kv.close(); } catch (Throwable ignored) {}
        }
    }
}
