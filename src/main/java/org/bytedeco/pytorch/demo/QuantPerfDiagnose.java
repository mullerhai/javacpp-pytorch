/*
 * 量化模型加载后的<b>性能</b>诊断。
 *
 * <p>现象：int8 命中 8/8（正确），但 324 ms/token（bf16 只要 18 ms）——
 * 慢了 18 倍。正确但极慢，说明<b>数值路径</b>出了问题（dtype / 设备 / 布局）。</p>
 *
 * <p>检查项：</p>
 * <ol>
 *   <li>绑定后每个参数的 dtype / device / 是否 contiguous；</li>
 *   <li>是否存在 fp32 与 bf16 <b>混用</b>（MPS 会退化成慢路径）；</li>
 *   <li>单次 forward 的耗时分布。</li>
 * </ol>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.nn.Module;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

public final class QuantPerfDiagnose {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";
        String bf16Dir = args.length > 1 ? args[0] : null;

        System.out.println("=== 量化模型性能诊断 ===");
        System.out.println("  模型: " + dir);
        System.out.println();

        ModelLoader.LoadedModel lm = ModelLoader.forBackend("native", Path.of(dir), "mps").load();
        Module model = lm.model();

        Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(model);

        System.out.println("[1] 参数 dtype / device 统计");
        Map<String, Integer> dtypeCount = new LinkedHashMap<>();
        Map<String, Integer> devCount = new LinkedHashMap<>();
        Map<String, Integer> contigCount = new LinkedHashMap<>();
        int totalBytes = 0;
        for (Tensor t : params.values()) {
            if (t == null || !t.defined()) continue;
            String dt = String.valueOf(t.scalar_type());
            String dv = String.valueOf(t.device());
            dtypeCount.merge(dt, 1, Integer::sum);
            devCount.merge(dv, 1, Integer::sum);
            contigCount.merge(String.valueOf(t.is_contiguous()), 1, Integer::sum);
            totalBytes += t.numel() * org.bytedeco.pytorch.torch.DType.elementSizeBytes(t.scalar_type());
        }
        System.out.println("    dtype:      " + dtypeCount);
        System.out.println("    device:     " + devCount);
        System.out.println("    contiguous: " + contigCount);
        System.out.printf("    总字节: %.2f MB%n", totalBytes / 1e6);
        System.out.println();

        System.out.println("[2] 抽样 5 个参数的详细信息");
        int i = 0;
        for (Map.Entry<String, Tensor> e : params.entrySet()) {
            if (i++ >= 5) break;
            Tensor t = e.getValue();
            System.out.printf("    %-46s %-10s contig=%-5s numel=%d%n",
                    e.getKey(), t.scalar_type(), t.is_contiguous(), t.numel());
        }
        System.out.println();

        // ---- 3) 单次 forward 计时 ----
        Device dev = lm.device();
        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
        long[] one = {0};
        Tensor ids = torch.tensor(new long[][]{one}, i64);

        org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv =
                new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        lm.config().numHiddenLayers(),
                        lm.config().numAttentionHeads(),
                        lm.config().headDim() > 0 ? lm.config().headDim()
                                : lm.config().hiddenSize()
                                        / Math.max(1, lm.config().numAttentionHeads()),
                        512, dev, torch.kBFloat16());

        System.out.println("[3] forward 计时（10 步）");
        try {
            for (int w = 0; w < 3; w++) {
                CachedForwardResultT(model, ids, kv, w);
            }
            long t0 = System.nanoTime();
            for (int s = 0; s < 10; s++) {
                CachedForwardResultT(model, ids, kv, 10 + s);
            }
            double ms = (System.nanoTime() - t0) / 1e6 / 10;
            System.out.printf("    forward: %.2f ms/step%n", ms);
        } catch (Throwable t) {
            System.out.println("    forward 失败: " + t);
        }
        kv.close();
        lm.close();
    }

    private static void CachedForwardResultT(Module model, Tensor ids,
                                             org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv,
                                             int step) {
        kv.ensureCapacity(1);
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                SixBackendRealGenBridge.cachedForward(model, ids, step,
                        kv.rawKViews(), kv.rawVViews());
        kv.advance(1);
        r.hidden().cpu();
    }
}
