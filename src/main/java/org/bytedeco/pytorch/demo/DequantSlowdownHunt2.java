package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.llm.loading.ModelLoader;
import org.bytedeco.pytorch.llm.transformers.loading.WeightLoader;

import java.util.Map;
import org.bytedeco.pytorch.global.torch;

/**
 * 决定性判别实验：<b>把全部 311 个 bf16 权重</b>用「反量化那条路径」重建，
 * 再测 forward 速度。
 *
 * <p>反量化路径的分配方式：</p>
 * <pre>
 *   hostBuf (Java BytePointer, pageable)
 *     → torch.from_blob(hostBuf).clone()   ← CPU fp32/bf16 张量
 *     → .to(device, outDtype)              ← 新的 MPS 分配
 * </pre>
 *
 * <p>原生路径的分配方式：</p>
 * <pre>
 *   safetensors mmap (pinned) → 直接 ZERO_COPY 绑到 MPS
 * </pre>
 *
 * <p>若重建后 forward 变慢 ⇒ 是<b>分配方式</b>（页锁定 vs 可分页内存）；
 * 若不变慢 ⇒ 是<b>数值</b>问题（但命中率 8/8 已经排除了数值问题）。</p>
 */
public class DequantSlowdownHunt2 {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        System.out.println("=== 分配路径决定性实验 ===");

        // ---------- A: 原样加载 ----------
        ModelLoader loader = ModelLoader.forBackend("native", java.nio.file.Path.of(dir), "mps");
        ModelLoader.LoadedModel loaded = loader.load();
        try {
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM model =
                    (org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) loaded.model();

            double base = timeForward(model);
            System.out.printf("  [A] 原生 ZERO_COPY 加载:   %.2f ms/step%n", base);

            // ---------- B: 全部权重用 from_blob→clone→to(device) 重建 ----------
            Map<String, Tensor> ps = WeightLoader.collectNamedParameters(model);
            int rebuilt = 0;
            for (Map.Entry<String, Tensor> e : ps.entrySet()) {
                Tensor src = e.getValue();
                if (src == null || !src.defined()) continue;
                try {
                    Tensor cpuSrc = src.to(torch.kBFloat16()).cpu();
                    long[] shape = cpuSrc.shape();
                    org.bytedeco.javacpp.BytePointer bp =
                            (org.bytedeco.javacpp.BytePointer) cpuSrc.data_ptr();
                    int nbytes = (int) (cpuSrc.numel() * 2);
                    org.bytedeco.javacpp.BytePointer host =
                            new org.bytedeco.javacpp.BytePointer(nbytes);
                    for (int i = 0; i < nbytes; i++) host.put(i, bp.get(i));
                    Tensor cpuT = torch.from_blob(host, shape,
                            new org.bytedeco.pytorch.TensorOptions(torch.kBFloat16())).clone();
                    host.close();
                    Tensor devT = cpuT.to(loaded.device(), torch.kBFloat16());
                    cpuT.close();
                    src.set_data(devT);
                    rebuilt++;
                } catch (Throwable t) {
                    System.err.println("  重建失败 " + e.getKey() + ": " + t);
                }
            }
            System.out.printf("  已用「反量化路径」重建 %d 个权重%n", rebuilt);
            double after = timeForward(model);
            System.out.printf("  [B] from_blob→clone→to:    %.2f ms/step  (%.2fx)%n",
                    after, after / base);
            System.out.println();
            if (after > base * 1.5) {
                System.out.println("  ⇒ 结论：是【分配方式】的问题（不是数值）");
            } else {
                System.out.println("  ⇒ 结论：分配方式无影响，慢的原因在别处");
            }
        } finally {
            loaded.close();
        }
    }

    private static double timeForward(
            org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM model) {
        org.bytedeco.pytorch.Device dev = new org.bytedeco.pytorch.Device(
                org.bytedeco.pytorch.global.torch.kMPS());
        Tensor ids = org.bytedeco.pytorch.global.torch.tensor(new long[][]{{1, 2, 3}})
                .to(dev, org.bytedeco.pytorch.global.torch.kLong());
        for (int i = 0; i < 5; i++) {
            model.forwardCached(ids, 0, null, null);
            org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
        }
        int iters = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            model.forwardCached(ids, 0, null, null);
            org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
        }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
