/*
 * 定位「反量化后 forward 变慢」的根因。
 *
 * <p>现象：bf16 模型 forward = 18 ms，int8 反量化后（同样是 bf16、同样 contiguous）
 * forward = 28 ms，慢 55%。</p>
 *
 * <p>两种可能：</p>
 * <ol>
 *   <li><b>数值</b>：反量化的权重值分布不同 → GEMM 走了不同分支？</li>
 *   <li><b>分配方式</b>：反量化权重是「CPU buffer → clone → .to(device)」创建的，
 *       而 bf16 走的是「预建 MPS 张量 → set_data」。后者可能是 MPS 的
 *       <b>私有内存池</b>，前者可能落在普通堆上 → 访存对齐/缓存行为不同。</li>
 * </ol>
 *
 * <p>判别实验：把<b>原始 bf16 权重</b>用「from_blob → clone → .to(device)」的
 * 路径重新建一遍，绑回模型。如果 forward 也变慢 ⇒ 是<b>分配方式</b>的问题；
 * 如果不变慢 ⇒ 是<b>数值</b>的问题。</p>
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
import java.util.Map;

public final class DequantSlowdownHunt {

    public static void main(String[] args) throws Exception {
        String bf16Dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        Device dev = new Device(torch.kMPS());

        // ---------- 基准：原样 bf16 ----------
        System.out.println("=== [A] 原样 bf16 加载 ===");
        ModelLoader.LoadedModel base =
                ModelLoader.forBackend("native", Path.of(bf16Dir), "mps").load();
        Module model = base.model();
        System.out.printf("  forward: %.2f ms/step%n", forwardMs(model, dev));
        System.out.printf("  forward: %.2f ms/step (再测一次)%n", forwardMs(model, dev));

        // ---------- 实验：同样内容，但换分配路径 ----------
        System.out.println();
        System.out.println("=== [B] 同样内容，但用 from_blob→clone→to(device) 重建 ===");

        Map<String, Tensor> orig =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(
                        new java.io.File(bf16Dir, "model.safetensors"),
                        org.bytedeco.pytorch.data.safetensors.LoadOptions.weightsOnlyLoad());

        Map<String, Tensor> params =
                org.bytedeco.pytorch.llm.transformers.loading.WeightLoader
                        .collectNamedParameters(model);

        int rebuilt = 0;
        int skipped = 0;
        for (Map.Entry<String, Tensor> e : orig.entrySet()) {
            Tensor src = e.getValue();
            if (src == null || !src.defined() || src.dim() != 2) { skipped++; continue; }
            Tensor dst = params.get(e.getKey());
            if (dst == null || !dst.defined()) { skipped++; continue; }

            // ★ 走「反量化」那条路径：CPU buffer → clone → .to(device) ★
            long[] shape = src.shape();
            int rows = (int) shape[0], cols = (int) shape[1];
            // 先把原始 bf16 拷到 CPU（走 PyTorch 自己的 .cpu()，保证字节序正确）
            Tensor srcCpu = src.to(torch.kBFloat16()).cpu();
            Tensor cpuT = torch.from_blob(srcCpu.data_ptr(),
                    new long[]{rows, cols},
                    new TensorOptions(torch.kBFloat16())).clone();
            Tensor devT = cpuT.to(dev, torch.kBFloat16());
            cpuT.close();
            dst.set_data(devT);
            rebuilt++;
        }
        System.out.println("  已重建 " + rebuilt + " 个权重，跳过 " + skipped
                + " 个（数值完全不变，只换分配路径）");
        System.out.printf("  forward: %.2f ms/step%n", forwardMs(model, dev));
        System.out.printf("  forward: %.2f ms/step (再测一次)%n", forwardMs(model, dev));
    }

    /** 跑 N 步 forward，返回 ms/step。 */
    private static double forwardMs(Module model, Device dev) {
        TensorOptions i64 = new TensorOptions(torch.kLong()).device(new DeviceOptional(dev));
        long[] one = {0};
        Tensor ids = torch.tensor(new long[][]{one}, i64);

        org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv =
                new org.bytedeco.pytorch.llm.kvcache.DenseKvCache(
                        28, 16, 128, 256, dev, torch.kBFloat16());

        for (int i = 0; i < 3; i++) step(model, ids, kv, i);
        int N = 10;
        long t0 = System.nanoTime();
        for (int i = 0; i < N; i++) step(model, ids, kv, 10 + i);
        double ms = (System.nanoTime() - t0) / 1e6 / N;
        kv.close();
        return ms;
    }

    private static void step(Module model, Tensor ids,
                             org.bytedeco.pytorch.llm.kvcache.DenseKvCache kv, int pos) {
        kv.ensureCapacity(1);
        org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                SixBackendRealGenBridge.cachedForward(model, ids, pos,
                        kv.rawKViews(), kv.rawVViews());
        kv.advance(1);
        r.hidden().cpu();
    }
}
