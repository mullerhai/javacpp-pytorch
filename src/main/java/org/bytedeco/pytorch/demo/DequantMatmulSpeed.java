package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.nn.modules.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.util.Map;

/**
 * 测「反量化权重」与「原生权重」在 MPS 上的 <b>裸 matmul 速度</b>。
 *
 * <p>现象：int8 模型（权重反量化成 bf16）与 bf16 模型<b>布局完全一致</b>
 * （contig=true, stride=[K,1], offset=0, dtype=BFloat16, device=MPS），
 * 但解码慢 8 倍。</p>
 *
 * <p>布局一致还剩一个变量：<b>底层 storage 的性质</b>。
 * MPS 的缓存分配器分两种：</p>
 * <ul>
 *   <li><b>shared/managed</b>（CPU 可直接访问）—— 零拷贝绑定 safetensors mmap 走这条；</li>
 *   <li><b>private</b>（仅 GPU 可访问）—— {@code .to(device)} 从 pageable CPU
 *       内存搬上来的走这条，需要 staging buffer。</li>
 * </ul>
 * <p>如果 private storage 的权重在 GEMV 时走的是<b>慢路径</b>，就能解释这 8 倍。</p>
 */
public class DequantMatmulSpeed {

    public static void main(String[] args) throws Exception {
        String bf16Dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String int8Dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        Device dev = new Device(torch.kMPS());
        System.out.println("=== 反量化权重 vs 原生权重：裸 matmul 速度 ===");

        // ---- 原生权重 ----
        Map<String, Tensor> bf16 = org.bytedeco.pytorch.data.safetensors.SafeTensors
                .loadAsTensors(new java.io.File(bf16Dir + "/model.safetensors"), false);
        Tensor wNative = bf16.get("model.layers.0.self_attn.q_proj.weight")
                .to(dev, torch.kBFloat16());

        // ---- 反量化权重 ----
        org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader.Result qr =
                org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader.load(
                        new java.io.File(int8Dir + "/model.safetensors"),
                        dev, torch.kBFloat16());
        Tensor wDequant = qr.dequantized.get("model.layers.0.self_attn.q_proj.weight");

        System.out.printf("  原生:   shape=%s contig=%s stride0=%d offset=%d ptr=%d%n",
                java.util.Arrays.toString(wNative.shape()), wNative.is_contiguous(),
                wNative.stride(0), wNative.storage_offset(), wNative.data_ptr().address());
        System.out.printf("  反量化: shape=%s contig=%s stride0=%d offset=%d ptr=%d%n",
                java.util.Arrays.toString(wDequant.shape()), wDequant.is_contiguous(),
                wDequant.stride(0), wDequant.storage_offset(), wDequant.data_ptr().address());

        // 注意：q_proj 在 safetensors 里是 [out, in] = [2048, 1024]，
        // 而 LinearImpl 存的是 [in, out] = [1024, 2048]（转置后）。
        // 所以这里统一转成 [1024, 2048] 再测。
        Tensor wN = wNative.t().contiguous();
        Tensor wD = wDequant.t().contiguous();

        Tensor x = torch.ones(new long[]{1, 1024},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));

        double tN = time(() -> torch.mm(x, wN));
        double tD = time(() -> torch.mm(x, wD));
        System.out.printf("%n  mm(x, 原生权重)   %.4f ms%n", tN);
        System.out.printf("  mm(x, 反量化权重) %.4f ms   ← 差 %.2fx%n", tD, tD / tN);

        // ---- 关键实验：把反量化权重在 MPS 上"再拷一遍" ----
        // .clone() 会重新分配一个 MPS buffer（走缓存分配器的"新块"路径）
        Tensor wDClone = wD.clone();
        double tDC = time(() -> torch.mm(x, wDClone));
        System.out.printf("  mm(x, 反量化.clone()) %.4f ms  ← 若变快 ⇒ 是分配方式%n", tDC);

        // ---- 再拷到 CPU 再回来（彻底重分配）----
        Tensor wDCpu = wD.cpu();
        Tensor wDRound = wDCpu.to(dev, torch.kBFloat16());
        double tDR = time(() -> torch.mm(x, wDRound));
        System.out.printf("  mm(x, cpu→mps 重搬)  %.4f ms%n", tDR);

        // ---- 对照：原生权重也走一遍 cpu→mps ----
        Tensor wNCpu = wNative.cpu();
        Tensor wNRound = wNCpu.to(dev, torch.kBFloat16());
        double tNR = time(() -> torch.mm(x, wNRound));
        System.out.printf("  mm(x, 原生 cpu→mps) %.4f ms%n", tNR);

        System.out.println();
        System.out.println("  ★ 若「原生 cpu→mps」也变慢 ⇒ MPS 上 pageable CPU 内存搬上来的权重都慢");
        System.out.println("    ⇒ 根因是 MPS 的 storage mode，与量化本身无关");
        qr.release();
    }

    private static double time(Runnable r) {
        for (int i = 0; i < 20; i++) { r.run(); torch.synchronizeDevice((byte) 0); }
        int iters = 200;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) { r.run(); torch.synchronizeDevice((byte) 0); }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
