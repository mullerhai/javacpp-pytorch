package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 对比「原生 bf16 权重」与「反量化 bf16 权重」的 <b>内存布局</b>与 forward 速度。
 *
 * <p>现象：int8 模型的命中率 8/8（数值正确），但解码 1541 ms/tok，
 * 比原生 bf16 慢 100 倍。数值对、速度崩 ⇒ 只能是<b>布局</b>问题。</p>
 *
 * <p>检查项：contiguous / stride / storage_offset / dtype / device /
 * 元素对齐（16B 对齐会不会导致 MPS 走未对齐慢路径）。</p>
 */
public class DequantLayoutCheck2 {

    public static void main(String[] args) throws Exception {
        String bf16Dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";
        String int8Dir = "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";

        Device dev = new Device(torch.kMPS());
        System.out.println("=== 反量化权重的布局检查 ===");

        // ---- 直接跑反量化器，看产出张量的属性 ----
        java.io.File f = new java.io.File(int8Dir + "/model.safetensors");
        org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader.Result qr =
                org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader.load(
                        f, dev, torch.kBFloat16());

        System.out.println("  --- 抽样检查反量化张量 ---");
        int n = 0;
        for (java.util.Map.Entry<String, Tensor> e : qr.dequantized.entrySet()) {
            String name = e.getKey();
            if (!name.contains("layers.0.") || n >= 6) continue;
            Tensor t = e.getValue();
            System.out.printf("  %-46s shape=%s dtype=%s contig=%s stride=%s offset=%d%n",
                    name, java.util.Arrays.toString(t.shape()), t.scalar_type(),
                    t.is_contiguous(), java.util.Arrays.toString(strideOf(t)),
                    t.storage_offset());
            n++;
        }

        // ---- 对比：从 safetensors 直接读的 bf16 权重 ----
        System.out.println("  --- 对照：原生 bf16 张量 ---");
        java.util.Map<String, Tensor> raw =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(
                        new java.io.File(bf16Dir + "/model.safetensors"),
                        org.bytedeco.pytorch.data.safetensors.LoadOptions.weightsOnlyLoad());
        n = 0;
        for (java.util.Map.Entry<String, Tensor> e : raw.entrySet()) {
            String name = e.getKey();
            if (!name.contains("layers.0.") || n >= 6) continue;
            Tensor t = e.getValue();
            System.out.printf("  %-46s shape=%s dtype=%s contig=%s stride=%s offset=%d%n",
                    name, java.util.Arrays.toString(t.shape()), t.scalar_type(),
                    t.is_contiguous(), java.util.Arrays.toString(strideOf(t)),
                    t.storage_offset());
            n++;
        }

        // ---- 速度对比：原生 bf16 matmul vs 反量化 bf16 matmul ----
        System.out.println("  --- 速度对比 (取 layers.0.self_attn.q_proj.weight) ---");
        Tensor wNativeSrc = raw.get("model.layers.0.self_attn.q_proj.weight");
        Tensor dequant = qr.dequantized.get("model.layers.0.self_attn.q_proj.weight");
        if (wNativeSrc != null && dequant != null) {
            Tensor x = torch.ones(new long[]{1, wNativeSrc.size(1)},
                    new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
            Tensor wNative = wNativeSrc.to(dev, torch.kBFloat16());
            Tensor wDequant = dequant.to(dev, torch.kBFloat16());

            System.out.printf("    原生: contig=%s stride=%s%n",
                    wNative.is_contiguous(), java.util.Arrays.toString(strideOf(wNative)));
            System.out.printf("    反量化: contig=%s stride=%s%n",
                    wDequant.is_contiguous(), java.util.Arrays.toString(strideOf(wDequant)));

            double t1 = time(() -> torch.mm(x, wNative));
            double t2 = time(() -> torch.mm(x, wDequant));
            System.out.printf("    mm 原生    %.4f ms%n", t1);
            System.out.printf("    mm 反量化  %.4f ms  ← 差 %.1f 倍%n", t2, t2 / Math.max(t1, 1e-9));

            // 强制 contiguous 之后再测
            Tensor wDequantC = wDequant.contiguous();
            double t3 = time(() -> torch.mm(x, wDequantC));
            System.out.printf("    mm 反量化.contiguous()  %.4f ms%n", t3);
        }

        // ---- 全模型 forward 对比 ----
        System.out.println("  --- 全模型 forward 对比 ---");
        System.out.println("  （见下一步：分别加载 bf16 / int8 模型测 forward）");
        qr.release();
    }

    private static long[] strideOf(Tensor t) {
        long[] sh = t.shape();
        long[] st = new long[sh.length];
        for (int i = 0; i < sh.length; i++) st[i] = t.stride(i);
        return st;
    }

    private static double time(Runnable r) {
        for (int i = 0; i < 20; i++) { r.run(); torch.synchronizeDevice((byte) 0); }
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) { r.run(); torch.synchronizeDevice((byte) 0); }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
