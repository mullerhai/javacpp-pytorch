/*
 * 对比「原始 bf16 权重」与「反量化 bf16 权重」在 MPS 上的 matmul 速度。
 *
 * <p>目的：int8 的 forward 是 29 ms vs bf16 18 ms，但评测里差 15 倍。
 * 需要确认是不是<b>权重本身的内存布局</b>导致 MPS 走慢路径。</p>
 *
 * <p>检查点：</p>
 * <ul>
 *   <li>strides 是否与连续张量一致；</li>
 *   <li>storage_offset 是否为 0；</li>
 *   <li>数据指针是否按预期对齐；</li>
 *   <li>matmul 实测带宽。</li>
 * </ul>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.io.File;
import java.util.Map;

public final class DequantLayoutCheck {

    public static void main(String[] args) throws Exception {
        String int8Dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B-int8";
        String bf16Dir = args.length > 1 ? args[1]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        System.out.println("=== 反量化权重的布局检查 ===\n");

        // ---- 反量化一张权重 ----
        File qf = new File(int8Dir, "model.safetensors");
        org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader.Result qr =
                org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader.load(
                        qf, dev, torch.kBFloat16());

        String name = "model.layers.0.self_attn.q_proj.weight";
        Tensor deq = qr.dequantized.get(name);

        // ---- 原始权重 ----
        Map<String, Tensor> orig =
                org.bytedeco.pytorch.data.safetensors.SafeTensors.loadFile(
                        new File(bf16Dir, "model.safetensors"),
                        org.bytedeco.pytorch.data.safetensors.LoadOptions.weightsOnlyLoad());
        Tensor o = orig.get(name).to(dev, torch.kBFloat16());

        System.out.println("[1] 布局对比: " + name);
        dump("  反量化", deq);
        dump("  原始  ", o);
        System.out.println();

        // ---- matmul 速度 ----
        System.out.println("[2] matmul 速度 ([2048,1024] × [1024,1])");
        Tensor x = torch.randn(new long[]{1024, 1}, bf16);
        double tD = benchMatmul(deq, x);
        double tO = benchMatmul(o, x);
        System.out.printf("    反量化: %7.3f ms  %7.1f GB/s%n",
                tD, 2048.0 * 1024 * 2 / (tD / 1e3) / 1e9);
        System.out.printf("    原始  : %7.3f ms  %7.1f GB/s%n",
                tO, 2048.0 * 1024 * 2 / (tO / 1e3) / 1e9);
        System.out.println();

        // ---- lm_head ----
        String lmName = "lm_head.weight";
        Tensor deqLm = qr.dequantized.get(lmName);
        Tensor oLm = orig.get(lmName).to(dev, torch.kBFloat16());
        System.out.println("[3] lm_head 布局");
        dump("  反量化", deqLm);
        dump("  原始  ", oLm);
        Tensor xl = torch.randn(new long[]{1024, 1}, bf16);
        double tlD = benchMatmul(deqLm, xl);
        double tlO = benchMatmul(oLm, xl);
        System.out.printf("    反量化: %7.3f ms  %7.1f GB/s%n",
                tlD, 151936.0 * 1024 * 2 / (tlD / 1e3) / 1e9);
        System.out.printf("    原始  : %7.3f ms  %7.1f GB/s%n",
                tlO, 151936.0 * 1024 * 2 / (tlO / 1e3) / 1e9);
        System.out.println();

        // ---- 是否数值一致 ----
        System.out.println("[4] 数值差异（反量化 vs 原始，应为量化误差量级）");
        Tensor d1 = deq.to(torch.kFloat()).cpu();
        Tensor d2 = o.to(torch.kFloat()).cpu();
        int n = (int) Math.min(d1.numel(), d2.numel());
        org.bytedeco.javacpp.FloatPointer p1 = d1.data_ptr_float();
        org.bytedeco.javacpp.FloatPointer p2 = d2.data_ptr_float();
        double sum = 0, ref = 0;
        for (int i = 0; i < n; i++) {
            double dd = p1.get(i) - p2.get(i);
            sum += dd * dd;
            ref += (double) p2.get(i) * p2.get(i);
        }
        System.out.printf("    相对 RMS = %.5f%n", Math.sqrt(sum / ref));
    }

    private static void dump(String label, Tensor t) {
        String stride;
        try {
            stride = t.strides().toString();
        } catch (Throwable e) {
            stride = "(不可用)";
        }
        System.out.printf("%s shape=%s stride=%s offset=%d contig=%s dtype=%s%n",
                label, java.util.Arrays.toString(t.shape()),
                stride,
                t.storage_offset(), t.is_contiguous(),
                t.scalar_type());
    }

    private static double benchMatmul(Tensor w, Tensor x) {
        for (int i = 0; i < 5; i++) torch.mm(w, x);
        long t0 = System.nanoTime();
        int N = 30;
        for (int i = 0; i < N; i++) torch.mm(w, x);
        return (System.nanoTime() - t0) / 1e6 / N;
    }
}
