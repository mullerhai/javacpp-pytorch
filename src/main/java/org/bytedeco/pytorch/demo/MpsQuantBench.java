/*
 * MPS 量化可行性基准：bf16 / fp16 / int8 / int4 的 GEMM 吞吐对比。
 *
 * <p><b>为什么必须先做这个实验</b></p>
 *
 * <p>用户期望 int4 量化后 Qwen3-0.6B 能到 220~330 tok/s。剖析已证明
 * 「69% 的时间花在读权重上」，所以量化<b>确实</b>是正确方向。但能不能
 * 达到 4× 提速，取决于 MPS 上有没有<b>融合的反量化 GEMM</b>。</p>
 *
 * <p>PyTorch MPS 的已知现状：</p>
 * <ul>
 *   <li><b>bf16</b>：MPS 早期版本没有原生 bf16，会<b>隐式转成 fp32</b>
 *       再算 —— 权重在显存里是 2 字节，计算时被当成 4 字节，带宽白丢 2×。</li>
 *   <li><b>fp16</b>：MPS 有原生支持，Metal shader 直接吃 fp16。</li>
 *   <li><b>int8</b>：{@code torch._int_mm} 是 fbgemm 算子，
 *       <b>CPU / CUDA 才有</b>，MPS 上会抛 NotImplementedError。</li>
 * </ul>
 *
 * <p>所以本基准测四件事：</p>
 * <ol>
 *   <li>bf16 GEMM 吞吐（MPS 是否在偷偷转 fp32）；</li>
 *   <li>fp16 GEMM 吞吐（原生支持时的真实上限）；</li>
 *   <li>int8 GEMM 是否可用（运行时探测，不依赖 JavaCPP 绑定）；</li>
 *   <li>int8 → fp16 反量化再 GEMM 的端到端吞吐
 *       （即「无融合 kernel」的量化方案能拿到多少）。</li>
 * </ol>
 *
 * <p>用法：<code>MpsQuantBench</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

public final class MpsQuantBench {

    // Qwen3-0.6B 的等效权重形状：总参数 ~0.6B，hidden=1024
    private static final int M = 15000;   // 输出维合计
    private static final int K = 1024;    // 输入维
    private static final int ITERS = 100;

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        System.out.println("=== MPS 量化可行性基准 ===");
        System.out.printf("  等效权重矩阵: [%d x %d]%n", M, K);

        // ---- bf16 ----
        benchGemm(dev, "bf16 (模型当前 dtype)", torch.kBFloat16(), 2);

        // ---- fp16 ----
        benchGemm(dev, "fp16 (MPS 原生支持)", torch.kHalf(), 2);

        // ---- fp32 ----
        benchGemm(dev, "fp32 (对照)", torch.kFloat(), 4);

        // ---- int8 原生 GEMM ----
        System.out.println();
        System.out.println("--- int8 原生 GEMM 支持性 ---");
        probeInt8Gemm(dev);

        // ---- int8 → fp16 反量化再 GEMM（无融合 kernel 的端到端）----
        System.out.println();
        System.out.println("--- int8 存储 + 反量化 + GEMM（无融合 kernel）---");
        benchDequantGemm(dev);

        // ---- 理论上限 ----
        System.out.println();
        System.out.println("=== 理论上限（按 153 GB/s 统一内存带宽）===");
        double bw = 153e9;
        double[] bytes = {1.40e9, 0.70e9, 0.35e9};
        String[] names = {"bf16 (2 B/元素)", "int8 (1 B/元素)", "int4 (0.5 B/元素)"};
        for (int i = 0; i < bytes.length; i++) {
            System.out.printf("  %-20s 权重 %.2f GB → 理论 %6.0f tok/s%n",
                    names[i], bytes[i] / 1e9, bw / bytes[i]);
        }
    }

    /** 测 GEMM 吞吐（矩阵 × 向量，模拟解码阶段）。 */
    private static void benchGemm(Device dev, String label,
                                 org.bytedeco.pytorch.global.torch.ScalarType st,
                                 int bytesPerElem) throws Exception {
        TensorOptions opts = new TensorOptions(st).device(new DeviceOptional(dev));
        Tensor w = torch.randn(new long[]{M, K}, opts);
        Tensor x = torch.randn(new long[]{K, 1}, opts);

        for (int i = 0; i < 15; i++) torch.mm(w, x).cpu();

        long t0 = System.nanoTime();
        for (int i = 0; i < ITERS; i++) torch.mm(w, x).cpu();
        long dt = System.nanoTime() - t0;

        double ms = dt / 1e6 / ITERS;
        double gb = (double) M * K * bytesPerElem * ITERS / (dt / 1e9) / 1e9;
        System.out.printf("  %-26s %7.2f ms/call  %7.1f GB/s  → %6.0f tok/s 上限%n",
                label, ms, gb, 1000.0 / ms);
    }

    /** 运行时探测 MPS 是否支持 int8 GEMM。 */
    private static void probeInt8Gemm(Device dev) {
        try {
            TensorOptions i8 = new TensorOptions(torch.kByte()).device(new DeviceOptional(dev));
            Tensor a = torch.randint(0, 127, new long[]{K, 16}, i8);
            Tensor b = torch.randint(0, 127, new long[]{16, M}, i8);
            // int8 × int8 → int32 是 fbgemm 的 _int_mm 语义
            Tensor c = torch.mm(a.to(torch.kInt()), b.to(torch.kInt()));
            c.cpu();
            System.out.println("  ✓ int8 GEMM（经 int32 提升）可用");
        } catch (Throwable t) {
            System.out.println("  ✗ int8 GEMM 不可用: " + t.getMessage());
            System.out.println("    → MPS 没有原生 int8 GEMM，量化必须自己写反量化+矩阵乘");
        }
        // 再试 quantize_per_tensor + dequantize 的原生路径
        try {
            Tensor f = torch.randn(new long[]{256, 256});
            Tensor dq = torch.fake_quantize_per_tensor_affine(f, 0.02, 0, -128, 127);
            dq.cpu();
            System.out.println("  ✓ fake_quantize_per_tensor_affine 可用（可做权重伪量化）");
        } catch (Throwable t) {
            System.out.println("  ✗ fake_quantize_per_tensor_affine 不可用: " + t.getMessage());
        }
    }

    /**
     * int8 权重 → 反量化成 fp16 → GEMM 的端到端吞吐。
     *
     * <p>这是「没有融合 kernel」时量化方案的真实速度。
     * 反量化要读 1 字节写 2 字节，GEMM 再读 2 字节 —— 总流量 5 字节/元素，
     * <b>比 bf16 的 2 字节/元素还差</b>。这就是为什么量化必须配融合 kernel。</p>
     */
    private static void benchDequantGemm(Device dev) throws Exception {
        TensorOptions i8 = new TensorOptions(torch.kByte()).device(new DeviceOptional(dev));
        TensorOptions f16 = new TensorOptions(torch.kHalf()).device(new DeviceOptional(dev));
        Tensor w = torch.randint(0, 255, new long[]{M, K}, i8);
        Tensor x = torch.randn(new long[]{K, 1}, f16);
        Tensor scale = torch.ones(new long[]{1}, f16);

        for (int i = 0; i < 15; i++) {
            Tensor dq = w.to(torch.kHalf()).mul(scale);
            torch.mm(dq, x).cpu();
        }
        long t0 = System.nanoTime();
        for (int i = 0; i < ITERS; i++) {
            Tensor dq = w.to(torch.kHalf()).mul(scale);
            torch.mm(dq, x).cpu();
        }
        long dt = System.nanoTime() - t0;
        double ms = dt / 1e6 / ITERS;
        System.out.printf("  %-26s %7.2f ms/call  → %6.0f tok/s%n",
                "int8→fp16 反量化+GEMM", ms, 1000.0 / ms);
        System.out.println("  (对比 bf16 纯 GEMM 的 ms/call —— 若更大，说明无融合 kernel 的量化反而更慢)");
    }
}
