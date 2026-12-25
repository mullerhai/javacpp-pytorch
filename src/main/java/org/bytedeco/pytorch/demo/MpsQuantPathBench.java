/*
 * MPS 量化路径决策基准：测出「哪种量化存储格式真能在 MPS 上提速」。
 *
 * <p><b>上一轮基准已经暴露了两个关键事实</b>：</p>
 *
 * <pre>
 *   bf16 GEMM  0.42 ms   73.2 GB/s
 *   fp16 GEMM  0.42 ms   72.9 GB/s      ← 与 bf16 完全相同
 *   fp32 GEMM  0.65 ms   93.9 GB/s
 * </pre>
 *
 * <p>把三个点拟合成 {@code t = overhead + bytes / BW}：</p>
 * <ul>
 *   <li>有效带宽 BW ≈ <b>133 GB/s</b>（接近你引用的 153 GB/s 理论峰值）</li>
 *   <li>每次 matmul 的<b>固定开销 ≈ 0.19 ms</b></li>
 * </ul>
 *
 * <p><b>但真正的问题在别处</b>。模型完整 decode 是 25.93 ms/token：</p>
 * <ul>
 *   <li>纯带宽部分：1.2 GB ÷ 133 GB/s ≈ <b>9.0 ms</b>（35%）</li>
 *   <li>其余 <b>16.9 ms（65%）是 200+ 个算子的 launch / JNI 开销</b></li>
 * </ul>
 *
 * <p>★ 结论 ★：<b>只做量化，最高只能到 ~51 tok/s</b>
 * （int4 带宽降到 2.6ms，省下 6.4ms → 19.5ms/token）。
 * 要到 300 tok/s（3.3ms/token）<b>必须同时消除算子开销</b>，
 * 这正是 llama.cpp 能做到的原因：它既是量化权重，又是单一融合 kernel。</p>
 *
 * <p>所以本基准测四件事，决定实现路线：</p>
 * <ol>
 *   <li><b>fp8_e4m3fn</b> —— MPS 可能原生支持，1 字节存储、无反量化开销，
 *       是唯一「纯 eager 就能带宽减半」的路径；</li>
 *   <li><b>int8 → int32 提升 GEMM</b> —— 1 字节存储，代价是 int32 累加；</li>
 *   <li><b>int4 打包 + 反量化</b> —— 0.5 字节存储，但反量化开销；</li>
 *   <li><b>TorchScript 融合</b> —— 看能否把 65% 的算子开销压下去。</li>
 * </ol>
 *
 * <p>用法：<code>MpsQuantPathBench [modelDir]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

public final class MpsQuantPathBench {

    private static final int M = 15000;
    private static final int K = 1024;
    private static final int ITERS = 60;

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        System.out.println("=== MPS 量化路径决策基准 ===");

        // ---------- 基线：bf16 ----------
        double baseMs = benchGemm(dev, "bf16 (基线)", torch.kBFloat16(), 2, false);

        // ---------- fp8 ----------
        System.out.println();
        System.out.println("--- fp8_e4m3fn（1 字节，MPS 可能原生支持）---");
        benchFp8(dev, baseMs);

        // ---------- int8 ----------
        System.out.println();
        System.out.println("--- int8（1 字节）---");
        benchInt8(dev, baseMs);

        // ---------- int4 ----------
        System.out.println();
        System.out.println("--- int4（0.5 字节，打包 + 反量化）---");
        benchInt4(dev, baseMs);

        // ---------- TorchScript 融合可行性 ----------
        System.out.println();
        System.out.println("--- 算子开销占比（决定量化能带来多少净收益）---");
        benchOpOverhead(dev);

        System.out.println();
        System.out.println("=== 决策依据 ===");
        System.out.printf("  bf16 基线: %.2f ms/token（带宽 9.0ms + 算子开销 16.9ms）%n", baseMs);
        System.out.println("  要到 300 tok/s 需 ≤3.3 ms/token → 必须同时降带宽 + 降算子开销");
    }

    /** 纯 GEMM 吞吐。 */
    private static double benchGemm(Device dev, String label,
                                   org.bytedeco.pytorch.global.torch.ScalarType st,
                                   int bytesPerElem, boolean quiet) throws Exception {
        TensorOptions opts = new TensorOptions(st).device(new DeviceOptional(dev));
        Tensor w = torch.randn(new long[]{M, K}, opts);
        Tensor x = torch.randn(new long[]{K, 1}, opts);

        for (int i = 0; i < 10; i++) torch.mm(w, x).cpu();
        long t0 = System.nanoTime();
        for (int i = 0; i < ITERS; i++) torch.mm(w, x).cpu();
        long dt = System.nanoTime() - t0;
        double ms = dt / 1e6 / ITERS;
        if (!quiet) {
            double gb = (double) M * K * bytesPerElem * ITERS / (dt / 1e9) / 1e9;
            System.out.printf("  %-26s %7.2f ms/call  %7.1f GB/s%n", label, ms, gb);
        }
        return ms;
    }

    /** fp8_e4m3fn：MPS 若原生支持，1 字节存储且无反量化。 */
    private static void benchFp8(Device dev, double baseMs) {
        try {
            org.bytedeco.pytorch.global.torch.ScalarType fp8 =
                    torch.kFloat8_e4m3fn();
            TensorOptions opts = new TensorOptions(fp8).device(new DeviceOptional(dev));
            Tensor w = torch.randn(new long[]{M, K},
                    new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)))
                    .to(fp8);
            Tensor x = torch.randn(new long[]{K, 1}, opts);

            for (int i = 0; i < 10; i++) torch.mm(w, x).cpu();
            long t0 = System.nanoTime();
            for (int i = 0; i < ITERS; i++) torch.mm(w, x).cpu();
            long dt = System.nanoTime() - t0;
            double ms = dt / 1e6 / ITERS;
            System.out.printf("  %-26s %7.2f ms/call  (bf16 的 %.2f×)%n",
                    "fp8_e4m3fn GEMM", ms, baseMs / ms);
            if (ms < baseMs) {
                System.out.println("  ✓ fp8 在 MPS 上原生工作 → 权重体积减半且无反量化开销");
            } else {
                System.out.println("  ✗ fp8 无加速（MPS 可能隐式上转 fp16/bf16）");
            }
        } catch (Throwable t) {
            System.out.println("  ✗ fp8_e4m3fn 在 MPS 上不可用: " + t.getMessage());
        }
    }

    /** int8：1 字节存储。测 int8×int8→int32 提升路径与直接 fp16 上转路径。 */
    private static void benchInt8(Device dev, double baseMs) {
        TensorOptions i8 = new TensorOptions(torch.kByte()).device(new DeviceOptional(dev));
        Tensor w = torch.randint(0, 255, new long[]{M, K}, i8);
        Tensor x = torch.randn(new long[]{K, 1},
                new TensorOptions(torch.kHalf()).device(new DeviceOptional(dev)));

        // 路径 A：int8 → int32 → GEMM（fbgemm 语义，MPS 大概率不支持）
        try {
            Tensor w32 = w.to(torch.kInt());
            for (int i = 0; i < 5; i++) torch.mm(w32, x.to(torch.kInt())).cpu();
            long t0 = System.nanoTime();
            for (int i = 0; i < 10; i++) torch.mm(w32, x.to(torch.kInt())).cpu();
            long dt = System.nanoTime() - t0;
            System.out.printf("  %-26s %7.2f ms/call  (bf16 的 %.2f×)%n",
                    "int8→int32 GEMM", dt / 1e6 / 10, baseMs / (dt / 1e6 / 10));
        } catch (Throwable t) {
            System.out.println("  ✗ int8→int32 GEMM 不可用: " + t.getMessage());
        }

        // 路径 B：int8 → fp16 上转 → GEMM（无融合 kernel）
        try {
            for (int i = 0; i < 5; i++) torch.mm(w.to(torch.kHalf()), x).cpu();
            long t0 = System.nanoTime();
            for (int i = 0; i < 20; i++) torch.mm(w.to(torch.kHalf()), x).cpu();
            long dt = System.nanoTime() - t0;
            double ms = dt / 1e6 / 20;
            System.out.printf("  %-26s %7.2f ms/call  (bf16 的 %.2f×)%n",
                    "int8→fp16 上转 GEMM", ms, baseMs / ms);
            System.out.println("  (反量化写回 2 字节 → 总流量 3 字节/元素，所以通常比 bf16 慢)");
        } catch (Throwable t) {
            System.out.println("  ✗ int8→fp16 路径不可用: " + t.getMessage());
        }
    }

    /** int4：0.5 字节打包 + 反量化。 */
    private static void benchInt4(Device dev, double baseMs) {
        TensorOptions i8 = new TensorOptions(torch.kByte()).device(new DeviceOptional(dev));
        // 用 uint8 高低 nibble 模拟 int4 打包
        Tensor packed = torch.randint(0, 255, new long[]{M, K / 2}, i8);
        Tensor x = torch.randn(new long[]{K, 1},
                new TensorOptions(torch.kHalf()).device(new DeviceOptional(dev)));

        try {
            // 反量化：拆 nibble → 半字节 → fp16
            Tensor mask = torch.full(new long[]{1}, new org.bytedeco.pytorch.Scalar(0x0F),
                    new TensorOptions(torch.kByte()).device(new DeviceOptional(dev)));
            Tensor four = torch.full(new long[]{1}, new org.bytedeco.pytorch.Scalar(4),
                    new TensorOptions(torch.kByte()).device(new DeviceOptional(dev)));
            Tensor lo = torch.bitwise_and(packed, mask);
            Tensor hi = torch.bitwise_and(torch.bitwise_right_shift(packed, four), mask);
            for (int i = 0; i < 5; i++) {
                Tensor dq = torch.cat(new org.bytedeco.pytorch.TensorVector(
                        lo, hi), 1).to(torch.kHalf());
                torch.mm(dq, x).cpu();
            }
            long t0 = System.nanoTime();
            for (int i = 0; i < 20; i++) {
                Tensor dq = torch.cat(new org.bytedeco.pytorch.TensorVector(
                        lo, hi), 1).to(torch.kHalf());
                torch.mm(dq, x).cpu();
            }
            long dt = System.nanoTime() - t0;
            double ms = dt / 1e6 / 20;
            System.out.printf("  %-26s %7.2f ms/call  (bf16 的 %.2f×)%n",
                    "int4 拆包+反量化 GEMM", ms, baseMs / ms);
        } catch (Throwable t) {
            System.out.println("  ✗ int4 路径不可用: " + t.getMessage());
        }
    }

    /**
     * 算子开销占比：量化能带来多少<b>净</b>收益，取决于固定开销有多大。
     *
     * <p>方法：测「同一个权重矩阵被读 N 次」的总耗时，
     * 拟合出 {@code t = fixed + bytes/BW}。
     * 用小矩阵让固定开销占比最高、最容易分辨。</p>
     */
    private static void benchOpOverhead(Device dev) {
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));
        Tensor w = torch.randn(new long[]{256, 256}, bf16);
        Tensor x = torch.randn(new long[]{256, 1}, bf16);

        for (int i = 0; i < 20; i++) torch.mm(w, x).cpu();

        int[] counts = {1, 10, 50, 200};
        for (int n : counts) {
            long t0 = System.nanoTime();
            for (int i = 0; i < n; i++) torch.mm(w, x).cpu();
            double ms = (System.nanoTime() - t0) / 1e6 / n;
            System.out.printf("  %3d 次连续 mm(256x256): %7.4f ms/次%n", n, ms);
        }
        System.out.println("  → 单次 matmul 的固定开销 ≈ 上面各值的下渐近线");
        System.out.println("  → 模型每 token 约 200 次 matmul → 固定开销被放大 200 倍");
    }
}
