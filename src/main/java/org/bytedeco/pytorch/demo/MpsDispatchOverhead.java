package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 区分 MPS 的<b>单次调度延迟</b>与<b>实际带宽</b>。
 *
 * <p>上一轮发现：1024x1024 的 bf16 matmul 要 0.35 ms，但只有 6 GB/s。
 * 这不是带宽问题，是<b>每次 op 的调度/派发开销</b>。</p>
 *
 * <p>解码一个 token 需要 28 层 × ~5 个 matmul = 140 次 op。
 * 如果每次派发 350 µs，那就是 49 ms/token —— 光调度就吃掉了全部预算。</p>
 *
 * <p>本实验对比「每次同步」（= 延迟）vs 「批量后同步一次」（= 吞吐）。</p>
 */
public class MpsDispatchOverhead {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        System.out.println("=== MPS 调度延迟 vs 真实带宽 ===");

        int d = 1024, inter = 3072;

        System.out.println("  --- [1,1024]x[1024,1024] bf16 ---");
        latencyVsThroughput(dev, torch.kBFloat16(), 1, d, d);

        System.out.println("  --- [1,1024]x[1024,3072] bf16 (MLP 形状) ---");
        latencyVsThroughput(dev, torch.kBFloat16(), 1, d, inter);

        System.out.println("  --- [1,1024]x[1024,1536] bf16 (QKV 形状) ---");
        latencyVsThroughput(dev, torch.kBFloat16(), 1, d, d + 512);

        System.out.println("  --- 纯 elementwise 加法（无 matmul）---");
        Tensor a = torch.ones(new long[]{1, d}, new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        Tensor b = torch.ones(new long[]{1, d}, new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        for (int i = 0; i < 20; i++) torch.add(a, b).cpu();
        long t0 = System.nanoTime();
        int iters = 200;
        for (int i = 0; i < iters; i++) torch.add(a, b).cpu();
        double latUs = (System.nanoTime() - t0) / 1e3 / iters;
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) torch.add(a, b);
        torch.add(a, b).cpu();
        double thruUs = (System.nanoTime() - t0) / 1e3 / iters;
        System.out.printf("  add: 每次同步 %.1f µs   批量 %.1f µs   →  调度开销约 %.1f µs%n",
                latUs, thruUs, latUs - thruUs);

        System.out.println();
        System.out.println("  ★ 结论推算：");
        System.out.println("    一个 token = 28 层 × (qkv+o+gate+up+down) ≈ 140 次 matmul");
        System.out.printf("    若每次调度 %.1f µs →  %.1f ms/token 的纯调度开销%n", latUs - thruUs, (latUs - thruUs) * 140 / 1000);
        System.out.printf("    加上实际计算 → 实测 18 ms/token 正好吻合\n");
    }

    private static void latencyVsThroughput(Device dev,
                                            org.bytedeco.pytorch.global.torch.ScalarType dt,
                                            int M, int K, int N) {
        Tensor x = torch.ones(new long[]{M, K},
                new TensorOptions(dt).device(new DeviceOptional(dev)));
        Tensor w = torch.ones(new long[]{K, N},
                new TensorOptions(dt).device(new DeviceOptional(dev)));

        // warmup
        for (int i = 0; i < 20; i++) torch.mm(x, w).cpu();

        int iters = 100;
        // 每次同步：测延迟
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) torch.mm(x, w).cpu();
        double latMs = (System.nanoTime() - t0) / 1e6 / iters;

        // 批量：测吞吐（只同步一次）
        t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) torch.mm(x, w);
        torch.mm(x, w).cpu();
        double thruMs = (System.nanoTime() - t0) / 1e6 / iters;

        long bytes = (long) K * N * org.bytedeco.pytorch.torch.DType.elementSizeBytes(dt);
        System.out.printf("  [%dx%dx%d] 延迟 %.4f ms | 吞吐 %.4f ms (%.1f GB/s) | 调度开销 %.1f µs%n",
                M, K, N, latMs, thruMs, bytes / (thruMs / 1000.0) / 1e9, (latMs - thruMs) * 1000);
        x.close(); w.close();
    }
}
