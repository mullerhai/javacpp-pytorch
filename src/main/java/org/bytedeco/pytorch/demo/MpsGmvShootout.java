package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * MPS GEMV 路径大比拼。
 *
 * <p>背景：解码时权重只读一遍，是纯 memory-bound 的 GEMV。
 * 但不同 API 路径（mm / matmul / mv / addmm / linear）在 MPS 上走的
 * Metal kernel 完全不同，带宽差距可能很大。</p>
 *
 * <p>本实验用 Qwen3-0.6B 的<b>真实层形状</b>（d=1024, inter=3072）逐一测试，
 * 找出带宽最高的路径。</p>
 */
public class MpsGmvShootout {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        System.out.println("=== MPS GEMV 路径大比拼 (M=1, bf16) ===");

        int d = 1024, inter = 3072;
        System.out.println("  --- [1,1024] x [1024,1024] (o_proj 形状) ---");
        shootout(dev, d, d);

        System.out.println("  --- [1,1024] x [1024,3072] (MLP 形状) ---");
        shootout(dev, d, inter);

        System.out.println("  --- [1,1024] x [1024,1536] (QKV 形状) ---");
        shootout(dev, d, d + 512);

        System.out.println("  --- [1,3072] x [3072,1024] (down_proj 形状) ---");
        shootout(dev, inter, d);

        System.out.println("  --- [1,1024] x [1024,151936] (lm_head 形状) ---");
        shootout(dev, d, 151936);
    }

    private static void shootout(Device dev, int K, int N) {
        TensorOptions o = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));
        Tensor x = torch.ones(new long[]{1, K}, o);
        Tensor w = torch.ones(new long[]{K, N}, o);
        Tensor wT = w.t().contiguous();
        Tensor bias = torch.zeros(new long[]{N}, o);

        long bytes = (long) K * N * 2;

        bench("mm(x, w)", bytes, () -> torch.mm(x, w));
        bench("matmul(x, w)", bytes, () -> torch.matmul(x, w));
        bench("mm(x, wT.t())", bytes, () -> torch.mm(x, wT.t()));
        bench("mv(w, x[0])", bytes, () -> torch.mv(w, x.select(0, 0)));
        bench("addmm(bias, x, w)", bytes, () -> torch.addmm(bias, x, w));
        bench("x @ w (matmul)", bytes, () -> x.matmul(w));
        // 连续性对比：w 连续 vs 转置后连续
        System.out.println();
    }

    private static void bench(String name, long bytes, java.util.function.Supplier<Tensor> op) {
        try {
            for (int i = 0; i < 20; i++) op.get().cpu();
            int iters = 200;
            long t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) op.get().cpu();
            double ms = (System.nanoTime() - t0) / 1e6 / iters;

            // 异步吞吐（只同步一次）
            t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) op.get();
            op.get().cpu();
            double thruMs = (System.nanoTime() - t0) / 1e6 / iters;

            System.out.printf("    %-18s 同步 %7.4f ms (%6.1f GB/s) | 批量 %7.4f ms (%6.1f GB/s)%n",
                    name, ms, bytes / (ms / 1000.0) / 1e9,
                    thruMs, bytes / (thruMs / 1000.0) / 1e9);
        } catch (Throwable t) {
            String m = t.getMessage();
            if (m != null && m.length() > 60) m = m.substring(0, 60);
            System.out.printf("    %-18s ❌ %s%n", name, m);
        }
    }
}
