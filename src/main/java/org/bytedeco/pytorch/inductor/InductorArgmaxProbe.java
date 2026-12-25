/*
 * ★ 探针 9：argmax 慢在哪 ★
 *
 * 分解 argmax 的 3 步：
 *   a) logits.to(Float)         —— bf16 → float32
 *   b) select + argmax          —— 151936 维归约
 *   c) toLongArray              —— 拷回 CPU（1 个元素）
 *
 * ★ 重点验证：bf16 的 argmax 在 MPS 上是否走 CPU fallback ★
 * 如果是，那就是「把 151936 个元素拷回 CPU 再归约」→ 12ms。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

public final class InductorArgmaxProbe {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.DeviceType.MPS);
        int N = 151936;

        // 造一个 MPS 上的 bf16 logits（模拟真实形状 [1,1,N]）
        Tensor bf = torch.zeros(new long[]{1, 1, N});
        bf = bf.to(torch.ScalarType.BFloat16).to(dev, torch.ScalarType.BFloat16);
        final Tensor bfF = bf;
        Tensor fl = bf.to(torch.ScalarType.Float);
        final Tensor flF = fl;

        System.out.println("=== 变体对比（各 20 次，取平均）===");

        time("A. bf16.argmax() 直接", () -> {
            Tensor r = bfF.argmax();
            return r.item().toLong();
        });

        time("B. bf16.to(Float).argmax()", () -> {
            Tensor r = bfF.to(torch.ScalarType.Float).argmax();
            return r.item().toLong();
        });

        time("C. float32.argmax()", () -> {
            Tensor r = flF.argmax();
            return r.item().toLong();
        });

        time("D. float32.amax() 取值", () -> {
            Tensor r = flF.amax();
            return r.item().toLong();
        });

        time("E. bf16.cpu() 再 argmax（模拟 fallback）", () -> {
            Tensor c = bfF.cpu();
            Tensor r = c.argmax();
            return r.item().toLong();
        });

        time("F. bf16.argmax() 不同步（纯 enqueue）", () -> {
            Tensor r = bfF.argmax();
            return 0L;   // 不同步，测纯 enqueue
        });

        System.out.println("=== 变体 G：直接在 MPS 上做 argmax 后同步 ===");
        time("G. bf16.argmax().item()", () -> {
            Tensor r = bfF.argmax();
            return r.item().toLong();
        });
    }

    interface Op { long run(); }

    private static void time(String name, Op op) {
        // 预热
        for (int i = 0; i < 3; i++) op.run();
        int N = 20;
        long t0 = System.nanoTime();
        for (int i = 0; i < N; i++) op.run();
        double ms = (System.nanoTime() - t0) / 1e6 / N;
        System.out.printf("  %-45s %8.3f ms%n", name, ms);
    }
}
