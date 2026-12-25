/*
 * ★ MPS 分配开销假设验证 ★
 *
 * <p><b>已知的观测</b>：</p>
 * <pre>
 *   真实 matmul 带宽:  232~355 GB/s（远高于 153 GB/s 理论值 —— MPS 有缓存）
 *   纯 matmul 模型模拟: 10.73 ms/token
 *   真实 forwardCached: 22.55 ms/token
 *   KV cat 单次:        ~0.30 ms（扣掉 0.16ms 同步）→ 56 次 = 16.8 ms/token
 * </pre>
 *
 * <p>cat 拷的数据量很小（[1,16,30,128] bf16 = 122KB，56 次 = 6.8MB），
 * 按 300 GB/s 算只要 0.02ms —— 但实测 0.30ms，<b>差了 15 倍</b>。</p>
 *
 * <p>所以 cat 的开销<b>不是带宽</b>。剩下的唯一解释是
 * <b>MPS 的 buffer 分配（allocation）</b>：</p>
 * <pre>
 *   torch.cat 每次都要分配一个**新的** MPS buffer
 *   MPS 的 allocator 在 buffer 不足时会向系统申请新内存
 *   这个过程需要同步（等 GPU 队列排空），非常慢
 * </pre>
 *
 * <p>本测试对比三种做法，验证「分配」才是元凶：</p>
 * <ol>
 *   <li><b>A</b>：每次 cat 到新张量（当前实现）</li>
 *   <li><b>B</b>：cat 到<b>预分配的</b> out= 参数（复用 buffer，不分配）</li>
 *   <li><b>C</b>：纯 GPU 计算量对照（同一 buffer 上做 in-place 写）</li>
 * </ol>
 *
 * <p>用法：<code>MpsAllocBench</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

public final class MpsAllocBench {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        // Qwen3-0.6B 的 KV cache 形状
        int H = 16, D = 128;
        int[] pastLens = {8, 32, 128, 512};

        System.out.println("=== MPS 分配开销验证 ===");
        System.out.println();

        for (int pastLen : pastLens) {
            Tensor past = torch.randn(new long[]{1, H, pastLen, D}, bf16);
            Tensor nw = torch.randn(new long[]{1, H, 1, D}, bf16);

            // A: 每次 cat 到新张量（当前实现）
            double aMs = benchAlloc(dev, past, nw, 200);

            // B: cat 到预分配 buffer
            Tensor out = torch.zeros(new long[]{1, H, pastLen + 1, D}, bf16);
            double bMs = benchPrealloc(dev, past, nw, out, 200);

            // C: 纯计算量下限（in-place 写 1 个位置）
            double cMs = benchInplace(dev, past, nw, 200);

            double bytes = (double) H * (pastLen + 1) * D * 2 * 2;   // K + V
            System.out.printf("pastLen=%4d  A(每次新分配)=%7.3f ms  B(预分配复用)=%7.3f ms  C(原地写)=%7.3f ms%n",
                    pastLen, aMs, bMs, cMs);
            System.out.printf("           → 分配开销 = %.3f ms/次    实际带宽需求 = %.1f GB/s%n",
                    aMs - bMs, bytes / (bMs / 1e3) / 1e9);
        }

        System.out.println();
        System.out.println("=== 放大到真实解码（56 次 cat/步）===");
        Tensor past = torch.randn(new long[]{1, H, 128, D}, bf16);
        Tensor nw = torch.randn(new long[]{1, H, 1, D}, bf16);
        double a = benchAlloc(dev, past, nw, 100);
        double b = benchPrealloc(dev, past, nw,
                torch.zeros(new long[]{1, H, 129, D}, bf16), 100);
        System.out.printf("  当前实现 56 次: %.2f ms/token%n", a * 56);
        System.out.printf("  预分配   56 次: %.2f ms/token%n", b * 56);
        System.out.printf("  节省:            %.2f ms/token  ⇒ 约 %.1fx 提速%n",
                (a - b) * 56, a / Math.max(1e-9, b));
    }

    /** A: 每次都分配新张量。 */
    private static double benchAlloc(Device dev, Tensor past, Tensor nw, int iters) {
        for (int i = 0; i < 10; i++) torch.cat(new org.bytedeco.pytorch.TensorVector(past, nw), 2);
        torch.cat(new org.bytedeco.pytorch.TensorVector(past, nw), 2).cpu();
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            torch.cat(new org.bytedeco.pytorch.TensorVector(past, nw), 2).cpu();
        }
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / iters;
    }

    /** B: cat 到预分配的 buffer（out=），不分配新内存。 */
    private static double benchPrealloc(Device dev, Tensor past, Tensor nw,
                                        Tensor out, int iters) {
        for (int i = 0; i < 10; i++) torch.cat_out(out, new org.bytedeco.pytorch.TensorVector(past, nw), 2);
        torch.cat_out(out, new org.bytedeco.pytorch.TensorVector(past, nw), 2).cpu();
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            torch.cat_out(out, new org.bytedeco.pytorch.TensorVector(past, nw), 2).cpu();
        }
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / iters;
    }

    /** C: 原地写 1 个位置（真正的下界）。 */
    private static double benchInplace(Device dev, Tensor past, Tensor nw, int iters) {
        for (int i = 0; i < 10; i++) past.narrow(2, 0, 1).copy_(nw);
        past.narrow(2, 0, 1).copy_(nw).cpu();
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            past.narrow(2, 0, 1).copy_(nw).cpu();
        }
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / iters;
    }
}
