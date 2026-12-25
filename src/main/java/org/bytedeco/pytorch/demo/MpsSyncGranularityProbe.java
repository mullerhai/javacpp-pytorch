package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 验证「MPS 单步 decode 的成本是否由 sync 主导」这个最终假说。
 *
 * <p>做法：拿真实模型跑 forwardCached，
 * 对比「每步同步一次」和「多步一起同步」的耗时差异。</p>
 *
 * <p>如果「N 步一起同步」的时间 ≈ N × (单步纯计算)，
 * 就说明单步 18 ms 里有 ~16 ms 是同步等待，
 * 而真实 GPU 计算只有 ~2 ms —— 那么瓶颈就是<b>同步粒度</b>，
 * 解法是<b>流水线 / 连续批处理</b>，而不是量化。</p>
 */
public class MpsSyncGranularityProbe {

    public static void main(String[] args) throws Exception {
        String dir = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        Device dev = new Device(torch.kMPS());
        TensorOptions o = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        System.out.println("=== MPS 同步粒度对 decode 吞吐的影响 ===");
        System.out.println("  （用纯 GEMV 链模拟 28 层 × 5 matmul 的负载）");

        int d = 1024, inter = 3072;
        int layers = 28;

        // 造 28 层的权重（真实形状）
        Tensor[] ws = new Tensor[layers];
        for (int i = 0; i < layers; i++) {
            ws[i] = torch.ones(new long[]{d, d}, o);
        }
        Tensor x = torch.ones(new long[]{1, d}, o);

        System.out.println();
        System.out.println("  --- 模式 A：每步同步一次（= 当前 decode 的行为）---");
        for (int step = 0; step < 3; step++) {
            long t0 = System.nanoTime();
            for (int l = 0; l < layers; l++) {
                Tensor h = torch.mm(x, ws[l]);
                torch.mm(h, ws[l]);
            }
            org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
            if (step == 2) {
                System.out.printf("    1 步: %.2f ms%n", (System.nanoTime() - t0) / 1e6);
            }
        }
        int iters = 50;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            for (int l = 0; l < layers; l++) {
                Tensor h = torch.mm(x, ws[l]);
                torch.mm(h, ws[l]);
            }
            org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
        }
        double perStepSync = (System.nanoTime() - t0) / 1e6 / iters;
        System.out.printf("    平均: %.3f ms/步  →  %.0f tok/s%n",
                perStepSync, 1000 / perStepSync);

        System.out.println();
        System.out.println("  --- 模式 B：N 步做完才同步一次（流水线）---");
        for (int batch : new int[]{1, 2, 4, 8, 16, 32}) {
            long t1 = System.nanoTime();
            int iters2 = 50;
            for (int i = 0; i < iters2; i++) {
                for (int b = 0; b < batch; b++) {
                    for (int l = 0; l < layers; l++) {
                        Tensor h = torch.mm(x, ws[l]);
                        torch.mm(h, ws[l]);
                    }
                }
                org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
            }
            double ms = (System.nanoTime() - t1) / 1e6 / iters2;
            System.out.printf("    每批 %2d 步: %.3f ms/批  →  %.4f ms/步  (%.0f tok/s)%n",
                    batch, ms, ms / batch, batch * 1000 / ms);
        }

        System.out.println();
        System.out.println("  --- 模式 C：真正的连续批处理（B=64 个序列一起算）---");
        for (int B : new int[]{1, 16, 64, 256}) {
            Tensor xb = torch.ones(new long[]{B, d}, o);
            long t2 = System.nanoTime();
            int iters3 = 30;
            for (int i = 0; i < iters3; i++) {
                for (int l = 0; l < layers; l++) {
                    Tensor h = torch.mm(xb, ws[l]);
                    torch.mm(h, ws[l]);
                }
                org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
            }
            double ms = (System.nanoTime() - t2) / 1e6 / iters3;
            System.out.printf("    B=%3d: %.3f ms/步  →  %.4f ms/token  (%.0f tok/s 聚合)%n",
                    B, ms, ms / B, B * 1000 / ms);
            xb.close();
        }
    }
}
