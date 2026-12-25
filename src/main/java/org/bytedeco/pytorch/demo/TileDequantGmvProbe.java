package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * ★ 决定性实验：验证「分块反量化 GEMV」能否真正省下 DRAM 流量 ★
 *
 * <p><b>背景</b>：MPS 没有 fused int8/int4 GEMM（实测 int8 mm 语义都是错的，
 * 而且比 bf16 慢 5 倍）。当前做法是「加载时反量化成 bf16」，
 * 于是每 token 要读 1.5 GB 的 bf16 权重 —— <b>量化的带宽收益完全归零</b>。</p>
 *
 * <p><b>假说</b>：如果保持权重为 int4/int8 存在 DRAM 里，
 * 在 GEMV 时按行分块（tile）反量化成 bf16 到一块
 * <b>能放进 L2 cache</b> 的小缓冲（Apple Silicon L2 有 8~32 MB），
 * 那么 DRAM 流量就从 1.5 GB 降到 0.35 GB（int4），
 * 而 tile 的中间结果命中 cache，不再走 DRAM。</p>
 *
 * <p>这是 llama.cpp / ggml 的做法（GGML 的 matmul 就是这么干的）。</p>
 *
 * <p><b>对照</b>：
 * <ul>
 *   <li>A：bf16 权重直接 mm（现状）</li>
 *   <li>B：int8 权重，一次性反量化成 bf16 再 mm（现状的量化路径）</li>
 *   <li>C：int8 权重，分块反量化 + 分块 mm（假说）</li>
 * </ul>
 */
public class TileDequantGmvProbe {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));
        TensorOptions i8 = new TensorOptions(torch.kChar()).device(new DeviceOptional(dev));

        int K = 1024, N = 4096;
        System.out.println("=== 分块反量化 GEMV 实验 (K=" + K + ", N=" + N + ") ===");

        Tensor x = torch.ones(new long[]{1, K}, bf16);
        Tensor wBf16 = torch.ones(new long[]{K, N}, bf16);
        Tensor wI8 = torch.ones(new long[]{K, N}, i8);
        Tensor scale = torch.ones(new long[]{N}, new TensorOptions(torch.kFloat())
                .device(new DeviceOptional(dev)));

        // ---------- A: bf16 直接 ----------
        double tA = time(() -> torch.mm(x, wBf16));
        System.out.printf("  A  bf16 直接 mm:            %.4f ms%n", tA);

        // ---------- B: 一次性反量化 ----------
        double tB = time(() -> {
            Tensor deq = wI8.to(torch.kBFloat16()).mul(scale.to(torch.kBFloat16()));
            torch.mm(x, deq);
        });
        System.out.printf("  B  一次性反量化 + mm:        %.4f ms%n", tB);

        // ---------- C: 分块反量化 ----------
        for (int tile : new int[]{64, 128, 256, 512, 1024, 4096}) {
            double tC = time(() -> tileDequantMm(x, wI8, scale, tile));
            System.out.printf("  C  分块反量化 tile=%4d:  %.4f ms   %s%n",
                    tile, tC, tC < tA ? "✅ 比 bf16 快" : "");
        }

        System.out.println();
        System.out.println("  --- 验证分块结果与一次性反量化一致 ---");
        Tensor ref = wI8.to(torch.kBFloat16()).mul(scale.to(torch.kBFloat16()));
        Tensor got = tileDequantMm(x, wI8, scale, 256);
        float diff = maxAbsDiff(ref, got);
        System.out.printf("    最大绝对误差 = %.3e  %s%n", diff, diff < 1e-2 ? "✅" : "❌");
    }

    /**
     * 分块反量化 GEMV：沿 N 维切 tile，每块反量化后立刻 matmul。
     * tile 的 bf16 中间结果能留在 cache 里，不走 DRAM。
     */
    private static Tensor tileDequantMm(Tensor x, Tensor wI8, Tensor scale, int tile) {
        int K = (int) wI8.size(0);
        int N = (int) wI8.size(1);
        Tensor out = torch.zeros(new long[]{1, N},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(x.device())));
        for (int n0 = 0; n0 < N; n0 += tile) {
            int n1 = Math.min(N, n0 + tile);
            Tensor wTile = wI8.narrow(1, n0, n1 - n0).to(torch.kBFloat16());
            Tensor sTile = scale.narrow(0, n0, n1 - n0).to(torch.kBFloat16());
            Tensor deq = wTile.mul(sTile);
            Tensor part = torch.mm(x, deq);
            out.narrow(1, n0, n1 - n0).copy_(part);
        }
        return out;
    }

    private static float maxAbsDiff(Tensor a, Tensor b) {
        Tensor d = a.to(torch.kFloat()).sub(b.to(torch.kFloat())).abs();
        return (float) d.max().item().toDouble();
    }

    private static double time(Runnable r) {
        for (int i = 0; i < 20; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
