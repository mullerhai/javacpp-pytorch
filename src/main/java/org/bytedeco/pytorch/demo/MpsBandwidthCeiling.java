package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 测 MPS 的<b>真实</b> GEMV 带宽上限。
 *
 * <p>目的：算出「在 MPS 上，一个 596M 参数模型单 token 解码到底需要读多少字节、
 * 最快能跑多少 tok/s」，从而判定量化到底有没有意义。</p>
 *
 * <p>关键：要按<b>真实模型的形状</b>测（Qwen3-0.6B: d=1024, hidden=1024,
 * intermediate=3072, 28 层），而不是随便一个大矩阵。</p>
 */
public class MpsBandwidthCeiling {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        System.out.println("=== MPS GEMV 真实带宽上限 ===");

        // ---- 1. 矩阵规模扫描：看带宽随大小如何饱和 ----
        System.out.println("  --- 规模扫描 [1,K]x[K,N] bf16 ---");
        int[][] sizes = {{1024, 1024}, {1024, 3072}, {4096, 4096}, {4096, 11008}, {8192, 8192}};
        for (int[] s : sizes) {
            timeGemm(dev, "bf16", torch.kBFloat16(), s[0], s[1]);
        }

        // ---- 2. Qwen3-0.6B 真实形状的解码负载 ----
        System.out.println("  --- Qwen3-0.6B 真实形状 (d=1024, L=28) ---");
        // 每层：qkv [1024, 1024+256+256], o [1024,1024], mlp gate/up [1024,3072], down [3072,1024]
        // 一层参数 ≈ 1024*1536 + 1024*1024 + 3*1024*3072 ≈ 11.6M
        // 28 层 ≈ 325M + embed 151936*1024*2 ≈ 311M
        int d = 1024, inter = 3072, L = 28;
        long layerParams = (long) d * 1536 + (long) d * d + 3L * d * inter;
        long totalParams = layerParams * L + 151936L * d;
        System.out.printf("  估算总参数: %.1f M (embed 占 %.0f%%)%n",
                totalParams / 1e6, 151936L * d * 100.0 / totalParams);
        System.out.printf("  非 embed 参数: %.1f M  →  bf16 需读 %.2f GB/token%n",
                (totalParams - 151936L * d) / 1e6, (totalParams - 151936L * d) * 2 / 1e9);

        // ---- 3. 实测一层的完整 matmul 链耗时 ----
        System.out.println("  --- 单层 matmul 链实测 ---");
        double layerMs = measureLayer(dev, d, inter);
        System.out.printf("  一层: %.3f ms  × 28 层 = %.1f ms/token%n", layerMs, layerMs * L);

        // ---- 4. 理论上限 ----
        System.out.println("  --- 理论上限推算 (按实测 80 GB/s) ---");
        double bw = 80.6;
        for (String mode : new String[]{"bf16", "int8", "int4"}) {
            double bytesPerParam = mode.equals("bf16") ? 2 : mode.equals("int8") ? 1 : 0.5;
            long nonEmbed = totalParams - 151936L * d;
            // embed 只在 prefill 读一次，decode 每步只读 lm_head 行 → 忽略
            double gb = nonEmbed * bytesPerParam / 1e9;
            System.out.printf("  %-5s: 读 %.3f GB/token  →  %.2f ms/token  →  %.0f tok/s%n",
                    mode, gb, gb / bw * 1000, bw / gb * 1000);
        }
        System.out.println();
        System.out.println("  ★ 若要达到用户目标 int4=220-330 tok/s:");
        System.out.printf("    需要带宽 %.0f GB/s（MPS 实测上限约 80-95 GB/s）→ 差 %.1f 倍%n",
                (totalParams - 151936L * d) * 0.5 / 1e9 / (1.0 / 300) / 1e9 * 1000,
                ((totalParams - 151936L * d) * 0.5 / 1e9 / (1.0 / 300)) / 80.6);
    }

    private static void timeGemm(Device dev, String name,
                                org.bytedeco.pytorch.global.torch.ScalarType dt, int K, int N) {
        Tensor x = torch.ones(new long[]{1, K},
                new TensorOptions(dt).device(new DeviceOptional(dev)));
        Tensor w = torch.ones(new long[]{K, N},
                new TensorOptions(dt).device(new DeviceOptional(dev)));
        for (int i = 0; i < 10; i++) torch.mm(x, w).cpu();
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Tensor o = torch.mm(x, w);
            o.cpu();
        }
        double ms = (System.nanoTime() - t0) / 1e6 / iters;
        long bytes = (long) K * N * org.bytedeco.pytorch.torch.DType.elementSizeBytes(dt);
        System.out.printf("  %-6s [%5dx%5d] %.4f ms → %6.1f GB/s%n",
                name, K, N, ms, bytes / (ms / 1000.0) / 1e9);
        x.close(); w.close();
    }

    /** 测一层 transformer 的 matmul 链（qkv + o + gate + up + down）。 */
    private static double measureLayer(Device dev, int d, int inter) {
        Tensor x = torch.ones(new long[]{1, d},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        Tensor wqkv = torch.ones(new long[]{d, d + 256 + 256},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        Tensor wo = torch.ones(new long[]{d, d},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        Tensor wgu = torch.ones(new long[]{d, 2 * inter},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        Tensor wd = torch.ones(new long[]{inter, d},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));

        Runnable r = () -> {
            Tensor h = torch.mm(x, wqkv);
            torch.mm(h, wo.t()).cpu();
            Tensor g = torch.mm(x, wgu);
            torch.mm(g.t(), wd.t()).cpu();
        };
        for (int i = 0; i < 10; i++) r.run();
        int iters = 50;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) r.run();
        double ms = (System.nanoTime() - t0) / 1e6 / iters;
        x.close(); wqkv.close(); wo.close(); wgu.close(); wd.close();
        return ms;
    }
}
