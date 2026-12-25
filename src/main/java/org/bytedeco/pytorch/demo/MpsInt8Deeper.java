package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * MPS int8 mm 能力深挖。
 *
 * <p>上一轮探测发现 MPS 的 {@code torch.mm} 对 int8 <b>不报错</b>，
 * 但要确认它是真 int8 kernel 还是「偷偷上转 fp32」的慢路径 ——
 * 这决定了量化到底有没有带宽收益。</p>
 *
 * <p>同时对比 fp16 / bf16 在<b>解码形状</b>（[1,K]x[K,N]）下的实际带宽，
 * 因为解码是纯 GEMV，memory-bound。</p>
 */
public class MpsInt8Deeper {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        System.out.println("=== MPS int8 mm 深挖 ===");

        int K = 4096, N = 4096;

        // ---- 1. 各 dtype 在解码形状下的耗时 ----
        System.out.println("  --- 解码形状 GEMV [1,K]x[K,N] 耗时对比 (K=N=4096) ---");
        timeGemm(dev, "bfloat16", torch.kBFloat16(), K, N);
        timeGemm(dev, "float16", torch.kHalf(), K, N);
        timeGemm(dev, "float32", torch.kFloat(), K, N);
        timeGemm(dev, "int8", torch.kChar(), K, N);
        timeGemm(dev, "uint8", torch.kByte(), K, N);

        // ---- 2. int8 mm 的结果是否正确（验证是真 int8 语义还是上转）----
        System.out.println("  --- int8 mm 语义验证 ---");
        Tensor a = torch.full(new long[]{4, 4}, new org.bytedeco.pytorch.Scalar(2),
                new TensorOptions(torch.kChar()).device(new DeviceOptional(dev)));
        Tensor b = torch.full(new long[]{4, 4}, new org.bytedeco.pytorch.Scalar(3),
                new TensorOptions(torch.kChar()).device(new DeviceOptional(dev)));
        Tensor c = torch.mm(a, b);
        System.out.printf("  int8 2x3 = %s (期望 6)%n", c.cpu().toString().replace("\n", " "));
        Tensor f = torch.full(new long[]{4, 4}, new org.bytedeco.pytorch.Scalar(100),
                new TensorOptions(torch.kChar()).device(new DeviceOptional(dev)));
        Tensor g = torch.full(new long[]{4, 4}, new org.bytedeco.pytorch.Scalar(100),
                new TensorOptions(torch.kChar()).device(new DeviceOptional(dev)));
        Tensor h = torch.mm(f, g);
        System.out.printf("  int8 100x100 = %s%n", h.cpu().toString().replace("\n", " "));

        // ---- 3. 反量化路径的真实成本 ----
        System.out.println("  --- 反量化路径成本 (4096x4096) ---");
        dequantCost(dev, 4096, 4096);

        // ---- 4. 权重读取量对比 ----
        System.out.println("  --- 权重读取量对比 (Qwen3-0.6B, 596M 参数) ---");
        long params = 596_000_000L;
        System.out.printf("  bf16 : %.2f GB/token  →  按 52.8 GB/s 需 %.1f ms/token (%.0f tok/s)%n",
                params * 2 / 1e9, params * 2 / 1e9 / 52.8 * 1000, 52.8 / (params * 2 / 1e9) * 1000);
        System.out.printf("  int8 : %.2f GB/token  →  按 52.8 GB/s 需 %.1f ms/token (%.0f tok/s)%n",
                params / 1e9, params / 1e9 / 52.8 * 1000, 52.8 / (params / 1e9) * 1000);
        System.out.printf("  int4 : %.2f GB/token  →  按 52.8 GB/s 需 %.1f ms/token (%.0f tok/s)%n",
                params * 0.5 / 1e9, params * 0.5 / 1e9 / 52.8 * 1000, 52.8 / (params * 0.5 / 1e9) * 1000);
    }

    private static void timeGemm(Device dev, String name,
                                org.bytedeco.pytorch.global.torch.ScalarType dt, int K, int N) {
        try {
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
            System.out.printf("  %-10s %.4f ms  →  %.1f GB/s%n",
                    name, ms, bytes / (ms / 1000.0) / 1e9);
            x.close(); w.close();
        } catch (Throwable t) {
            String m = t.getMessage();
            if (m != null && m.length() > 80) m = m.substring(0, 80);
            System.out.printf("  %-10s ❌ %s%n", name, m);
        }
    }

    private static void dequantCost(Device dev, int rows, int cols) {
        Tensor q = torch.ones(new long[]{rows, cols},
                new TensorOptions(torch.kChar()).device(new DeviceOptional(dev)));
        Tensor s = torch.ones(new long[]{rows, cols / 128},
                new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev)));
        Tensor x = torch.ones(new long[]{1, cols},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));

        Tensor wbf = torch.ones(new long[]{rows, cols},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        for (int i = 0; i < 5; i++) torch.mm(x, wbf.t()).cpu();
        long t0 = System.nanoTime();
        for (int i = 0; i < 20; i++) torch.mm(x, wbf.t()).cpu();
        double pureMs = (System.nanoTime() - t0) / 1e6 / 20;

        long t1 = System.nanoTime();
        for (int i = 0; i < 20; i++) {
            Tensor deq = q.to(torch.kBFloat16())
                    .mul(s.repeat_interleave(128).to(torch.kBFloat16()));
            torch.mm(x, deq.t()).cpu();
        }
        double deqMs = (System.nanoTime() - t1) / 1e6 / 20;

        System.out.printf("  纯 bf16 mm: %.3f ms   dequant+mm: %.3f ms  (开销 %.2fx)%n",
                pureMs, deqMs, deqMs / pureMs);
    }
}
