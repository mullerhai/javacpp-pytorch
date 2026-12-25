package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 探测 MPS 能否原生跑 int8 / int4 / fp8 的 matmul。
 *
 * <p>这是决定「量化到底能不能提速」的关键实验：
 * 如果 MPS 没有 fused int8 GEMM，那反量化到 bf16 再算，
 * 读取量还是 1.5GB/token，量化就<b>没有任何带宽收益</b>。</p>
 *
 * <p>同时测出 MPS 的实际 GEMV 带宽，用来反推理论上限 tok/s。</p>
 */
public class MpsQuantMatmulProbe {

    public static void main(String[] args) throws Exception {
        System.out.println("=== MPS 量化 matmul 能力探测 ===");
        Device dev = new Device(torch.kMPS());
        System.out.println("  device = " + dev);

        int n = 1024;

        // ---------- 1. 各 dtype 的 mm 支持情况 ----------
        System.out.println("  --- dtype mm 支持探测 ---");
        probeDtype(dev, "bfloat16", torch.kBFloat16(), n);
        probeDtype(dev, "float16", torch.kHalf(), n);
        probeDtype(dev, "int8", torch.kChar(), n);
        probeDtype(dev, "uint8", torch.kByte(), n);
        probeDtype(dev, "float8_e4m3fn", torch.kFloat8_e4m3fn(), n);
        probeDtype(dev, "uint4x2", torch.kQUInt4x2(), n);

        // ---------- 2. GEMV 带宽（解码的真实负载形状）----------
        System.out.println("  --- GEMV 带宽（解码形状 [1,K]x[K,N]）---");
        gemvBandwidth(dev, torch.kBFloat16(), 1024, 4096);
        gemvBandwidth(dev, torch.kFloat(), 1024, 4096);
        gemvBandwidth(dev, torch.kHalf(), 1024, 4096);

        // ---------- 3. 反量化开销（量化路径每层都要做）----------
        System.out.println("  --- 反量化开销（int8→bf16，4096x4096）---");
        dequantCost(dev, 4096, 4096);
    }

    private static void probeDtype(Device dev, String name,
                                   org.bytedeco.pytorch.global.torch.ScalarType dt, int n) {
        try {
            Tensor a = torch.zeros(new long[]{n, n},
                    new TensorOptions(dt).device(new DeviceOptional(dev)));
            Tensor b = torch.zeros(new long[]{n, n},
                    new TensorOptions(dt).device(new DeviceOptional(dev)));
            Tensor c = torch.mm(a, b);
            c.cpu();  // 强制同步
            System.out.printf("  %-16s mm: ✅ 支持 (dtype=%s)%n", name, c.scalar_type());
            c.close(); a.close(); b.close();
        } catch (Throwable t) {
            String m = t.getMessage();
            if (m != null && m.length() > 90) m = m.substring(0, 90);
            System.out.printf("  %-16s mm: ❌ 不支持 (%s)%n", name, m);
        }
    }

    /**
     * 测 GEMV 的有效带宽（GB/s）。
     * 解码时每 token 要读一遍全部权重，权重大小 / 耗时 = 有效带宽。
     */
    private static void gemvBandwidth(Device dev,
                                      org.bytedeco.pytorch.global.torch.ScalarType dt,
                                      int k, int n) {
        Tensor x = torch.ones(new long[]{1, k},
                new TensorOptions(dt).device(new DeviceOptional(dev)));
        Tensor w = torch.ones(new long[]{k, n},
                new TensorOptions(dt).device(new DeviceOptional(dev)));
        // warmup
        for (int i = 0; i < 10; i++) torch.mm(x, w).cpu();
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Tensor c = torch.mm(x, w);
            c.cpu();
        }
        double ms = (System.nanoTime() - t0) / 1e6 / iters;
        long bytes = (long) k * n * elementSize(dt);
        double gbs = bytes / (ms / 1000.0) / 1e9;
        System.out.printf("  %-10s GEMV [%dx%d]: %.4f ms  →  %.1f GB/s%n",
                dt.toString(), k, n, ms, gbs);
        x.close(); w.close();
    }

    /**
     * 测「反量化 + matmul」的组合成本，对比纯 matmul。
     * 这就是量化权重在无 fused kernel 时的真实代价。
     */
    private static void dequantCost(Device dev, int rows, int cols) {
        // 模拟：int8 权重 + fp32 scale → bf16
        Tensor q = torch.ones(new long[]{rows, cols},
                new TensorOptions(torch.kChar()).device(new DeviceOptional(dev)));
        Tensor s = torch.ones(new long[]{rows, cols / 128},
                new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev)));
        Tensor x = torch.ones(new long[]{1, cols},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));

        // 纯 bf16 matmul 基线
        Tensor wbf = torch.ones(new long[]{rows, cols},
                new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev)));
        for (int i = 0; i < 5; i++) torch.mm(x, wbf.t()).cpu();
        long t0 = System.nanoTime();
        for (int i = 0; i < 20; i++) torch.mm(x, wbf.t()).cpu();
        double pureMs = (System.nanoTime() - t0) / 1e6 / 20;

        // dequant 路径
        long t1 = System.nanoTime();
        for (int i = 0; i < 20; i++) {
            Tensor deq = q.to(torch.kBFloat16()).mul(s.repeat_interleave(128).to(torch.kBFloat16()));
            torch.mm(x, deq.t()).cpu();
        }
        double deqMs = (System.nanoTime() - t1) / 1e6 / 20;

        System.out.printf("  纯 bf16 mm: %.3f ms   dequant+mm: %.3f ms   (开销 %.1fx)%n",
                pureMs, deqMs, deqMs / pureMs);
    }

    private static int elementSize(org.bytedeco.pytorch.global.torch.ScalarType dt) {
        return org.bytedeco.pytorch.torch.DType.elementSizeBytes(dt);
    }
}
