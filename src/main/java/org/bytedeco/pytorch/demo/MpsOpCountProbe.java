package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 确认「MPS 每次 op 派发 ~160 µs」这一假说，并找出单步 decode 的 op 数。
 *
 * <p>方法：在 MPS 上跑一个已知 op 数的最小模型，逐层累加时间，
 * 算出每 op 的边际成本。</p>
 *
 * <p>关键对照：
 * <ul>
 *   <li>单 op 同步：~160 µs（实测）；</li>
 *   <li>如果 decode 一共 N 个 op 且总耗时 = N × 160 µs，则假说成立。</li>
 * </ul>
 */
public class MpsOpCountProbe {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions o = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        System.out.println("=== MPS 每 op 边际成本 & 单步 decode 的 op 数 ===");

        // ---- 1. 边际成本：N 个独立 op vs 1 个 op ----
        System.out.println("  --- 边际成本（每步只同步一次，但 op 之间有依赖）---");
        for (int n : new int[]{1, 2, 4, 8, 16, 32, 64}) {
            double ms = timeChain(dev, o, n);
            System.out.printf("    %3d 个串行 mul  %.4f ms  → 每 op %.1f µs%n",
                    n, ms, ms * 1000 / n);
        }

        // ---- 2. 单步 decode 的真实 op 数估算 ----
        System.out.println();
        System.out.println("  --- Qwen3-0.6B 单 token decode 的 op 拆解 ---");
        int L = 28, H = 16, Hkv = 8, D = 128, d = 1024, inter = 3072;
        int perLayer = 0;
        perLayer += 3;   // q/k/v proj
        perLayer += 1;   // qk-norm (2 rmsnorm)
        perLayer += 1;   // q_norm rms
        perLayer += 1;   // k_norm rms
        perLayer += 2;   // rope q,k
        perLayer += 2;   // repeatKv k,v
        perLayer += 1;   // kv copy in-place
        perLayer += 1;   // fused sdpa
        perLayer += 1;   // o_proj
        perLayer += 1;   // input rmsnorm
        perLayer += 3;   // gate/up/down proj
        perLayer += 1;   // silu
        perLayer += 1;   // mul
        perLayer += 1;   // post rmsnorm
        perLayer += 2;   // residual add x2
        System.out.printf("    每层约 %d 个 op  ×  %d 层 = %d 个 op%n", perLayer, L, perLayer * L);
        System.out.printf("    + embed / lm_head / final norm ≈ %d 个 op%n", perLayer * L + 5);
        int totalOps = perLayer * L + 5;
        double opCost = 160.0; // µs
        System.out.printf("    按 160 µs/op → %.1f ms/token  (实测 18 ms/token)%n",
                totalOps * opCost / 1000);

        // ---- 3. 验证：连续批处理能否摊薄这个开销 ----
        System.out.println();
        System.out.println("  --- 批量摊薄验证：M=1 vs M=8 vs M=32 ---");
        for (int M : new int[]{1, 8, 32, 64}) {
            Tensor x = torch.ones(new long[]{M, d}, o);
            Tensor w = torch.ones(new long[]{d, inter}, o);
            for (int i = 0; i < 20; i++) torch.mm(x, w).cpu();
            int iters = 100;
            long t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) torch.mm(x, w).cpu();
            double ms = (System.nanoTime() - t0) / 1e6 / iters;
            double perToken = ms / M;
            System.out.printf("    M=%3d: %.4f ms/step  → 每 token %.4f ms (%.0f tok/s)%n",
                    M, ms, perToken, 1000 / perToken);
            x.close(); w.close();
        }
    }

    /** 跑 n 个串行的 mul，最后同步一次。 */
    private static double timeChain(Device dev, TensorOptions o, int n) {
        Tensor a = torch.ones(new long[]{1, 1024}, o);
        Tensor b = torch.ones(new long[]{1, 1024}, o);
        for (int i = 0; i < 10; i++) chain(a, b, n).cpu();
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) chain(a, b, n).cpu();
        double ms = (System.nanoTime() - t0) / 1e6 / iters;
        a.close(); b.close();
        return ms;
    }

    private static Tensor chain(Tensor a, Tensor b, int n) {
        Tensor t = a;
        for (int i = 0; i < n; i++) t = t.mul(b);
        return t;
    }
}
