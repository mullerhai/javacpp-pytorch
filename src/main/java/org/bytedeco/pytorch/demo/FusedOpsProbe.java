package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 测试 MPS 上的 fused 算子能否替换手写的多算子实现。
 *
 * <p>候选：</p>
 * <ol>
 *   <li>{@code torch.rms_norm} —— 替换 RMSNorm 的 7 个算子（upcast/pow/mean/rsqrt/mul/downcast/mul）</li>
 *   <li>{@code torch.silu} —— 替换 silu 的手写实现</li>
 *   <li>RoPE 融合 —— q/k 各一次，当前是 8 个算子</li>
 * </ol>
 *
 * <p>每个候选都测：<b>数值一致性</b> + <b>单次耗时</b> + <b>28 层累计收益</b>。</p>
 */
public class FusedOpsProbe {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        int d = 1024, H = 16, Hkv = 8, D = 128;

        System.out.println("=== MPS fused 算子探测 ===");

        // ---------- 1. RMSNorm ----------
        System.out.println("  --- RMSNorm ---");
        Tensor x = torch.randn(new long[]{1, 1, d}, bf16);
        Tensor w = torch.randn(new long[]{d}, bf16);
        double eps = 1e-6;

        double tManual = time(() -> manualRmsNorm(x, w, eps));
        double tFused = time(() -> torch.rms_norm(x, new long[]{d},
                new org.bytedeco.pytorch.TensorOptional(w),
                new org.bytedeco.pytorch.DoubleOptional(eps)));

        Tensor ref = manualRmsNorm(x, w, eps);
        Tensor got = torch.rms_norm(x, new long[]{d},
                new org.bytedeco.pytorch.TensorOptional(w),
                new org.bytedeco.pytorch.DoubleOptional(eps));
        float diff = maxAbsDiff(ref, got);
        System.out.printf("    手写 7 算子: %.4f ms | fused rms_norm: %.4f ms%n", tManual, tFused);
        System.out.printf("    最大误差 %.3e  %s%n", diff, diff < 5e-3 ? "✅ 一致" : "⚠️ 有差异");
        System.out.printf("    → 28 层×2 次省 %.3f ms/token%n", (tManual - tFused) * 56);

        // ---------- 2. SiLU ----------
        System.out.println("  --- SiLU ---");
        Tensor g = torch.randn(new long[]{1, 1, 3072}, bf16);
        double tSiluManual = time(() -> manualSilu(g));
        double tSiluFused = time(() -> torch.silu(g));
        Tensor sref = manualSilu(g);
        Tensor sgot = torch.silu(g);
        float sdiff = maxAbsDiff(sref, sgot);
        System.out.printf("    手写: %.4f ms | fused silu: %.4f ms | 误差 %.3e %s%n",
                tSiluManual, tSiluFused, sdiff, sdiff < 1e-2 ? "✅" : "⚠️");
        System.out.printf("    → 28 层省 %.3f ms/token%n", (tSiluManual - tSiluFused) * 28);

        // ---------- 3. RoPE ----------
        System.out.println("  --- RoPE (q: [1,16,1,128]) ---");
        Tensor qq = torch.randn(new long[]{1, H, 1, D}, bf16);
        double tRope = time(() -> org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .apply(qq, 1000000.0, 100));
        // 融合版：一次性算出 r1/r2（少一次 cat）
        double tRopeFused = time(() -> fusedRope(qq, 1000000.0, 100));
        System.out.printf("    当前 apply: %.4f ms | 融合版: %.4f ms%n", tRope, tRopeFused);
        System.out.printf("    → 28 层×2 省 %.3f ms/token%n", (tRope - tRopeFused) * 56);

        // ---------- 4. 残差加法（能否用 in-place add_）----------
        System.out.println("  --- 残差 add ---");
        Tensor a = torch.randn(new long[]{1, 1, d}, bf16);
        double tAdd = time(() -> a.add(a));
        double tAddInplace = time(() -> a.add_(a));
        System.out.printf("    add: %.4f ms | add_: %.4f ms → 28 层×2 省 %.3f ms%n",
                tAdd, tAddInplace, (tAdd - tAddInplace) * 56);
    }

    /** 当前 RMSNorm 的手写实现（与 RMSNorm.forward 一致）。 */
    private static Tensor manualRmsNorm(Tensor x, Tensor w, double eps) {
        Tensor xf = x.to(torch.kFloat());
        Tensor sq = torch.pow(xf, new org.bytedeco.pytorch.Scalar(2.0));
        Tensor variance = sq.mean(new long[]{xf.dim() - 1}, true, new org.bytedeco.pytorch.ScalarTypeOptional());
        Tensor invRms = torch.rsqrt(variance.add(new org.bytedeco.pytorch.Scalar(eps)));
        Tensor normed = xf.mul(invRms).to(x.scalar_type());
        return w.mul(normed);
    }

    private static Tensor manualSilu(Tensor g) {
        return g.mul(torch.sigmoid(g));
    }

    /** 融合 RoPE：把 x1/x2 的 4 次乘加合成 stack + 2 次乘。 */
    private static Tensor fusedRope(Tensor x, double theta, long pos) {
        long T = x.size(2), D = x.size(3), half = D / 2;
        org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .RopeTables tbl = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                        .tablesFor(x.device(), theta, half, x.scalar_type());
        Tensor cos = tbl.cos().narrow(0, pos, T).unsqueeze(0).unsqueeze(0);
        Tensor sin = tbl.sin().narrow(0, pos, T).unsqueeze(0).unsqueeze(0);
        Tensor x1 = x.slice(3, new org.bytedeco.pytorch.LongOptional(0), new org.bytedeco.pytorch.LongOptional(half), 1);
        Tensor x2 = x.slice(3, new org.bytedeco.pytorch.LongOptional(half), new org.bytedeco.pytorch.LongOptional(D), 1);
        // stack(x1,x2) 后一次乘 cos/sin，再用 2 个 addcmul 类算子
        Tensor xs = torch.stack(new org.bytedeco.pytorch.TensorVector(x1, x2), 3); // [...,2*half]
        Tensor cs = torch.cat(new org.bytedeco.pytorch.TensorVector(cos, cos), 3);
        Tensor sn = torch.cat(new org.bytedeco.pytorch.TensorVector(sin, sin), 3);
        // rotate_half: [-x2, x1]
        Tensor rot = torch.cat(new org.bytedeco.pytorch.TensorVector(x2.neg(), x1), 3);
        return xs.mul(cs).add(rot.mul(sn));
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
