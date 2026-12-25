package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 验证 fused rms_norm 与手写实现的<b>数值精度</b>。
 *
 * <p>关键问题：手写版在 fp32 里算 RMS 再转回 bf16，
 * fused 版可能直接在 bf16 里算 —— 这会带来精度差异。</p>
 *
 * <p>判定标准：与 fp64 参考解的相对误差。
 * bf16 只有 8 位尾数，相对误差 ~0.4%（3.9e-3）属于正常量化噪声。</p>
 */
public class RmsNormPrecision {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        System.out.println("=== RMSNorm 精度验证（对比 fp64 参考解）===");

        int d = 1024;
        for (int seed = 0; seed < 3; seed++) {
            Tensor x = torch.randn(new long[]{1, 1, d}, bf16);
            Tensor w = torch.randn(new long[]{d}, bf16);
            double eps = 1e-6;

            // fp64 参考解（CPU 上算，最精确）
            Tensor ref64 = refFp64(x, w, eps);

            Tensor manual = manualRmsNorm(x, w, eps);
            Tensor fused = torch.rms_norm(x, new long[]{d},
                    new org.bytedeco.pytorch.TensorOptional(w),
                    new org.bytedeco.pytorch.DoubleOptional(eps));

            double eManual = relErr(ref64, manual);
            double eFused = relErr(ref64, fused);
            System.out.printf("  run%d: 手写 rel.err = %.3e | fused rel.err = %.3e  %s%n",
                    seed, eManual, eFused,
                    eFused <= eManual * 1.5 ? "✅ fused 不劣" : "⚠️ fused 精度下降");
        }

        // 检查 fused 是否在 fp32 内部计算
        System.out.println();
        System.out.println("  --- 检查 fused 的中间精度 ---");
        Tensor x = torch.randn(new long[]{1, 1, d}, bf16);
        Tensor w = torch.randn(new long[]{d}, bf16);
        Tensor fused = torch.rms_norm(x, new long[]{d},
                new org.bytedeco.pytorch.TensorOptional(w),
                new org.bytedeco.pytorch.DoubleOptional(1e-6));
        System.out.println("    fused 输出 dtype = " + fused.scalar_type());
        Tensor manual = manualRmsNorm(x, w, 1e-6);
        System.out.println("    手写 输出 dtype = " + manual.scalar_type());
    }

    /** fp64 参考解：CPU 上用 double 精度算。 */
    private static Tensor refFp64(Tensor x, Tensor w, double eps) {
        Tensor xd = x.cpu().to(torch.kDouble());
        Tensor wd = w.cpu().to(torch.kDouble());
        Tensor sq = xd.mul(xd);
        Tensor var = sq.mean(new long[]{xd.dim() - 1}, true,
                new org.bytedeco.pytorch.ScalarTypeOptional());
        Tensor out = xd.mul(torch.rsqrt(var.add(new org.bytedeco.pytorch.Scalar(eps))));
        return out.mul(wd);
    }

    private static Tensor manualRmsNorm(Tensor x, Tensor w, double eps) {
        Tensor xf = x.to(torch.kFloat());
        Tensor sq = torch.pow(xf, new org.bytedeco.pytorch.Scalar(2.0));
        Tensor variance = sq.mean(new long[]{xf.dim() - 1}, true,
                new org.bytedeco.pytorch.ScalarTypeOptional());
        Tensor invRms = torch.rsqrt(variance.add(new org.bytedeco.pytorch.Scalar(eps)));
        Tensor normed = xf.mul(invRms).to(x.scalar_type());
        return w.mul(normed);
    }

    /** 相对 RMS 误差。 */
    private static double relErr(Tensor ref, Tensor got) {
        Tensor r = ref.cpu().to(torch.kDouble()).reshape(new long[]{-1});
        Tensor g = got.cpu().to(torch.kDouble()).reshape(new long[]{-1});
        Tensor diff = r.sub(g);
        double num = rms(diff);
        double den = rms(r);
        return num / Math.max(den, 1e-12);
    }

    private static double rms(Tensor t) {
        return Math.sqrt(t.mul(t).mean(new long[]{0}, false,
                new org.bytedeco.pytorch.ScalarTypeOptional()).item().toDouble());
    }
}
