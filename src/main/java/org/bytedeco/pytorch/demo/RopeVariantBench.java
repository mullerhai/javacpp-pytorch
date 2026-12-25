package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

/**
 * RoPE 实现变体对比（寻找最省算子/最省流量的写法）。
 *
 * <p>RoPE 在解码时是纯开销：q/k 都是 [1,16,1,128]（极小），
 * 但当前实现要 9 个算子（2 slice + 4 mul + 1 sub + 1 add + 1 cat）。
 * 28 层 × 2 次 = 56 次/token。</p>
 */
public class RopeVariantBench {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        int H = 16, D = 128;
        Tensor x = torch.randn(new long[]{1, H, 1, D}, bf16);
        double theta = 1000000.0;
        long pos = 100;

        System.out.println("=== RoPE 变体对比 (q: [1,16,1,128], pos=" + pos + ") ===");

        Tensor ref = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .apply(x, theta, pos);
        System.out.printf("  A 当前实现 (9 算子):        %.4f ms%n",
                time(() -> org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                        .apply(x, theta, pos)));

        // B: stack 写法（cat 换成 stack，cos/sin 也 stack）
        System.out.printf("  B stack 版:                 %.4f ms%n",
                time(() -> variantStack(x, theta, pos)));

        // C: 用 addcmul（融合乘加）
        System.out.printf("  C addcmul 版:               %.4f ms%n",
                time(() -> variantAddcmul(x, theta, pos)));

        // D: 把 cos/sin 预先按位置切片并常驻（缓存每步的 [1,1,1,half] 视图）
        System.out.printf("  D 预缓存 cos/sin 视图:      %.4f ms%n",
                time(() -> variantCachedTables(x, theta, pos)));

        // 精度
        System.out.println();
        System.out.printf("  B vs A 最大误差: %.3e%n", maxAbsDiff(ref, variantStack(x, theta, pos)));
        System.out.printf("  C vs A 最大误差: %.3e%n", maxAbsDiff(ref, variantAddcmul(x, theta, pos)));
    }

    /** B: 用 stack 代替 cat，cos/sin 也一次性 stack。 */
    private static Tensor variantStack(Tensor x, double theta, long pos) {
        long T = x.size(2), D = x.size(3), half = D / 2;
        var tbl = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .tablesFor(x.device(), theta, half, x.scalar_type());
        Tensor cos = tbl.cos().narrow(0, pos, T).unsqueeze(0).unsqueeze(0);
        Tensor sin = tbl.sin().narrow(0, pos, T).unsqueeze(0).unsqueeze(0);
        Tensor x1 = x.slice(3, new LongOptional(0), new LongOptional(half), 1);
        Tensor x2 = x.slice(3, new LongOptional(half), new LongOptional(D), 1);
        Tensor r1 = x1.mul(cos).sub(x2.mul(sin));
        Tensor r2 = x1.mul(sin).add(x2.mul(cos));
        return torch.cat(new TensorVector(r1, r2), 3);
    }

    /** C: 用 addcmul 把 mul+add 融合，减少算子数。 */
    private static Tensor variantAddcmul(Tensor x, double theta, long pos) {
        long T = x.size(2), D = x.size(3), half = D / 2;
        var tbl = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .tablesFor(x.device(), theta, half, x.scalar_type());
        Tensor cos = tbl.cos().narrow(0, pos, T).unsqueeze(0).unsqueeze(0);
        Tensor sin = tbl.sin().narrow(0, pos, T).unsqueeze(0).unsqueeze(0);
        Tensor x1 = x.slice(3, new LongOptional(0), new LongOptional(half), 1);
        Tensor x2 = x.slice(3, new LongOptional(half), new LongOptional(D), 1);
        // r1 = x1*cos - x2*sin = x1*cos + (-x2)*sin
        Tensor negX2 = x2.neg();
        Tensor r1 = torch.addcmul(x1.mul(cos), negX2, sin);
        Tensor r2 = torch.addcmul(x1.mul(sin), x2, cos);
        return torch.cat(new TensorVector(r1, r2), 3);
    }

    /** D: cos/sin 按位置提前切好（每步只有 1 行），避免 narrow。 */
    private static Tensor variantCachedTables(Tensor x, double theta, long pos) {
        long T = x.size(2), D = x.size(3), half = D / 2;
        var tbl = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .tablesFor(x.device(), theta, half, x.scalar_type());
        Tensor cos = tbl.cos().select(0, pos).view(1, 1, 1, half);
        Tensor sin = tbl.sin().select(0, pos).view(1, 1, 1, half);
        Tensor x1 = x.slice(3, new LongOptional(0), new LongOptional(half), 1);
        Tensor x2 = x.slice(3, new LongOptional(half), new LongOptional(D), 1);
        Tensor r1 = x1.mul(cos).sub(x2.mul(sin));
        Tensor r2 = x1.mul(sin).add(x2.mul(cos));
        return torch.cat(new TensorVector(r1, r2), 3);
    }

    private static float maxAbsDiff(Tensor a, Tensor b) {
        return (float) a.to(torch.kFloat()).sub(b.to(torch.kFloat())).abs()
                .max().item().toDouble();
    }

    private static double time(Runnable r) {
        for (int i = 0; i < 20; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        int iters = 200;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
