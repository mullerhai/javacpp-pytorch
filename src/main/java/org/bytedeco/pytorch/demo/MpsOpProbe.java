/*
 * MPS 算子定位：逐个测试可疑算子在 MPS 上的数值正确性（bf16 / fp32）。
 *
 * 可疑点（来自 ModelingAttention.causalMaskOnDevice）：
 *   ones / triu / mul(Scalar) / add(broadcast) / softmax / matmul(bf16)
 *
 * 目标：找出在 MPS 上产生 NaN / inf 的那个算子。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Scalar;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import static org.bytedeco.pytorch.global.torch.ScalarType;

public final class MpsOpProbe {

    static Device dev(String s) {
        return new Device(s.equals("mps")
                ? org.bytedeco.pytorch.global.torch.DeviceType.MPS
                : org.bytedeco.pytorch.global.torch.DeviceType.CPU);
    }

    static void check(String tag, Tensor t) {
        try {
            Tensor f = t.scalar_type() == ScalarType.Float
                    ? t : t.to(ScalarType.Float);
            float[] v = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(f.contiguous());
            int nan = 0, inf = 0;
            float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
            for (float x : v) {
                if (Float.isNaN(x)) { nan++; continue; }
                if (Float.isInfinite(x)) { inf++; continue; }
                if (x < mn) mn = x;
                if (x > mx) mx = x;
            }
            System.out.printf("  %-42s nan=%d inf=%d min=%.4g max=%.4g%n", tag, nan, inf, mn, mx);
        } catch (Throwable e) {
            System.out.println("  " + tag + "  ✗ " + e.getMessage());
        }
    }

    public static void main(String[] args) {
        long T = 12;
        for (String d : new String[]{"cpu", "mps"}) {
            System.out.println("=== device=" + d + " ===");
            Device dev = dev(d);
            for (ScalarType st :
                    new ScalarType[]{
                            ScalarType.BFloat16,
                            ScalarType.Float}) {
                String sfx = st == ScalarType.BFloat16
                        ? "bf16" : "fp32";
                System.out.println("  --- dtype=" + sfx + " ---");
                TensorOptions opts = new TensorOptions(dev);
                opts = opts.dtype(new org.bytedeco.pytorch.ScalarTypeOptional(st));
                try {
                    // 1) ones + triu
                    Tensor onesT = org.bytedeco.pytorch.global.torch.ones(
                            new long[]{T, T}, opts);
                    check("ones[12,12]", onesT);
                    Tensor tri = org.bytedeco.pytorch.global.torch.triu(onesT, 1L);
                    check("triu(ones,1)", tri);

                    // 2) mul by scalar -1e9
                    Tensor mask = tri.mul(new Scalar(-1e9f));
                    check("tri * Scalar(-1e9)", mask);

                    // 3) att + mask (broadcast add)
                    Tensor att = org.bytedeco.pytorch.global.torch.rand(
                            new long[]{1, 4, T, T}, opts);
                    Tensor s = att.add(mask);
                    check("rand[1,4,T,T] + mask", s);

                    // 4) softmax on the masked tensor
                    Tensor sm = org.bytedeco.pytorch.global.torch.softmax(s, -1L);
                    check("softmax(masked, -1)", sm);

                    // 5) bf16 matmul
                    Tensor a = org.bytedeco.pytorch.global.torch.rand(new long[]{1, 4, T, 16}, opts);
                    Tensor b = org.bytedeco.pytorch.global.torch.rand(new long[]{1, 4, 16, T}, opts);
                    check("matmul bf16 [1,4,T,16]x[1,4,16,T]",
                            org.bytedeco.pytorch.global.torch.matmul(a, b));
                } catch (Throwable e) {
                    System.out.println("    ✗ " + e.getMessage());
                }
            }
        }
    }
}
