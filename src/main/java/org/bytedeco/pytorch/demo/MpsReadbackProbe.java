/*
 * MPS 读回路径定位：MPS 上算完之后，.cpu() 再读，还是直接读 data_ptr？
 *
 * 现象：MPS 上 ones[12,12] 读出来 max=5.78e+35（不可能），
 *       说明**读 MPS 内存**这条路径本身坏了，而不是算子坏了。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import static org.bytedeco.pytorch.global.torch.ScalarType;

public final class MpsReadbackProbe {

    static void stats(String tag, float[] v) {
        int nan = 0, inf = 0;
        float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
        for (float x : v) {
            if (Float.isNaN(x)) { nan++; continue; }
            if (Float.isInfinite(x)) { inf++; continue; }
            if (x < mn) mn = x;
            if (x > mx) mx = x;
        }
        System.out.printf("  %-46s nan=%d inf=%d min=%.5g max=%.5g%n", tag, nan, inf, mn, mx);
    }

    static float[] read(Tensor t) {
        return org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(t);
    }

    public static void main(String[] args) {
        Device mps = new Device(org.bytedeco.pytorch.global.torch.DeviceType.MPS);
        Device cpu = new Device(org.bytedeco.pytorch.global.torch.DeviceType.CPU);

        System.out.println("=== 1) MPS ones fp32 ===");
        Tensor a = org.bytedeco.pytorch.global.torch.ones(
                new long[]{4, 4},
                new TensorOptions(mps).dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.Float)));
        System.out.println("  a.device = " + a.device().str().getString());
        stats("直接读 MPS data_ptr", read(a));
        stats(".cpu() 后读", read(a.to(cpu, ScalarType.Float)));
        stats(".to(kCPU).to(kCPU) 后读", read(a.to(cpu, ScalarType.Float)));
        stats(".clone() 后读(MPS)", read(a.clone()));
        stats(".contiguous() 后读(MPS)", read(a.contiguous()));

        System.out.println("=== 2) MPS ones bf16 ===");
        Tensor b = org.bytedeco.pytorch.global.torch.ones(
                new long[]{4, 4},
                new TensorOptions(mps).dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.BFloat16)));
        stats("直接读 MPS bf16 data_ptr", read(b));
        stats(".to(kCPU) 后读 (bf16->fp32)", read(b.to(cpu, ScalarType.Float)));

        System.out.println("=== 3) CPU ones fp32（对照）===");
        Tensor c = org.bytedeco.pytorch.global.torch.ones(
                new long[]{4, 4},
                new TensorOptions(cpu).dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.Float)));
        stats("直接读 CPU data_ptr", read(c));

        System.out.println("=== 4) MPS 上算术 ===");
        Tensor d = a.add(a);
        stats("MPS a+a 直接读", read(d));
        stats("MPS a+a .cpu() 后读", read(d.to(cpu, ScalarType.Float)));

        System.out.println("=== 5) MPS 上 matmul fp32 ===");
        Tensor e = org.bytedeco.pytorch.global.torch.rand(
                new long[]{1, 2, 8, 16},
                new TensorOptions(mps).dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.Float)));
        Tensor f = org.bytedeco.pytorch.global.torch.rand(
                new long[]{1, 2, 16, 8},
                new TensorOptions(mps).dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.Float)));
        Tensor g = org.bytedeco.pytorch.global.torch.matmul(e, f);
        stats("MPS matmul 直接读", read(g));
        stats("MPS matmul .cpu() 后读", read(g.to(cpu, ScalarType.Float)));
    }
}
