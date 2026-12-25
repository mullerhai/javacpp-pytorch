/*
 * MPS 可用性探针：确认 libtorch 在本机真的能用 MPS（不只是符号存在）。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;

import static org.bytedeco.pytorch.global.torch.DeviceType;

public final class MpsProbe {
    public static void main(String[] args) {
        System.out.println("=== MPS 可用性 ===");
        try {
            System.out.println("  torch::mps::is_available() = "
                    + org.bytedeco.pytorch.global.torch.is_available());
        } catch (Throwable t) {
            System.out.println("  torch::mps::is_available() 抛错: " + t);
        }
        try {
            Device mps = new Device(DeviceType.MPS);
            System.out.println("  Device(MPS) = " + mps.str().getString()
                    + "  is_mps=" + mps.is_mps());
            Tensor a = org.bytedeco.pytorch.global.torch.ones(
                    new long[]{4, 4}, new org.bytedeco.pytorch.TensorOptions(mps));
            Tensor b = a.matmul(a);
            double sum = b.sum().item().toDouble();
            System.out.println("  MPS 矩阵乘 ✓ 结果 device = "
                    + b.device().str().getString()
                    + "  求和 = " + sum);
        } catch (Throwable t) {
            System.out.println("  MPS 张量运算失败: " + t);
            Throwable c = t;
            while (c.getCause() != null) c = c.getCause();
            System.out.println("  根因: " + c);
        }
    }
}
