package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.global.torch.ScalarType;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.nn.Module;

import static org.bytedeco.pytorch.global.torch.kMPS;
import static org.bytedeco.pytorch.global.torch.hasMPS;

/**
 * MPS 可用性权威检测。
 *
 * <p>目的：把「MPS 到底能不能用」这件事从「脚本说找不到」变成可复现的事实。
 * 之前有个误解 —— 脚本报 {@code MPS backend is unavailable} 是因为
 * <b>沙箱环境屏蔽了 Metal API</b>，而不是机器没有 GPU。
 * 这个探针分别打印：</p>
 *
 * <ol>
 *   <li>{@code at::hasMPS()} —— libtorch 自己的判断；</li>
 *   <li>在 MPS 上真的分配一个张量并做一次运算 —— 端到端验证。</li>
 * </ol>
 */
public class MpsCheck {

    public static void main(String[] args) {
        System.out.println("=== MPS 可用性检查 ===");

        System.out.println("at::hasMPS() = " + hasMPS());

        try {
            Device mps = new Device(kMPS());
            System.out.println("MPS Device 对象 = " + mps);

            // 端到端：在 MPS 上分配张量
            Tensor t = org.bytedeco.pytorch.global.torch.zeros(
                    new long[]{4},
                    new TensorOptions()
                            .dtype(new org.bytedeco.pytorch.ScalarTypeOptional(ScalarType.Float))
                            .device(new DeviceOptional(mps)));
            System.out.println("MPS 上分配张量成功, shape = "
                    + java.util.Arrays.toString(t.shape()));

            // 端到端：在 MPS 上跑一次 Linear 前向
            Module lin = new org.bytedeco.pytorch.nn.modules.LinearImpl(8, 4);
            lin.to(mps, false);
            Tensor x = org.bytedeco.pytorch.global.torch.ones(new long[]{2, 8})
                    .to(mps, ScalarType.Float);
            Tensor y = lin.forward(x);
            System.out.println("MPS 前向推理成功, 输出 shape = "
                    + java.util.Arrays.toString(y.shape()));
            System.out.println("结论: MPS 完全可用 ✓");
        } catch (Throwable e) {
            System.out.println("MPS 操作失败: " + e);
            System.out.println("结论: MPS 不可用 ✗（通常是沙箱屏蔽了 Metal API）");
        }
    }
}
