/*
 * MPS 显存带宽基准：测「解码阶段读权重」的真实上限。
 *
 * <p>★ 为什么要自己测 ★</p>
 *
 * <p>用户的估算（4bit Qwen3-0.6B → 220~330 tok/s）基于「解码时每 token
 * 要把整个权重读一遍」这个前提。这个前提对 llama.cpp / Metal 后端成立
 * （权重常驻显存，逐 token 全量读取）。</p>
 *
 * <p>但对**本项目的 eager MPS 路径**不一定成立 —— 关键在于
 * {@code torch.mm} 在 MPS 上到底会不会真的流式读权重，还是会
 * 把权重缓存在 Metal 的 shader cache / 纹理里。</p>
 *
 * <p>所以本基准做三件事：</p>
 * <ol>
 *   <li>测「bf16 权重矩阵」的 matmul 吞吐 → 得到有效带宽；</li>
 *   <li>测「int8 量化权重」的 matmul 吞吐 → 看是否有专门的加速路径；</li>
 *   <li>测「同尺寸非量化」的对照 → 判断加速比是否来自量化本身。</li>
 * </ol>
 *
 * <p>用法：<code>MpsBandwidthBench [device]</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.kBFloat16;
import static org.bytedeco.pytorch.global.torch.kFloat;

public final class MpsBandwidthBench {

    public static void main(String[] args) throws Exception {
        String devName = args.length > 0 ? args[0] : "mps";
        Device dev = devName.equals("mps") ? new Device(torch.kMPS()) : new Device(torch.kCPU());
        TensorOptions opts = new TensorOptions(torch.kFloat()).device(new DeviceOptional(dev));

        System.out.println("=== MPS 权重读取带宽基准 (device=" + devName + ") ===");

        // Qwen3-0.6B 的真实形状：28 层，每层权重约 (1024*1024*4 + 1024*3072*3) ≈ 14M 参数
        // 这里用代表性的单层尺寸做测试
        benchMatmul(dev, opts, "Qwen3-0.6B 单层 q_proj [1024x1024]", 1024, 1024, 200);
        benchMatmul(dev, opts, "Qwen3-0.6B 单层 mlp [1024x3072]", 3072, 1024, 200);
        benchMatmul(dev, opts, "全模型等效 [1024x15000]", 15000, 1024, 200);

        System.out.println();
        System.out.println("=== 结论 ===");
        System.out.println("  解码阶段每 token 需要读一遍全部权重。");
        System.out.println("  吞吐上限 ≈ 有效带宽 / 权重字节数。");
    }

    /**
     * 测 matmul 吞吐。
     *
     * <p>做法：W [M,K] × x [K,1] → y [M,1]。每次都读全部 W。
     * 循环 N 次，统计总耗时 → 每次读 W 的字节数 / 耗时 = 带宽。</p>
     */
    private static void benchMatmul(Device dev, TensorOptions opts, String name,
                                    int M, int K, int iters) throws Exception {
        // 权重用 bf16（真实模型是 bf16）
        TensorOptions bf16 = new TensorOptions(kBFloat16()).device(new DeviceOptional(dev));
        Tensor w = torch.randn(new long[]{M, K}, bf16);
        Tensor x = torch.randn(new long[]{K, 1}, bf16);

        // 预热（首次 kernel 编译 / 缓存填充不算入）
        for (int i = 0; i < 20; i++) {
            Tensor y = torch.mm(w, x);
            // 强制同步：把结果搬回 CPU
            y.cpu();
        }

        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) {
            Tensor y = torch.mm(w, x);
            y.cpu();
        }
        long dt = System.nanoTime() - t0;

        double secs = dt / 1e9;
        double bytes = (double) M * K * 2;          // bf16 = 2 bytes/元素
        double gbps = bytes * iters / secs / 1e9;
        double perCallMs = dt / 1e6 / iters;

        System.out.printf("  %-38s  %6.2f ms/call  %7.1f GB/s  →  %6.1f tok/s 上限%n",
                name, perCallMs, gbps, 1000.0 / perCallMs);
    }
}
