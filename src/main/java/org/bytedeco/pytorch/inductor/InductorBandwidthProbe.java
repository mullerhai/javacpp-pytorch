/*
 * ★ 探针 11：验证「AOTI decode 是否受显存带宽限制」★
 *
 * 假设：
 *   Qwen3-0.6B 的 bf16 权重 ≈ 1.43 GB（实测 constants blob = 1433.6 MB）
 *   decode 每步要把**全部权重读一遍**（GEMM 是 compute-bound？不，是 bandwidth-bound）
 *   → 显存带宽 110 GB/s（M6 统一内存）→ 1.43GB / 110GB/s ≈ 13 ms
 *   → 与实测 GPU 时间 12~17 ms 高度吻合 ✓
 *
 * 验证方法：
 *   1. 测 MPS 的实际带宽（大张量 copy）
 *   2. 算「每步读了多少字节」
 *   3. 对比理论下限
 *
 * ★ 如果验证成立 ★
 *   → AOTI 图已经没有优化空间了，**它已经达到带宽上限**
 *   → 要更快只能**减少要读的字节数** = 量化（int8 → 0.72GB，int4 → 0.36GB）
 *   → 这才是通往 124+ tok/s 的唯一路
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Files;
import java.nio.file.Path;

public final class InductorBandwidthProbe {

    public static void main(String[] args) throws Exception {
        Path blob = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.constants.bin");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");

        long blobBytes = Files.size(blob);
        System.out.printf("constants blob = %.1f MB%n", blobBytes / 1e6);

        // ---- 1. 测 MPS 显存带宽 ----
        Device dev = new Device(torch.DeviceType.MPS);
        long nElem = 64L * 1024 * 1024;          // 64M 个 float = 256MB
        Tensor a = torch.zeros(new long[]{nElem});
        Tensor b = torch.zeros(new long[]{nElem});
        a = a.to(dev, torch.ScalarType.Float);
        b = b.to(dev, torch.ScalarType.Float);
        // 预热
        for (int i = 0; i < 3; i++) {
            b.copy_(a);
        }
        b.sum().item();      // ★ 强制同步 ★
        // 计时（copy 是纯带宽操作：读 a + 写 b = 2×256MB）
        int reps = 10;
        long t0 = System.nanoTime();
        for (int i = 0; i < reps; i++) {
            b.copy_(a);
        }
        b.sum().item();      // ★ 强制同步 ★
        double ms = (System.nanoTime() - t0) / 1e6 / reps;
        double gb = (nElem * 4.0 * 2) / 1e9;
        double bw = gb / (ms / 1000.0);
        System.out.printf("MPS 拷贝带宽: %.2f GB/s  (%.1f GB, %.2f ms)%n", bw, gb, ms);

        // ---- 2. 理论下限 ----
        System.out.println("=== 每步理论下限（假设权重全读一遍）===");
        for (long weightBytes : new long[]{blobBytes, blobBytes / 2, blobBytes / 4}) {
            double lowerMs = (weightBytes / 1e9) / bw * 1000.0;
            System.out.printf("  权重 %6.0f MB → 下限 %5.2f ms → 上限 %6.1f tok/s%n",
                    weightBytes / 1e6, lowerMs, 1000.0 / lowerMs);
        }
        System.out.printf("  实测 GPU 时间 ≈ 13 ms → %.1f tok/s%n", 1000.0 / 13.0);
        System.out.println("[完成]");
    }
}
