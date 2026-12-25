/*
 * 逐个算子剖析：把 forwardCached 的 22.5ms 精确拆解。
 *
 * <p><b>已锁定的嫌疑犯</b>：{@code causalMaskCached}</p>
 *
 * <pre>
 *   private static Tensor causalMaskCached(long pastLen, long T, Tensor like) {
 *       long total = pastLen + T;
 *       Tensor onesT = ones(new long[]{T, total}, ...);
 *       Tensor full  = causalMaskOnDevice(total, like);   // ← 建 [total × total]!
 *       return full.narrow(0, pastLen, T);
 *   }
 * </pre>
 *
 * <p>解码第 n 个 token 时，pastLen = n，于是每步都要：</p>
 * <ol>
 *   <li>分配一个 [n × n] 的 ones 张量；</li>
 *   <li>对 [n × n] 做 triu（三角矩阵提取）；</li>
 *   <li>对 [n × n] 乘 -1e9；</li>
 *   <li>对 [n × n] 做 dtype 转换（bf16）；</li>
 *   <li>narrow 出 [1 × total] 的结果。</li>
 * </ol>
 *
 * <p>这是<b>每步 O(n²)</b> 的无用功！真正需要的 mask 只有 [T=1 × total]，
 * 而且内容是「全部 0 或 -1e9 的固定模式」，完全可以增量维护或直接预计算。</p>
 *
 * <p>更重要的是：这些掩码张量在 MPS 上分配 + 写满 n² 个元素，
 * n=1000 时就是 1M 个元素 = 2MB 写入，每步都做一遍。</p>
 *
 * <p>本剖析器测出每一项的实际耗时，给出可执行的优化清单。</p>
 *
 * <p>用法：<code>OpProfile</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.ones;
import static org.bytedeco.pytorch.global.torch.triu;

public final class OpProfile {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions bf16 = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        System.out.println("=== 逐算子剖析（MPS）===");
        System.out.println();

        // ---- 1) causalMaskCached 的成本随上下文长度增长 ----
        System.out.println("[1] causalMaskCached（每步重建 [total×total] 掩码）");
        int[] ctxLens = {1, 8, 32, 128, 512, 2048};
        for (int total : ctxLens) {
            double ms = benchMask(dev, bf16, total);
            System.out.printf("    pastLen=%5d  %8.3f ms  ← 每步都要付这个代价%n", total, ms);
        }
        System.out.println();

        // ---- 2) 对照：真正需要的 mask 大小 ----
        System.out.println("[2] 对照：真正需要的掩码只有 [1 × total]");
        for (int total : new int[]{128, 512, 2048}) {
            double ms = benchMaskNeeded(dev, bf16, total);
            System.out.printf("    total=%5d  %8.3f ms%n", total, ms);
        }
        System.out.println();

        // ---- 3) RoPE 成本 ----
        System.out.println("[3] RoPE（每层 q/k 各一次）");
        {
            // q: [1, 16, 1, 128]
            Tensor q = torch.randn(new long[]{1, 16, 1, 128}, bf16);
            double ms = benchRope(dev, q, 1000);
            System.out.printf("    单次 RoPE(pos=%d): %.4f ms%n", 1000, ms);
            System.out.printf("    → 28 层 × 2 次 = %.3f ms/token%n", ms * 28 * 2);
        }
        System.out.println();

        // ---- 4) GQA repeatKv 成本 ----
        System.out.println("[4] GQA repeatKv（[1,8,1,128] → [1,16,1,128]）");
        {
            Tensor k = torch.randn(new long[]{1, 8, 1, 128}, bf16);
            double ms = benchRepeatKv(dev, k, 500);
            System.out.printf("    单次: %.4f ms%n", ms);
            System.out.printf("    → 28 层 × 2 次 = %.3f ms/token%n", ms * 28 * 2);
        }
        System.out.println();

        // ---- 5) KV cache 拼接 ----
        System.out.println("[5] KV cache cat（56 次/步）");
        {
            Tensor past = torch.randn(new long[]{1, 16, 512, 128}, bf16);
            Tensor nw = torch.randn(new long[]{1, 16, 1, 128}, bf16);
            double ms = benchCat(dev, past, nw, 200);
            System.out.printf("    单次 cat: %.4f ms%n", ms);
            System.out.printf("    → 56 次 = %.3f ms/token%n", ms * 56);
        }
        System.out.println();

        // ---- 6) SDPA ----
        System.out.println("[6] fused SDPA（含历史掩码）");
        {
            Tensor q = torch.randn(new long[]{1, 16, 1, 128}, bf16);
            Tensor k = torch.randn(new long[]{1, 16, 512, 128}, bf16);
            Tensor v = torch.randn(new long[]{1, 16, 512, 128}, bf16);
            Tensor mask = torch.zeros(new long[]{1, 1, 1, 512}, bf16);
            double ms = benchSdpa(dev, q, k, v, mask, 100);
            System.out.printf("    单次: %.4f ms%n", ms);
            System.out.printf("    → 28 层 = %.3f ms/token%n", ms * 28);
        }
    }

    private static double benchMask(Device dev, TensorOptions opts, int total) {
        // 复刻 causalMaskCached
        Runnable r = () -> {
            Tensor onesT = ones(new long[]{1, total},
                    new org.bytedeco.pytorch.TensorOptions(opts.device()));
            Tensor full = causalMaskOnDevice(total, opts);
            full.narrow(0, 0, 1).cpu();
        };
        return time(r, 30);
    }

    private static double benchMaskNeeded(Device dev, TensorOptions opts, int total) {
        // 真正需要的：只建 [1 × total]
        Runnable r = () -> {
            Tensor onesT = ones(new long[]{1, total},
                    new org.bytedeco.pytorch.TensorOptions(opts.device()));
            onesT.cpu();
        };
        return time(r, 30);
    }

    private static Tensor causalMaskOnDevice(long T, TensorOptions opts) {
        Tensor onesT = ones(new long[]{T, T},
                new org.bytedeco.pytorch.TensorOptions(opts.device()));
        Tensor tri = triu(onesT, 1L);
        Tensor mask = tri.mul(new org.bytedeco.pytorch.Scalar(-1e9f));
        return mask.to(torch.kBFloat16());
    }

    private static double benchRope(Device dev, Tensor q, int iters) {
        Runnable r = () -> {
            org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                    .apply(q, 1000000.0, 1000).cpu();
        };
        return time(r, iters);
    }

    private static double benchRepeatKv(Device dev, Tensor k, int iters) {
        Runnable r = () -> {
            org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                    .repeatKv(k, 2).cpu();
        };
        return time(r, iters);
    }

    private static double benchCat(Device dev, Tensor past, Tensor nw, int iters) {
        Runnable r = () -> {
            torch.cat(new org.bytedeco.pytorch.TensorVector(past, nw), 2).cpu();
        };
        return time(r, iters);
    }

    private static double benchSdpa(Device dev, Tensor q, Tensor k, Tensor v,
                                    Tensor mask, int iters) {
        Runnable r = () -> {
            torch.scaled_dot_product_attention(q, k, v,
                    new org.bytedeco.pytorch.TensorOptional(mask), 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(128)), false)
                    .cpu();
        };
        return time(r, iters);
    }

    private static double time(Runnable r, int iters) {
        for (int i = 0; i < Math.min(5, iters); i++) r.run();
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) r.run();
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / iters;
    }
}
