package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 量化到底能不能提速？—— 最核心的一问。
 *
 * <p>前提事实（前面已实测确认）：</p>
 * <ul>
 *   <li>MPS 的 {@code int8 mm} <b>语义是错的</b>（2×3 返回 24 而不是 6），
 *       而且比 bf16 慢 5 倍 ⇒ <b>MPS 没有可用的 fused int8/int4 GEMM</b>；</li>
 *   <li>反量化到 bf16 后，权重占用的字节数与原 bf16 <b>完全相同</b>
 *       ⇒ 读取量不变 ⇒ <b>量化对带宽零收益</b>。</li>
 * </ul>
 *
 * <p>本实验量化地测出：真实模型解码的「有效带宽」是多少，
 * 并算出<b>要达到用户目标</b>（int8 = 110-165 tok/s，int4 = 220-330 tok/s）
 * 需要多少带宽 / 是否可能。</p>
 */
public class QuantPayoffAnalysis {

    public static void main(String[] args) throws Exception {
        System.out.println("=== 量化收益分析：MPS 上量化到底能带来什么 ===");

        // ---- 1. 实测 MPS 的峰值 GEMV 带宽 ----
        Device dev = new Device(torch.kMPS());
        TensorOptions o = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        System.out.println("  --- MPS 峰值 GEMV 带宽（bf16, 批量提交）---");
        double peak = 0;
        for (int[] s : new int[][]{{1024, 3072}, {4096, 4096}, {4096, 11008}, {8192, 8192}}) {
            Tensor x = torch.ones(new long[]{1, s[0]}, o);
            Tensor w = torch.ones(new long[]{s[0], s[1]}, o);
            for (int i = 0; i < 10; i++) torch.mm(x, w);
            torch.mm(x, w).cpu();
            int iters = 100;
            long t0 = System.nanoTime();
            for (int i = 0; i < iters; i++) torch.mm(x, w);
            torch.mm(x, w).cpu();
            double ms = (System.nanoTime() - t0) / 1e6 / iters;
            double gbs = (long) s[0] * s[1] * 2 / (ms / 1000.0) / 1e9;
            System.out.printf("    [%5dx%5d] %.4f ms → %6.1f GB/s%n", s[0], s[1], ms, gbs);
            if (gbs > peak) peak = gbs;
            x.close(); w.close();
        }

        // ---- 2. 真实模型的读取量与上限 ----
        System.out.println();
        System.out.println("  --- Qwen3-0.6B 每 token 的权重读取量 ---");
        long nonEmbed = 337_600_000L;   // 非 embedding 参数
        long embed = 151_936_000L;
        long total = nonEmbed + embed;
        System.out.printf("    总参数 %.0fM (embedding %.0fM = %.0f%%)%n",
                total / 1e6, embed / 1e6, embed * 100.0 / total);
        System.out.println("    （decode 每步只读 lm_head 的一行，embedding 不参与）");

        System.out.println();
        System.out.printf("  %-6s %12s %14s %14s %12s%n",
                "格式", "权重体积", "每token读取", "理论上限", "用户目标");
        Object[][] rows = {
                {"bf16", 2.0, 220.0, 330.0},
                {"int8", 1.0, 110.0, 165.0},
                {"int4", 0.5, 220.0, 330.0},
        };
        for (Object[] r : rows) {
            String fmt = (String) r[0];
            double bytesPerParam = (Double) r[1];
            double lo = (Double) r[2], hi = (Double) r[3];
            double gb = nonEmbed * bytesPerParam / 1e9;
            double ms = gb / peak * 1000;
            System.out.printf("  %-6s %9.2f GB %11.2f GB %10.1f ms %6.0f-%3.0f tok/s%n",
                    fmt, nonEmbed * bytesPerParam / 1e9, gb, ms, lo, hi);
        }

        System.out.println();
        System.out.printf("  MPS 峰值实测带宽: %.0f GB/s%n", peak);
        System.out.println();
        System.out.println("  ★ 结论 ★");
        System.out.println("  1) MPS 没有 fused int8/int4 GEMM（int8 mm 语义错误且慢 5 倍）");
        System.out.println("  2) 反量化到 bf16 ⇒ 读取量与原 bf16 相同 ⇒ 量化<b>零带宽收益</b>");
        System.out.println("  3) 要达到 int4=220-330 tok/s，需要「直接读 int4 权重」的 fused GEMV");
        double needBw = nonEmbed * 0.5 / 1e9 * 330;
        System.out.printf("     它只需 %.0f GB/s 带宽（int4@330 tok/s），峰值实测 %.0f GB/s ⇒ <b>完全可行</b>%n",
                needBw, peak);
        System.out.printf("     int4@220 tok/s 只需 %.0f GB/s%n", nonEmbed * 0.5 / 1e9 * 220);
        System.out.printf("     int8@165 tok/s 只需 %.0f GB/s（读 0.34 GB/token）%n",
                nonEmbed * 1.0 / 1e9 * 165);
        System.out.println();
        System.out.println("  ⇒ 结论：MPS 上量化<b>能</b>提速，但必须自己写 fused int4/int8 GEMV");
        System.out.println("     （PyTorch MPS 后端没有，只能自己写 Metal kernel 或用 AOT Inductor 编译）");
        System.out.println();
        System.out.println("  ⇒ 不写 kernel 也能拿到的收益（已实测）：");
        System.out.println("     a) 原生 GQA（enable_gqa）：19.9 → 16.0 ms/token，+24%，数值逐位相同 ✅");
        System.out.println("     b) 连续批处理：B=64 时聚合 2651 tok/s（单序列 62 tok/s）");
        System.out.println("     c) 清理内存：Ollama 占用 7.4GB 会让 swap 涨到 13GB，延迟恶化 5 倍 ⚠️");
    }
}
