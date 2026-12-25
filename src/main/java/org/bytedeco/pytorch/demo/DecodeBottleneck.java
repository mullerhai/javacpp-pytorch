/*
 * 解码瓶颈定位：到底是「带宽不够」还是「每 token 的算子开销太大」。
 *
 * <p><b>为什么必须做这个实验</b></p>
 *
 * <p>现象：0.6B 模型（bf16 1.2GB 权重）在 MPS 上只有 38.57 tok/s，
 * 而按 153 GB/s 带宽估算应该有 ~128 tok/s。而且量化成 int8/int4
 * <b>完全没有提速</b> —— 这与「带宽受限」的假设直接矛盾。</p>
 *
 * <p>如果真是带宽受限，int8（权重减半）至少该快 2 倍。既然没快，
 * 说明瓶颈<b>不在读权重</b>。</p>
 *
 * <p>那么剩下的嫌疑只有一个：<b>每 token 的算子个数太多</b>。
 * Qwen3-0.6B 每 token 的算子数量：</p>
 * <pre>
 *   28 层 × 7 个 Linear      = 196 次 matmul
 *   28 层 × (RMSNorm×2 + SiLU + RoPE + softmax + 2×bmm) ≈ 224 次
 *   + lm_head + argmax + 56 次 KV cache 拼接
 *   ≈ 480 次 kernel launch
 * </pre>
 *
 * <p>如果每次 launch 的开销是 ~50µs（Java→JNI→ATen→Metal 的调度成本），
 * 480 × 50µs = 24ms —— 与实测的 25.93 ms/token 几乎完全吻合。</p>
 *
 * <p>本基准测四件事来验证：</p>
 * <ol>
 *   <li><b>单次算子的调度开销</b>（tiny matmul 跑 20000 次，只同步一次）；</li>
 *   <li><b>真实形状单次 matmul 的 GPU 时间</b>（摊掉同步）；</li>
 *   <li><b>整模型模拟</b>：28 层 × 7 个真实形状 matmul，只同步一次 → 每 token 成本；</li>
 *   <li><b>理论地板</b>：同样的权重字节数用一次大 matmul 读一遍要多久。</li>
 * </ol>
 *
 * <p>如果 (3) ≈ 实测 25.93ms 而 (4) ≈ 8ms，就是铁证：
 * <b>瓶颈是算子调度开销，不是带宽</b>。</p>
 *
 * <p>用法：<code>DecodeBottleneck</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

public final class DecodeBottleneck {

    // ---- Qwen3-0.6B 的真实结构 ----
    private static final int HIDDEN = 1024;
    private static final int Q_DIM = 2048;      // nHead(16) * headDim(128)
    private static final int KV_DIM = 1024;     // nHeadKv(8) * headDim(128)
    private static final int INTER = 3072;
    private static final int N_LAYER = 28;
    private static final int VOCAB = 151936;

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions f16 = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        System.out.println("=== 解码瓶颈定位 (Qwen3-0.6B, MPS) ===");
        System.out.println();

        // =============================================================
        // 1) 单次算子的调度开销
        // =============================================================
        System.out.println("[1] 单次算子调度开销（tiny matmul，只在末尾同步一次）");
        double opCost = benchOpCost(dev, f16);
        System.out.printf("    每 op 调度成本: %.1f µs%n", opCost * 1e6);
        System.out.printf("    → 每 token 约 %d 次算子 ⇒ 纯调度开销 ≈ %.1f ms/token%n",
                480, opCost * 1e3 * 480);
        System.out.println();

        // =============================================================
        // 2) 真实形状的单次 matmul GPU 时间
        // =============================================================
        System.out.println("[2] 真实形状 matmul（摊掉同步）");
        int[][] shapes = {
                {Q_DIM, HIDDEN}, {KV_DIM, HIDDEN}, {KV_DIM, HIDDEN}, {HIDDEN, Q_DIM},
                {INTER, HIDDEN}, {INTER, HIDDEN}, {HIDDEN, INTER},
        };
        double layerBytes = 0;
        double layerMs = 0;
        for (int[] sh : shapes) {
            double ms = benchMatmul(dev, f16, sh[0], sh[1]);
            layerMs += ms;
            layerBytes += (double) sh[0] * sh[1] * 2;
            System.out.printf("    [%5d x %5d]  %7.3f ms  %7.1f GB/s%n",
                    sh[0], sh[1], ms, sh[0] * (double) sh[1] * 2 / (ms / 1e3) / 1e9);
        }
        double lmMs = benchMatmul(dev, f16, VOCAB, HIDDEN);
        System.out.printf("    lm_head [%5d x %5d]  %7.3f ms  %7.1f GB/s%n",
                VOCAB, HIDDEN, lmMs, VOCAB * (double) HIDDEN * 2 / (lmMs / 1e3) / 1e9);
        System.out.println();

        // =============================================================
        // 3) 整模型模拟：28 层 × 7 matmul
        // =============================================================
        System.out.println("[3] 整模型模拟（28 层 × 7 matmul + lm_head）");
        double modelMs = benchFullModel(dev, f16);
        double totalBytes = layerBytes * N_LAYER + VOCAB * (double) HIDDEN * 2;
        System.out.printf("    每 token: %.2f ms   权重 %.2f GB   等效带宽 %.1f GB/s%n",
                modelMs, totalBytes / 1e9, totalBytes / (modelMs / 1e3) / 1e9);
        System.out.println();

        // =============================================================
        // 4) 理论地板：同样的字节数，一次大 matmul 读完
        // =============================================================
        System.out.println("[4] 理论地板（同样权重字节数，一次大 matmul 读完）");
        double floorMs = benchMatmul(dev, f16, 150000, HIDDEN);
        double floorTotal = floorMs * (totalBytes / (150000.0 * HIDDEN * 2));
        System.out.printf("    等效每 token: %.2f ms   → %6.0f tok/s 上限%n",
                floorTotal, 1000.0 / floorTotal);
        System.out.println();

        // =============================================================
        // 5) 判定
        // =============================================================
        double measured = 25.93;   // EagerProfile 实测
        System.out.println("=== 判定 ===");
        System.out.printf("  实测 decode          : %.2f ms/token (%.1f tok/s)%n",
                measured, 1000.0 / measured);
        System.out.printf("  模拟纯 matmul         : %.2f ms/token%n", modelMs);
        System.out.printf("  算子调度开销估算      : %.2f ms/token (%d 次 × %.1f µs)%n",
                opCost * 1e3 * 480, 480, opCost * 1e6);
        System.out.printf("  带宽地板（一次大 matmul）: %.2f ms/token%n", floorTotal);
        System.out.println();
        if (modelMs < measured * 0.85) {
            System.out.println("  ⇒ 结论：matmul 只占 " + String.format("%.0f%%", 100 * modelMs / measured)
                    + "，其余 " + String.format("%.0f%%", 100 * (1 - modelMs / measured))
                    + " 是**算子调度开销**。");
            System.out.println("    量化只减字节不减算子数 ⇒ 不会提速。");
        } else {
            System.out.println("  ⇒ 结论：matmul 占了 " + String.format("%.0f%%", 100 * modelMs / measured)
                    + "，瓶颈确实在带宽/算力。");
        }
    }

    // ==================================================================
    // 测量工具
    // ==================================================================

    /**
     * 单次算子的调度成本。
     *
     * <p>做法：跑 N 次 tiny matmul，<b>只在最后同步一次</b>。
     * 如果每次调用的 CPU 侧调度比 GPU 执行慢，队列会积压，
     * 测出来的就是<b>调度吞吐</b>（每 op 多少 µs）。</p>
     */
    private static double benchOpCost(Device dev, TensorOptions opts) {
        Tensor a = torch.randn(new long[]{8, 8}, opts);
        Tensor b = torch.randn(new long[]{8, 1}, opts);
        for (int i = 0; i < 500; i++) torch.mm(a, b);
        torch.mm(a, b).cpu();     // 同步

        int n = 20000;
        long t0 = System.nanoTime();
        for (int i = 0; i < n; i++) {
            torch.mm(a, b);
        }
        torch.mm(a, b).cpu();     // 只在这里同步
        long dt = System.nanoTime() - t0;
        return dt / 1e9 / n;
    }

    /**
     * 真实形状的 matmul GPU 时间（摊掉同步）。
     *
     * <p>做法：同一对矩阵重复 matmul 100 次，只在末尾同步一次。
     * 这样测到的是 GPU 端的实际吞吐，不含每次的同步往返。</p>
     */
    private static double benchMatmul(Device dev, TensorOptions opts, int M, int K) {
        Tensor w = torch.randn(new long[]{M, K}, opts);
        Tensor x = torch.randn(new long[]{K, 1}, opts);
        for (int i = 0; i < 20; i++) torch.mm(w, x);
        torch.mm(w, x).cpu();

        int n = 200;
        long t0 = System.nanoTime();
        for (int i = 0; i < n; i++) torch.mm(w, x);
        torch.mm(w, x).cpu();
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / n;
    }

    /** 28 层 × 7 matmul + lm_head，摊掉同步。 */
    private static double benchFullModel(Device dev, TensorOptions opts) {
        // 预分配每一层的权重（各一份，模拟真实模型的 28 份）
        Tensor[] ws = new Tensor[7];
        int[][] shapes = {
                {Q_DIM, HIDDEN}, {KV_DIM, HIDDEN}, {KV_DIM, HIDDEN}, {Q_DIM, HIDDEN},
                {INTER, HIDDEN}, {INTER, HIDDEN}, {INTER, HIDDEN},
        };
        for (int i = 0; i < 7; i++) {
            ws[i] = torch.randn(new long[]{shapes[i][0], shapes[i][1]}, opts);
        }
        Tensor x = torch.randn(new long[]{HIDDEN, 1}, opts);
        Tensor lm = torch.randn(new long[]{VOCAB, HIDDEN}, opts);

        for (int r = 0; r < 3; r++) {
            for (int l = 0; l < N_LAYER; l++) {
                for (int i = 0; i < 7; i++) torch.mm(ws[i], x);
            }
            torch.mm(lm, x);
        }
        torch.mm(lm, x).cpu();

        int reps = 5;
        long t0 = System.nanoTime();
        for (int r = 0; r < reps; r++) {
            for (int l = 0; l < N_LAYER; l++) {
                for (int i = 0; i < 7; i++) torch.mm(ws[i], x);
            }
            torch.mm(lm, x);
        }
        torch.mm(lm, x).cpu();
        long dt = System.nanoTime() - t0;
        return dt / 1e6 / reps;
    }
}
