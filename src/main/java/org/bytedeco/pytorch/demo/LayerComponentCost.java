package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 逐个组件拆解「一层 decoder」的耗时（Qwen3-0.6B 真实形状）。
 *
 * <p>目的：找出 18 ms/token 里真正的大头。
 * 已排除的假说：单 op 派发开销（实测链式只有 8 µs/op）。</p>
 *
 * <p>用真实的 Qwen3-0.6B 形状：d=1024, H=16, Hkv=8, headDim=128, inter=3072,
 * 上下文 512。</p>
 */
public class LayerComponentCost {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions o = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));
        int d = 1024, H = 16, Hkv = 8, D = 128, inter = 3072, ctx = 512;

        System.out.println("=== 一层 decoder 的组件耗时 (Qwen3-0.6B 形状, ctx=" + ctx + ") ===");

        Tensor x = torch.ones(new long[]{1, 1, d}, o);
        Tensor wq = torch.ones(new long[]{d, H * D}, o);
        Tensor wk = torch.ones(new long[]{d, Hkv * D}, o);
        Tensor wv = torch.ones(new long[]{d, Hkv * D}, o);
        Tensor wo = torch.ones(new long[]{H * D, d}, o);
        Tensor wgu = torch.ones(new long[]{d, 2 * inter}, o);
        Tensor wd = torch.ones(new long[]{inter, d}, o);
        Tensor kCache = torch.ones(new long[]{1, H, ctx, D}, o);
        Tensor vCache = torch.ones(new long[]{1, H, ctx, D}, o);

        System.out.println();
        System.out.println("  --- 各个 matmul 单独耗时 ---");
        double t_q = time(() -> torch.mm(x.view(new long[]{1, d}), wq));
        double t_k = time(() -> torch.mm(x.view(new long[]{1, d}), wk));
        double t_v = time(() -> torch.mm(x.view(new long[]{1, d}), wv));
        System.out.printf("    q_proj [1,1024]x[1024,2048]  %.4f ms%n", t_q);
        System.out.printf("    k_proj [1,1024]x[1024,1024]  %.4f ms%n", t_k);
        System.out.printf("    v_proj [1,1024]x[1024,1024]  %.4f ms%n", t_v);

        Tensor q = torch.ones(new long[]{1, H, 1, D}, o);
        double t_o = time(() -> torch.mm(q.reshape(new long[]{1, H * D}), wo));
        System.out.printf("    o_proj [2048,1]x[2048,1024]  %.4f ms%n", t_o);

        double t_gu = time(() -> torch.mm(x.view(new long[]{1, d}), wgu));
        System.out.printf("    gate+up [1,1024]x[1024,6144] %.4f ms%n", t_gu);
        double t_dn = time(() -> torch.mm(torch.ones(new long[]{1, inter}, o), wd));
        System.out.printf("    down   [1,3072]x[3072,1024]  %.4f ms%n", t_dn);

        System.out.println();
        System.out.println("  --- RoPE / repeatKv / sdpa 单独耗时 ---");
        double t_rope = time(() -> org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope
                .apply(q, 1000000.0, 100));
        System.out.printf("    RoPE apply (含表查询)        %.4f ms%n", t_rope);

        Tensor k8 = torch.ones(new long[]{1, Hkv, 1, D}, o);
        double t_rep = time(() -> org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(k8, 2));
        System.out.printf("    repeatKv (kv=8→16)           %.4f ms%n", t_rep);

        double t_sdpa = time(() -> torch.scaled_dot_product_attention(
                q, kCache, vCache, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(D)), false));
        System.out.printf("    fused SDPA (ctx=%d)           %.4f ms%n", ctx, t_sdpa);

        System.out.println();
        System.out.println("  --- 其他组件 ---");
        double t_rms = time(() -> {
            Tensor t = torch.ones(new long[]{1, 1, d}, o);
            t.pow(new org.bytedeco.pytorch.Scalar(2.0)).mean(new long[]{-1});
        });
        System.out.printf("    RMSNorm 近似 (pow+mean)       %.4f ms%n", t_rms);

        double t_copy = time(() -> {
            Tensor buf = torch.ones(new long[]{1, H, ctx, D}, o);
            buf.narrow(2, 100, 1).copy_(q);
        });
        System.out.printf("    KV 原地写入 (narrow+copy_)    %.4f ms%n", t_copy);

        double t_cont = time(() -> q.transpose(1, 2).contiguous().view(1, 1, H * D));
        System.out.printf("    transpose+contiguous+view     %.4f ms%n", t_cont);

        System.out.println();
        System.out.println("  --- 合计推算（28 层）---");
        double perLayer = t_q + t_k + t_v + t_o + t_gu + t_dn
                + 2 * t_rope + 2 * t_rep + t_sdpa + 2 * t_rms + 2 * t_copy + 2 * t_cont;
        System.out.printf("    单层合计 ≈ %.3f ms  × 28 层 = %.1f ms/token%n", perLayer, perLayer * 28);
        System.out.printf("    （实测 forwardCached ≈ 17 ms/token）%n");

        System.out.println();
        System.out.println("  --- 时间都去哪了？按占比排序 ---");
        String[] names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate+up", "down",
                "RoPE×2", "repeatKv×2", "SDPA", "RMSNorm×2", "KV写×2", "contig×2"};
        double[] vals = {t_q, t_k, t_v, t_o, t_gu, t_dn, 2 * t_rope, 2 * t_rep,
                t_sdpa, 2 * t_rms, 2 * t_copy, 2 * t_cont};
        java.util.List<int[]> idx = new java.util.ArrayList<>();
        for (int i = 0; i < vals.length; i++) idx.add(new int[]{i});
        idx.sort((a, b) -> Double.compare(vals[b[0]], vals[a[0]]));
        for (int[] i : idx) {
            System.out.printf("    %-14s %.4f ms  (%.1f%% of layer)%n",
                    names[i[0]], vals[i[0]], vals[i[0]] / perLayer * 100);
        }
    }

    private static double time(Runnable r) {
        // ★ 必须同步：不 sync 只测到 CPU 侧的 launch 时间，测不出 GPU 真实耗时 ★
        for (int i = 0; i < 20; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
