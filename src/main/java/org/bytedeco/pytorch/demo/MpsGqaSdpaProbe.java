package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

/**
 * 测试 MPS 上的 fused SDPA 是否支持 {@code enable_gqa=true}。
 *
 * <p>如果支持，就能<b>彻底消除 repeatKv</b>：</p>
 * <ul>
 *   <li>现状：K/V 从 [1,8,T,128] expand+contiguous 成 [1,16,T,128]，
 *       每层每步要materialize 2 × 16 × ctx × 128 × 2 字节；ctx=512 时
 *       = 4 MB/层 × 28 层 = 112 MB/token 的<b>纯拷贝流量</b>。</li>
 *   <li>enable_gqa=true：K/V 保持 [1,8,T,128]，在 kernel 内部广播，
 *       流量减半，且少 6 个算子/层。</li>
 * </ul>
 *
 * <p>同时测一下 fused SDPA 在 GQA 下的正确性（与手工 repeatKv 的结果比对）。</p>
 */
public class MpsGqaSdpaProbe {

    public static void main(String[] args) throws Exception {
        Device dev = new Device(torch.kMPS());
        TensorOptions o = new TensorOptions(torch.kBFloat16()).device(new DeviceOptional(dev));

        int H = 16, Hkv = 8, D = 128, ctx = 512;

        System.out.println("=== MPS fused SDPA + enable_gqa 支持性探测 ===");

        Tensor q = torch.randn(new long[]{1, H, 1, D}, o);
        Tensor k = torch.randn(new long[]{1, Hkv, ctx, D}, o);
        Tensor v = torch.randn(new long[]{1, Hkv, ctx, D}, o);

        // ---- 1. enable_gqa=true 是否支持 ----
        System.out.println("  --- enable_gqa=true ---");
        Tensor outGqa = null;
        try {
            outGqa = torch.scaled_dot_product_attention(
                    q, k, v, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(D)), true);
            org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
            System.out.println("    ✅ 支持，输出 shape = " + java.util.Arrays.toString(outGqa.shape()));
        } catch (Throwable t) {
            String m = t.getMessage();
            if (m != null && m.length() > 120) m = m.substring(0, 120);
            System.out.println("    ❌ 不支持: " + m);
        }

        // ---- 2. 数值正确性：对比手工 repeatKv 的结果 ----
        System.out.println("  --- 数值正确性（enable_gqa vs 手工 repeatKv）---");
        if (outGqa != null) {
            Tensor kr = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(k, 2);
            Tensor vr = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(v, 2);
            Tensor ref = torch.scaled_dot_product_attention(
                    q, kr, vr, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(D)), false);
            org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0);
            float maxDiff = maxAbsDiff(outGqa, ref);
            System.out.printf("    最大绝对误差 = %.3e  %s%n",
                    maxDiff, maxDiff < 1e-2 ? "✅ 一致" : "❌ 不一致");
        }

        // ---- 3. 性能对比 ----
        System.out.println("  --- 性能对比 (ctx=" + ctx + ") ---");
        if (outGqa != null) {
            double tGqa = time(() -> torch.scaled_dot_product_attention(
                    q, k, v, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(D)), true));
            System.out.printf("    enable_gqa=true:              %.4f ms%n", tGqa);

            double tRep = time(() -> {
                Tensor kr = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(k, 2);
                Tensor vr = org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(v, 2);
                torch.scaled_dot_product_attention(
                        q, kr, vr, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                        new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(D)), false);
            });
            System.out.printf("    repeatKv + sdpa:              %.4f ms%n", tRep);

            // 单独的 repeatKv 成本
            double tOnly = time(() -> {
                org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(k, 2);
                org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(v, 2);
            });
            System.out.printf("    单独 repeatKv×2:              %.4f ms%n", tOnly);
            System.out.printf("    → 28 层/token 省下 %.3f ms%n", (tRep - tGqa) * 28);
        }

        // ---- 4. ctx 增大时 repeatKv 的代价（流量的平方级增长）----
        System.out.println("  --- repeatKv 代价随 ctx 增长 ---");
        for (int c : new int[]{128, 512, 2048, 8192}) {
            Tensor kk = torch.randn(new long[]{1, Hkv, c, D}, o);
            Tensor vv = torch.randn(new long[]{1, Hkv, c, D}, o);
            double t1 = time(() -> {
                org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(kk, 2);
                org.bytedeco.pytorch.llm.transformers.modeling.ModelingRope.repeatKv(vv, 2);
            });
            double t2 = time(() -> torch.scaled_dot_product_attention(
                    q, kk, vv, (org.bytedeco.pytorch.TensorOptional) null, 0.0d, false,
                    new org.bytedeco.pytorch.DoubleOptional(1.0 / Math.sqrt(D)), true));
            System.out.printf("    ctx=%5d  repeatKv×2 %.4f ms | gqa-sdpa %.4f ms | 差 %.4f ms (×28层=%.2f ms/token)%n",
                    c, t1, t2, t1 - t2, (t1 - t2) * 28);
            kk.close(); vv.close();
        }
    }

    private static float maxAbsDiff(Tensor a, Tensor b) {
        Tensor d = a.to(torch.kFloat()).sub(b.to(torch.kFloat())).abs();
        return (float) d.max().item().toDouble();
    }

    private static double time(Runnable r) {
        for (int i = 0; i < 20; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        int iters = 100;
        long t0 = System.nanoTime();
        for (int i = 0; i < iters; i++) { r.run(); org.bytedeco.pytorch.global.torch.synchronizeDevice((byte) 0); }
        return (System.nanoTime() - t0) / 1e6 / iters;
    }
}
