/*
 * 加载 AOTI(MPS) KV cache 包，验证输出个数 + 增量解码测速。
 *
 * 零 Python：JavaCPP → libtorch → AOTI 容器。
 */
package org.bytedeco.pytorch.demo;
import org.bytedeco.pytorch.inductor.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.inductor.AOTIModelContainerRunnerMps;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;

import java.nio.file.Path;

public final class AotiKvVerify {

    public static void main(String[] args) throws Exception {
        String pt2 = args.length > 0 ? args[0]
                : "/Volumes/helen/tools/genaoti_mps/java_kv_mps/Qwen3KvMps.pt2";
        String name = "Qwen3KvMps";
        int nLayer = 28;
        int nHeads = 16;
        int headDim = 128;

        System.out.println("=== 加载 AOTI(MPS) KV cache 包 ===");
        System.out.println("  pt2 = " + pt2);
        AOTIModelPackageLoader loader =
                new AOTIModelPackageLoader(pt2, name, false, 1L, (byte) -1, false);
        System.out.println("  ✓ 加载成功");

        org.bytedeco.pytorch.inductor.AOTIModelContainerRunner runner = loader.get_runner();
        System.out.println("  ✓ runner = " + (runner == null ? "null" : "ok"));

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        // 构造 57 个输入
        Tensor[] ins = new Tensor[1 + 2 * nLayer];
        ins[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < nLayer; i++) {
            ins[1 + i] = torch.zeros(new long[]{1, nHeads, 8, headDim}, kvOpts);
            ins[1 + nLayer + i] = torch.zeros(new long[]{1, nHeads, 8, headDim}, kvOpts);
        }
        TensorVector tv = new TensorVector();
        for (Tensor t : ins) tv.push_back(t);

        System.out.println("=== 常量设备检查 ===");
        try {
            org.bytedeco.pytorch.StringIntMap dt = runner.getConstantNamesToDtypes();
            System.out.println("  常量个数 = " + dt.size());
            System.out.println("  （常量 dtype 表已取到）");
        } catch (Throwable t) {
            System.out.println("  常量查询失败: " + t);
        }

        System.out.println("=== 第一次跑（验证输出个数）===");
        long t0 = System.currentTimeMillis();
        TensorVector outs = runner.run(tv);
        long dt = System.currentTimeMillis() - t0;
        System.out.println("  ✓ 输出个数 = " + outs.size() + "   耗时 " + dt + " ms");
        if (outs.size() != 57) {
            System.out.println("  ✗ 期望 57 个输出，实际 " + outs.size());
            return;
        }
        Tensor logits = outs.get(0);
        System.out.println("  logits shape = " + logits.shape());
        Tensor k0 = outs.get(1);
        Tensor v0 = outs.get(2);
        System.out.println("  present K[0] shape = " + k0.shape());
        System.out.println("  present V[0] shape = " + v0.shape());
        Tensor kLast = outs.get(1 + 2 * (nLayer - 1));
        System.out.println("  present K[27] shape = " + kLast.shape());

        // ---- 增量解码测速 ----
        System.out.println("=== 增量解码测速（每步 1 token）===");
        int steps = 20;
        // 预分配 cache
        Tensor[] pastK = new Tensor[nLayer];
        Tensor[] pastV = new Tensor[nLayer];
        for (int i = 0; i < nLayer; i++) {
            pastK[i] = torch.zeros(new long[]{1, nHeads, 8, headDim}, kvOpts);
            pastV[i] = torch.zeros(new long[]{1, nHeads, 8, headDim}, kvOpts);
        }
        // 把上一步的 present K/V 写进 cache
        for (int i = 0; i < nLayer; i++) {
            copyInto(pastK[i], outs.get(1 + i), 0);
            copyInto(pastV[i], outs.get(1 + nLayer + i), 0);
        }
        int pastLen = 8;

        long totalNanos = 0;
        int n = 0;
        for (int s = 0; s < steps; s++) {
            TensorVector iv = new TensorVector();
            iv.push_back(ins[0]);
            for (int i = 0; i < nLayer; i++) iv.push_back(pastK[i]);
            for (int i = 0; i < nLayer; i++) iv.push_back(pastV[i]);
            long s0 = System.nanoTime();
            TensorVector o = runner.run(iv);
            totalNanos += (System.nanoTime() - s0);
            n = (int) o.size();
            for (int i = 0; i < nLayer; i++) {
                copyInto(pastK[i], o.get(1 + i), pastLen);
                copyInto(pastV[i], o.get(1 + nLayer + i), pastLen);
            }
            pastLen += 1;
        }
        double msPerTok = totalNanos / 1e6 / n;
        System.out.printf("  ✓ %d 步, 每步 %.2f ms  → %.1f tok/s%n",
                n, msPerTok, 1000.0 / msPerTok);
        System.out.println("[完成]");
    }

    /** 把 src 的第 seg 段拷进 dst 的同一段（形状一致时）。 */
    private static void copyInto(Tensor dst, Tensor src, long seg) {
        try {
            dst.narrow(2, seg, src.size(2)).copy_(src);
        } catch (Throwable t) {
            // 形状不一致就整体覆盖
            try { dst.copy_(src); } catch (Throwable ignored) { }
        }
    }
}
