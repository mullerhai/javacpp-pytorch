/*
 * ★ 探针 10：prefill 慢的根因定位 ★
 *
 * 现象：单步 decode 13ms（72 tok/s），但 prefill 29 个 token 要 2818ms
 *      （≈97ms/token，慢 7.5 倍）。
 *
 * 假说：prefill 的第 1 步要处理「长度 0 的 past」，
 *      此时 cat(past[0], new[1]) 之后长度是 1；
 *      但**图里还有别的形状假设**（比如 narrow/expand 的静态 shape），
 *      在 past 长度变化时会走 fallback 路径（CPU 或 contiguous 拷贝）。
 *
 * 另一个假说：每步都分配 56 个新的大张量（cat 结果），
 *      prefill 时 MPS 显存不够 → 触发同步回收 → 极慢。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorPrefillProbe {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        System.out.println("=== A) 从长度 0 开始，逐 token 跑 40 步 ===");
        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
        }
        long tok = 151644L;
        for (int s = 0; s < 40; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            long next = out.get(0).view(new long[]{-1}).argmax().item().toLong();
            double ms = (System.nanoTime() - t0) / 1e6;

            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);
            tok = next;

            if (s < 12 || s % 10 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  %8.2f ms  (%.1f tok/s)%n",
                        s, k[0].size(2), ms, 1000.0 / ms);
            }
        }

        System.out.println();
        System.out.println("=== B) 从长度 200 开始，再跑 20 步（对比）===");
        Tensor[] k2 = new Tensor[L];
        Tensor[] v2 = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k2[i] = torch.zeros(new long[]{1, NH, 200, HD}, kvOpts);
            v2[i] = torch.zeros(new long[]{1, NH, 200, HD}, kvOpts);
        }
        for (int s = 0; s < 20; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k2[i]);
            for (int i = 0; i < L; i++) in.push_back(v2[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            long next = out.get(0).view(new long[]{-1}).argmax().item().toLong();
            double ms = (System.nanoTime() - t0) / 1e6;

            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k2, 0, L);
            System.arraycopy(nv, 0, v2, 0, L);
            tok = next;

            if (s < 5 || s % 5 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  %8.2f ms  (%.1f tok/s)%n",
                        s, k2[0].size(2), ms, 1000.0 / ms);
            }
        }

        System.out.println();
        System.out.println("=== C) 显存/内存占用 ===");
        java.lang.Runtime rt = java.lang.Runtime.getRuntime();
        System.out.printf("  Java heap: used %d MB / max %d MB%n",
                (rt.totalMemory() - rt.freeMemory()) / 1048576,
                rt.maxMemory() / 1048576);
        System.out.println("[完成]");
    }
}
