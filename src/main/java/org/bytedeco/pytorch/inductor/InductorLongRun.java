/*
 * ★ 探针 14：长跑显存稳定性（关键诊断）★
 *
 * 现象：
 *   - 110 题跑到第 21 题 → MPS OOM (18.73 GiB)
 *   - 加了 vector 释放后跑到第 15 题，速度从 34.8 掉到 10.1 tok/s
 *
 * 两种可能：
 *   A) 仍在泄漏（每步涨一点，累积到 OOM）
 *   B) 不泄漏，但 KV 越长越慢（cat 拷贝历史 → O(n)）
 *
 * ★ B 的证据 ★
 * KV 长度从 30 涨到 110（每题 64 步），cat(past, new) 每步要拷贝整个历史：
 *   第 i 层第 s 步：拷贝 (prompt+s) × 16 头 × 128 维 × 2 字节
 *   28 层 × 2 (K,V) = 56 次拷贝
 *   s=64 时：56 × 94 × 16 × 128 × 2 ≈ 21 MB/步
 *   → 光拷贝就 21MB → @110GB/s = 0.2ms，×2 读写 = 0.4ms
 *   嗯，这个量级不足以解释 100ms/step
 *
 * ★ 所以更可能是 A：泄漏 ★
 * 但也可能 MPS 的 cache 没回收（不是真泄漏，只是缓存不释放）。
 * → 用 emptyCache() 验证
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorLongRun {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 200;
        boolean doEmpty = args.length > 2 && Boolean.parseBoolean(args[2]);
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
        }

        TensorVector prevOut = null;
        long tok = 151644L;
        double[] ms = new double[steps];
        System.out.println("步 | KVlen | ms/step | tok/s | emptyCache后堆MB");
        for (int s = 0; s < steps; s++) {
            Tensor idT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
            TensorVector in = new TensorVector();
            in.push_back(idT);
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            tok = out.get(0).view(new long[]{-1}).argmax().item().toLong();
            ms[s] = (System.nanoTime() - t0) / 1e6;
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);

            // ★ 释放上一轮 vector ★
            if (prevOut != null) {
                try { prevOut.close(); } catch (Throwable ignore) { }
            }
            prevOut = out;
            try { in.close(); } catch (Throwable ignore) { }
            try { idT.close(); } catch (Throwable ignore) { }

            if (doEmpty && s % 20 == 19) {
                try { torch.emptyCache(); } catch (Throwable ignore) { }
            }

            if (s < 5 || s % 20 == 0) {
                System.out.printf("%3d | %5d | %7.2f | %5.1f | %d%n", s, k[0].size(2),
                        ms[s], 1000.0 / ms[s],
                        (Runtime.getRuntime().totalMemory()
                                - Runtime.getRuntime().freeMemory()) / 1048576);
            }
        }
        System.out.println("[完成]");
    }
}
