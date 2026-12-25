/*
 * ★ 探针 15：定位 MPS 显存泄漏的确切位置 ★
 *
 * ★ 对照实验设计 ★
 *
 * 场景 A（LongRun，200 步不释放）：稳
 * 场景 B（LongRun，200 步释放上一轮 vector）：稳
 * 场景 C（每 64 步「结束一轮」并 close owner）：？
 *
 * ★ 怀疑对象：close() 一个 output vector 后，
 *   它持有的 56 个 KV 张量是否真的释放了？
 *   —— JavaCPP 的 TensorVector.close() 走的是 C++ vector<at::Tensor> 的析构，
 *      理论上会递减 refcount。
 *   —— 但如果 at::Tensor 的 MPS 内存是通过 IValue/holder 共享的，
 *      可能存在额外引用。
 *
 * ★ 验证方法：跑 N 轮，每轮 64 步，每轮结束后 close owner，
 *   观察「不 close 的那一轮」和「close 过的」之间的 MPS 显存差。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorLeakIsolate {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int rounds = args.length > 1 ? Integer.parseInt(args[1]) : 8;
        int perRound = args.length > 2 ? Integer.parseInt(args[2]) : 64;
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        System.out.println("轮 | 步数 | 堆MB | 该轮末 MPS 估算MB | 说明");

        for (int r = 0; r < rounds; r++) {
            // 每轮全新的初始 KV
            Tensor[] k = new Tensor[L];
            Tensor[] v = new Tensor[L];
            for (int i = 0; i < L; i++) {
                k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
                v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            }
            TensorVector prevOut = null;
            long tok = 151644L;
            for (int s = 0; s < perRound; s++) {
                Tensor idT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
                TensorVector in = new TensorVector();
                in.push_back(idT);
                for (int i = 0; i < L; i++) in.push_back(k[i]);
                for (int i = 0; i < L; i++) in.push_back(v[i]);

                TensorVector out = runner.run(in);
                Tensor[] nk = new Tensor[L];
                Tensor[] nv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    nk[i] = out.get(1 + i);
                    nv[i] = out.get(1 + L + i);
                }
                tok = out.get(0).view(new long[]{-1}).argmax().item().toLong();
                System.arraycopy(nk, 0, k, 0, L);
                System.arraycopy(nv, 0, v, 0, L);

                if (prevOut != null) {
                    try { prevOut.close(); } catch (Throwable ignore) { }
                }
                prevOut = out;
                try { in.close(); } catch (Throwable ignore) { }
                try { idT.close(); } catch (Throwable ignore) { }
            }

            // ★ 本轮结束：释放 owner + 初始 KV ★
            if (prevOut != null) {
                try { prevOut.close(); } catch (Throwable ignore) { }
                prevOut = null;
            }
            for (int i = 0; i < L; i++) {
                try { k[i].close(); } catch (Throwable ignore) { }
                try { v[i].close(); } catch (Throwable ignore) { }
            }

            // 强制 GC + 清 MPS 缓存
            System.gc();
            try { torch.emptyCache(); } catch (Throwable ignore) { }

            long heap = (Runtime.getRuntime().totalMemory()
                    - Runtime.getRuntime().freeMemory()) / 1048576;
            System.out.printf("%3d | %5d | %5d | 轮末%n", r, perRound, heap);
        }
        System.out.println("[完成] 若最后几轮堆/显存不再增长 → 无泄漏");
    }
}
