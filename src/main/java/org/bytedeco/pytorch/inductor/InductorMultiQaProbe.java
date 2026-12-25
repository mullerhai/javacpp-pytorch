/*
 * ★ 探针 15：精确复现「多题 OOM」★
 *
 * 现象：110 题固定在第 21 题 OOM，MPS allocated 恒为 18.73 GiB。
 * 对比：InductorLongRun 单进程 200 步完全不 OOM。
 *
 * ★ 两者的差异 ★
 *   LongRun   : 一直跑，prevOut 每轮释放，**从不释放最后一轮**
 *   对话      : 每题 = prefill(N 步) + decode(64 步)，**每题结束释放 owner**
 *
 * 假设：每题的「最后释放」动作本身有问题（释放不完整 → 每题漏一点）。
 *
 * 算一下：18.73 GiB / 21 题 ≈ 0.89 GiB/题
 *          每题 ≈ 90 步 → 10 MB/步
 *          KV 张量总量：56 × 16头 × 50长度 × 128 × 2B ≈ 11.5 MB/步 ✓ 完全吻合！
 *
 * → **每一步的 56 个 KV 张量都泄漏了**（一个都没释放）
 *
 * 这说明 output vector 的释放**没有真正释放里面的 KV**。
 * 可能原因：JavaCPP 的 @ByRef get() 返回的是**拷贝**（refcount++），
 * Java 侧那一份副本在 GC 时才释放 → 需要 System.gc() 才回收。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorMultiQaProbe {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int questions = args.length > 1 ? Integer.parseInt(args[1]) : 25;
        int promptLen = args.length > 2 ? Integer.parseInt(args[2]) : 26;
        int genLen = args.length > 3 ? Integer.parseInt(args[3]) : 64;
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        System.out.println("题 | 步数 | 堆(MB) | 状态");
        for (int q = 0; q < questions; q++) {
            // ---- 每题重新建初始 KV ----
            Tensor[] initK = new Tensor[L];
            Tensor[] initV = new Tensor[L];
            for (int i = 0; i < L; i++) {
                initK[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
                initV[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            }
            Tensor[] k = initK.clone();
            Tensor[] v = initV.clone();
            TensorVector owner = null;

            // ---- prefill + decode ----
            long tok = 151644L;
            int steps = 0;
            try {
                for (int p = 0; p < promptLen; p++) {
                    tok = step(runner, k, v, tok, dev);
                    owner = lastOwner;
                    steps++;
                }
                for (int g = 0; g < genLen; g++) {
                    tok = step(runner, k, v, tok, dev);
                    owner = lastOwner;
                    steps++;
                }
            } catch (Throwable t) {
                System.out.printf("%3d | %5d | %6d | ★失败: %s%n", q + 1, steps,
                        heapMB(), String.valueOf(t.getMessage()).substring(0,
                                Math.min(70, String.valueOf(t.getMessage()).length())));
                return;
            }

            // ---- 本题结束：释放 ----
            for (int i = 0; i < L; i++) {
                rel(initK[i]);
                rel(initV[i]);
            }
            rel(owner);

            System.out.printf("%3d | %5d | %6d | ok%n", q + 1, steps, heapMB());
        }
        System.out.println("[完成]");
    }

    /** 上一次的 output vector（用于跨步骤传递 owner）。 */
    private static TensorVector lastOwner;

    private static long step(AOTIModelContainerRunner runner, Tensor[] k,
                             Tensor[] v, long token, Device dev) {
        Tensor idT = torch.tensor(new long[][]{{token}}).to(dev, torch.kLong());
        TensorVector in = new TensorVector();
        in.push_back(idT);
        for (int i = 0; i < k.length; i++) in.push_back(k[i]);
        for (int i = 0; i < v.length; i++) in.push_back(v[i]);

        TensorVector out = runner.run(in);
        Tensor[] nk = new Tensor[k.length];
        Tensor[] nv = new Tensor[k.length];
        for (int i = 0; i < k.length; i++) {
            nk[i] = out.get(1 + i);
            nv[i] = out.get(1 + k.length + i);
        }
        long next = out.get(0).view(new long[]{-1}).argmax().item().toLong();
        System.arraycopy(nk, 0, k, 0, k.length);
        System.arraycopy(nv, 0, v, 0, v.length);

        rel(lastOwner);
        lastOwner = out;
        rel(in);
        rel(idT);
        return next;
    }

    private static void rel(TensorVector vec) {
        if (vec == null) return;
        try { if (!vec.isNull()) vec.close(); } catch (Throwable ignore) { }
    }

    private static void rel(Tensor t) {
        if (t == null) return;
        try { if (!t.isNull()) t.close(); } catch (Throwable ignore) { }
    }

    private static int heapMB() {
        return (int) ((Runtime.getRuntime().totalMemory()
                - Runtime.getRuntime().freeMemory()) / 1048576);
    }
}
