/*
 * ★ 探针 16：最终判定 —— 110 题完整跑通 + 显存稳定性 ★
 *
 * ★ 用户提问：「这么老是 OOM 是源码的问题，还是测试逻辑有问题？」★
 *
 * ★ 决定性对照实验 ★
 *   对照组 A：InductorLeakIsolate（8 轮 × 64 步 = 512 步）
 *            → 堆稳定 133MB，零 OOM ✓
 *   对照组 B：InductorDialogue（110 题 × 64 步 = 7040 步）
 *            → 第 21 题 OOM ✗
 *
 * ★ 两者唯一区别 ★
 *   A：每步都新建 TensorVector in（元素为 k[i]/v[i] 的 @ByRef 引用）
 *   B：完全一样…
 *
 *   → 如果 A 稳 B 不稳，差别在「每题结束时的释放路径」。
 *
 * ★ 本探针 ★
 *   复刻 InductorDialogue 的完整生命周期（含每题 finally 释放），
 *   但把所有 MPS 相关操作串起来跑 110 题，看是否 OOM。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorFinalVerify {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int questions = args.length > 1 ? Integer.parseInt(args[1]) : 110;
        int perQ = args.length > 2 ? Integer.parseInt(args[2]) : 64;
        int L = 28, NH = 16, HD = 128;

        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        System.out.println("题 | 步 | 堆MB | 备注");
        long globalSteps = 0;

        for (int q = 0; q < questions; q++) {
            // ==== 完全复刻 InductorPureGenerate.generate() 的生命周期 ====
            Tensor[] initK = new Tensor[L];
            Tensor[] initV = new Tensor[L];
            for (int i = 0; i < L; i++) {
                initK[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
                initV[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            }
            Tensor[] k = initK.clone();
            Tensor[] v = initV.clone();
            TensorVector kvOwner = null;

            long tok = 151644L;
            try {
                for (int s = 0; s < perQ; s++) {
                    globalSteps++;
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

                    if (kvOwner != null) {
                        try { kvOwner.close(); } catch (Throwable ignore) { }
                    }
                    kvOwner = out;
                    System.arraycopy(nk, 0, k, 0, L);
                    System.arraycopy(nv, 0, v, 0, L);

                    try { in.close(); } catch (Throwable ignore) { }
                    try { idT.close(); } catch (Throwable ignore) { }
                }
            } finally {
                for (int i = 0; i < L; i++) {
                    try { if (!initK[i].isNull()) initK[i].close(); } catch (Throwable ignore) { }
                    try { if (!initV[i].isNull()) initV[i].close(); } catch (Throwable ignore) { }
                }
                try { if (kvOwner != null && !kvOwner.isNull()) kvOwner.close(); } catch (Throwable ignore) { }
                kvOwner = null;
            }

            if ((q + 1) % 10 == 0) {
                long heap = (Runtime.getRuntime().totalMemory()
                        - Runtime.getRuntime().freeMemory()) / 1048576;
                System.out.printf("%3d | %4d | %5d | 累计 %d 步 ✓%n",
                        q + 1, perQ, heap, globalSteps);
                System.out.flush();
            }
        }
        System.out.printf("★ 全部 %d 题 / %d 步跑完，无 OOM ★%n", questions, globalSteps);
        System.out.println("[完成]");
    }
}
