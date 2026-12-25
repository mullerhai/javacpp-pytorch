/*
 * ★ 探针 11：验证「输出张量没释放」导致的泄漏 ★
 *
 * 假说：runner.run() 返回的 TensorVector 里有 57 个 at::Tensor*，
 *       JavaCPP 不会自动释放它们 → 每步泄漏 57 个张量
 *       （含 56 个 KV 张量，每个 [1,8,P,128] bf16，P=30 时约 60KB）
 *       → 跑 110 题 × 80 步 = 8800 步 → 泄漏 500K 个张量
 *       → 显存爆掉 → prefill 从 423ms 涨到 91018ms → OOM (exit 137)
 *
 * 验证：跑 N 步，每步显式释放上一步的输出，看耗时是否稳定。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorLeakProbe {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 200;
        boolean release = args.length > 2
                ? ("1".equals(args[2]) || "true".equalsIgnoreCase(args[2]))
                : true;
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

        System.out.println("释放模式 = " + (release ? "显式释放输出" : "不释放（对照组）"));
        System.out.println("=== 每 20 步的平均耗时 ===");
        long tok = 151644L;
        double windowSum = 0;
        int windowN = 0;
        double[] windowAvg = new double[steps / 20 + 1];

        for (int s = 0; s < steps; s++) {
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

            windowSum += ms;
            windowN++;

            // ★ 释放上一轮不再需要的输出 ★
            if (release) {
                for (int i = 0; i < out.size(); i++) {
                    Tensor t = out.get(i);
                    if (t != null && !t.isNull()) {
                        t.close();      // 释放 JavaCPP 侧的 native 指针
                    }
                }
                out.close();
                in.close();
            }

            if (windowN == 20) {
                windowAvg[s / 20] = windowSum / windowN;
                System.out.printf("  步 %3d-%3d: 平均 %8.2f ms (%.1f tok/s)  heap=%d MB%n",
                        s - 19, s, windowSum / windowN, 20000.0 / windowSum,
                        (java.lang.Runtime.getRuntime().totalMemory()
                                - java.lang.Runtime.getRuntime().freeMemory()) / 1048576);
                windowSum = 0;
                windowN = 0;
            }
        }
        System.out.println("[完成]");
    }
}
