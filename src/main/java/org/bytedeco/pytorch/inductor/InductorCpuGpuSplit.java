/*
 * ★ 探针 10：区分「CPU 派发开销」vs「GPU 计算耗时」★
 *
 * 假设：生成图有 2006 个节点 → 每步约 576 次 ATen 调用（481 原生 + 95 dispatcher）。
 * 在 MPS 上每次 kernel launch 有 5~20µs 的 CPU 派发开销 →
 *   576 × 20µs ≈ 11.5 ms  ← 正好接近实测的 14.68 ms/step
 *
 * 所以瓶颈很可能不是 GPU 算得慢，而是 **op 数量太多**（没有 kernel 融合）。
 *
 * 验证方法：
 *   1. 测 run() 的纯 CPU 时间（不 sync）→ 发射开销
 *   2. 测 sync 之后的总时间     → 真实耗时
 *   3. 差值 = GPU 计算时间
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorCpuGpuSplit {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 30;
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
            k[i] = torch.zeros(new long[]{1, NH, 30, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 30, HD}, kvOpts);
        }

        double tEmit = 0, tSync = 0, tTotal = 0;
        long tok = 151644L;
        int n = steps;

        for (int s = 0; s < n; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            long t1 = System.nanoTime();

            // 同步：读一个标量，逼 GPU 跑完
            long nextTok = out.get(0).argmax().item().toLong();
            long t2 = System.nanoTime();

            double emit = (t1 - t0) / 1e6;
            double sync = (t2 - t1) / 1e6;
            tEmit += emit; tSync += sync; tTotal += (t2 - t0) / 1e6;
            tok = nextTok;

            if (s < 5 || s % 10 == 0) {
                System.out.printf("  step %3d: 发射(CPU)=%6.2f ms  同步(GPU)=%6.2f ms  "
                                + "合计=%6.2f ms  (%.1f tok/s)%n",
                        s, emit, sync, emit + sync, 1000.0 / (emit + sync));
            }

            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);
        }

        System.out.println("=== 平均（去掉前 3 步）===");
        double m = n - 3;
        System.out.printf("  CPU 派发(发射)  : %.2f ms  → 这是**CPU 侧**开销%n",
                (tEmit - tEmit * 3.0 / n) / m);
        System.out.printf("  GPU 等待(同步)  : %.2f ms  → 这是**GPU 计算**耗时%n",
                (tSync - tSync * 3.0 / n) / m);
        System.out.printf("  合计            : %.2f ms  (%.1f tok/s)%n",
                (tTotal - tTotal * 3.0 / n) / m,
                m * 1000.0 / (tTotal - tTotal * 3.0 / n));
        System.out.printf("  CPU 占比        : %.0f%%%n",
                100.0 * (tEmit - tEmit * 3.0 / n) / (tTotal - tTotal * 3.0 / n));
        System.out.println("[完成]");
    }
}
