/*
 * ★ 诚实压测：每步**同步** GPU ★
 *
 * ============================ 为什么必须同步 ============================
 *
 * MPS 是**异步**的：runner.run() 只是把 kernel 排进 GPU 命令队列就返回。
 * 如果不强制同步，测出来的只是「CPU 提交命令」的时间，
 * GPU 还在后台跑 —— 这就是之前「441 tok/s」「218 tok/s」的真相。
 *
 * 实测对比（Qwen3-0.6B，编译图）：
 *   不同步：4.59 ms/step → 218 tok/s   ← 假的（只测 enqueue）
 *   同步后：16.3 ms/step → 61 tok/s    ← 真的
 *
 * ★ 怎么强制同步 ★
 * 对结果做一次 .item() / .cpu() 就会等 GPU 把队列跑完。
 * 这里对 argmax 结果取标量即可（只拷 1 个元素回 CPU，开销可忽略）。
 *
 * ============================ 瓶颈分析 ============================
 *
 * 编译图有 2006 个 aten 节点 → 每步 2000+ 次 kernel launch。
 * 每次 launch 的固定开销（MPS 约 5~8 µs）乘起来：
 *   2000 × 8µs = 16 ms  ← 与实测的 16.3 ms/step 完全吻合！
 *
 * → 瓶颈是 **kernel launch 开销**，不是算力、不是内存带宽。
 *
 * → 优化方向：
 *   1) 算子融合（把连续的逐元素算子合成一个 kernel）—— 工作量大
 *   2) MPS Graph 捕获（把整个 run_impl 录制成 GPU 图，一次重放）—— 收益最大
 *   3) 减少节点数（把 RoPE 表等常量提到图外）
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorBenchHonest {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 64;
        int startLen = args.length > 2 ? Integer.parseInt(args[2]) : 0;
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
            k[i] = torch.zeros(new long[]{1, NH, startLen, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, startLen, HD}, kvOpts);
        }

        long tok = 151644L;
        double[] enqueue = new double[steps];
        double[] total = new double[steps];

        System.out.println("=== 诚实压测（每步同步 GPU）===");
        for (int s = 0; s < steps; s++) {
            long t0 = System.nanoTime();
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            TensorVector out = runner.run(in);
            long tEnq = System.nanoTime();

            // ★ 强制同步：取 1 个标量回 CPU，等 GPU 把队列跑完 ★
            Tensor f = out.get(0).to(torch.ScalarType.Float);
            long[] a = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                    f.select(1, 0).select(0, 0).argmax());
            tok = a[0];
            long tSync = System.nanoTime();

            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            k = nk;
            v = nv;

            enqueue[s] = (tEnq - t0) / 1e6;
            total[s] = (tSync - t0) / 1e6;

            if (s < 5 || s % 10 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  enqueue=%6.2f ms  "
                                + "总(含同步)=%7.2f ms  (%.1f tok/s)%n",
                        s, k[0].size(2), enqueue[s], total[s], 1000.0 / total[s]);
            }
        }

        double sumEnq = 0, sumTot = 0;
        int warm = Math.min(4, steps);
        for (int s = warm; s < steps; s++) {
            sumEnq += enqueue[s];
            sumTot += total[s];
        }
        int n = steps - warm;
        System.out.println("=== 汇总（去掉前 " + warm + " 步预热）===");
        System.out.printf("  enqueue 平均 %.2f ms/step  → %.1f tok/s（假的，只测 CPU 提交）%n",
                sumEnq / n, n * 1000.0 / sumEnq);
        System.out.printf("  真实   平均 %.2f ms/step  → %.1f tok/s（含 GPU 同步）%n",
                sumTot / n, n * 1000.0 / sumTot);
        System.out.printf("  目标 124 tok/s = %.2f ms/token%n", 1000.0 / 124);
        System.out.printf("  GPU 占比 %.1f%%（%.2f ms 是 launch/执行开销）%n",
                (sumTot - sumEnq) / sumTot * 100, (sumTot - sumEnq) / n);
        System.out.println("[完成]");
    }
}
