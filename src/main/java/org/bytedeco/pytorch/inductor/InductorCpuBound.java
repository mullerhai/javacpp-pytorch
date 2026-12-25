/*
 * ★ 探针 10：CPU 时间 vs 墙钟时间（判断是否 CPU-bound）★
 *
 * 如果 user+sys CPU 时间 ≈ 墙钟时间 → **CPU bound**（dispatcher 开销）
 * 如果 CPU 时间 << 墙钟时间 → **GPU bound**（kernel 执行）
 *
 * ★ 关键怀疑 ★
 * 图里 2006 个节点里有大量走 dispatcher（callBoxed）路径的：
 *   56 sub + 28 sdpa + 56 slice + 56 contiguous + 28 silu + ...
 * callBoxed 要：打包 StableIValue（堆分配）→ 查 schema → 调用 → 解包
 * 每步 ~200 次 × 几十 µs = 好几 ms 的**纯 CPU** 开销。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorCpuBound {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 40;
        int L = 28, NH = 16, HD = 128;

        AOTIModelContainerRunner runner = AOTIPackageLoader.load(pt2.toAbsolutePath().toString(), modelName);
        
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
        }

        long tok = 151644L;
        for (int s = 0; s < steps; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long wall0 = System.nanoTime();
            long cpu0 = cpuTime();
            TensorVector out = runner.run(in);
            long next = argmaxLast(out.get(0));
            double wall = (System.nanoTime() - wall0) / 1e6;
            double cpu = (cpuTime() - cpu0) / 1e6;

            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);
            tok = next;

            if (s < 5 || s % 10 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  wall=%7.2f ms  cpu=%7.2f ms  "
                                + "(CPU占 %.0f%%)%n",
                        s, k[0].size(2), wall, cpu, 100.0 * cpu / wall);
            }
        }
        System.out.println("[完成]");
    }

    /** 取当前进程的 user+sys CPU 时间（纳秒）。 */
    private static long cpuTime() {
        try {
            java.lang.management.OperatingSystemMXBean os =
                    java.lang.management.ManagementFactory.getOperatingSystemMXBean();
            // com.sun.management.OperatingSystemMXBean 有 getProcessCpuTime()
            if (os instanceof com.sun.management.OperatingSystemMXBean) {
                long t = ((com.sun.management.OperatingSystemMXBean) os).getProcessCpuTime();
                if (t > 0) {
                    return t;
                }
            }
        } catch (Throwable ignore) {
            // ignore
        }
        return 0;
    }

    private static long argmaxLast(Tensor logits) {
        Tensor flat = logits.dim() == 3 ? logits.view(new long[]{-1}) : logits;
        return flat.argmax().item().toLong();
    }
}
