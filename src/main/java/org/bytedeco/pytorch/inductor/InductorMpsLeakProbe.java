/*
 * ★ 探针 13：精确定位 MPS 显存泄漏 ★
 *
 * 现象：Java 堆稳定在 320MB，但 MPS allocated 涨到 18.73 GiB → OOM。
 * → 泄漏在 native MPS 分配器，不是 Java 侧。
 *
 * 逐项排查：
 *   1. 每步后查 torch.mps.current_allocated_memory()
 *   2. 单独跑图不做 argmax，看是不是图本身泄漏
 *   3. 关闭 output vector 后看内存是否回落
 */
package org.bytedeco.pytorch.inductor;
import org.bytedeco.pytorch.c10.*;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorMpsLeakProbe {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 40;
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

        System.out.printf("起始 MPS 显存: %.1f MB%n", mpsAllocMB());
        System.out.println("步 | MPS显存(MB) | 增量(MB) | KVlen");

        TensorVector prevOut = null;
        double lastAlloc = mpsAllocMB();
        long tok = 151644L;

        for (int s = 0; s < steps; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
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

            // ---- 释放上一轮的 output vector ----
            if (prevOut != null) {
                try { prevOut.close(); } catch (Throwable ignore) { }
            }
            prevOut = out;

            // 释放输入容器（元素由 prevOut 管）
            try { in.close(); } catch (Throwable ignore) { }

            double alloc = mpsAllocMB();
            if (s < 6 || s % 5 == 0) {
                System.out.printf("%3d | %11.1f | %9.1f | %d%n",
                        s, alloc, alloc - lastAlloc, k[0].size(2));
            }
            lastAlloc = alloc;
        }

        System.out.printf("结束 MPS 显存: %.1f MB（净增 %.1f MB / %d 步 = %.2f MB/步）%n",
                mpsAllocMB(), mpsAllocMB() - lastAlloc, steps,
                (mpsAllocMB() - lastAlloc) / steps);
        System.out.println("[完成]");
    }

    /** 查 MPS 已分配显存（MB）。 */
    private static double mpsAllocMB() {
        try {
            org.bytedeco.pytorch.cuda.DeviceStats st =
                    torch.getDeviceStats((byte) 0);
            if (st != null && !st.isNull()) {
                org.bytedeco.pytorch.c10.Stat s = st.allocated_bytes();
                return s.allocated() / 1048576.0;
            }
            return -1;
        } catch (Throwable t) {
            return -1;
        }
    }
}
