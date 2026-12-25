/*
 * ★ 探针 8：分解每步耗时（graph / argmax / 分配）★
 *
 * bench 里测到 graph 本体只要 4.6ms，但对话里是 17.9ms/token。
 * 差值应该在 Java 侧：argmax（含 D2H 同步）+ 张量分配。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorStepProfile {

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

        double tGraph = 0, tArgmax = 0, tAlloc = 0, tCopy = 0;
        long tok = 151644L;
        int n = steps;

        for (int s = 0; s < n; s++) {
            // ---- 分配输入 token 张量 ----
            long a0 = System.nanoTime();
            Tensor idT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
            double allocMs = (System.nanoTime() - a0) / 1e6;

            TensorVector in = new TensorVector();
            in.push_back(idT);
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            double gMs = (System.nanoTime() - t0) / 1e6;

            // ---- argmax（含 D2H 同步）----
            long t1 = System.nanoTime();
            Tensor f = out.get(0).to(torch.ScalarType.Float);
            Tensor last = f.select(1, 0).select(0, 0);
            long[] a = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                    last.argmax());
            double argMs = (System.nanoTime() - t1) / 1e6;

            // ---- 拷贝 present 输出 ----
            long t2 = System.nanoTime();
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);
            double copyMs = (System.nanoTime() - t2) / 1e6;

            tAlloc += allocMs; tGraph += gMs; tArgmax += argMs; tCopy += copyMs;
            tok = a[0];

            if (s < 5 || s % 10 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  alloc=%.2f graph=%.2f "
                                + "argmax=%.2f copy=%.2f  合计=%.2f ms%n",
                        s, k[0].size(2), allocMs, gMs, argMs, copyMs,
                        allocMs + gMs + argMs + copyMs);
            }
        }

        System.out.println("=== 平均分解 ===");
        System.out.printf("  分配 token 张量 : %.2f ms%n", tAlloc / n);
        System.out.printf("  编译图本体     : %.2f ms  (%.1f tok/s)%n",
                tGraph / n, n * 1000.0 / tGraph);
        System.out.printf("  argmax+D2H     : %.2f ms  ★主要开销★%n", tArgmax / n);
        System.out.printf("  拷贝 present   : %.2f ms%n", tCopy / n);
        double total = (tAlloc + tGraph + tArgmax + tCopy) / n;
        System.out.printf("  合计           : %.2f ms  (%.1f tok/s)%n",
                total, 1000.0 / total);
        System.out.println("[完成]");
    }
}
