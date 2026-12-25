/*
 * ★ 探针 9：诚实的同步计时 + argmax 路径优化 ★
 *
 * ★ 之前的测速都是错的 ★
 * runner.run() 是**异步**的（GPU 上还在跑），Java 侧立刻返回。
 * 所以「graph=1.6ms」只是**发射时间**，不是 GPU 真实耗时。
 * 真正的 GPU 耗时藏在后面的 D2H 同步里（argmax 读到结果那一刻才 wait）。
 *
 * 所以之前 InductorE2E 报的「540 tok/s」是虚的 —— 它测的是「发射 1 个 kernel」的耗时。
 *
 * ★ 优化方向 ★
 * argmax 路径做了三件多余的事：
 *   1. .to(Float)      → 把 151936 个 bf16 转成 float32（多 608KB 中间张量 + 一个 kernel）
 *   2. .select(1,0)    → 又一次索引
 *   3. .select(0,0)    → 又一次索引
 *   4. T.toLongArray() → D2H 拷贝
 *
 * 改成：直接对 bf16 做 argmax（省掉转换），再一次性取回 0 维结果。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorSyncProfile {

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

        double tA = 0, tB = 0, tGraphWait = 0;
        long tok = 151644L;

        for (int s = 0; s < steps; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);

            // ---- 变体 A：现在的做法（转 float + 两次 select + toLongArray）----
            long t1 = System.nanoTime();
            Tensor fA = out.get(0).to(torch.ScalarType.Float);
            long aA = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                    fA.select(1, 0).select(0, 0).argmax())[0];
            double aMs = (System.nanoTime() - t1) / 1e6;

            // ---- 变体 B：直接 bf16 argmax（省掉转换）----
            long t2 = System.nanoTime();
            long aB = out.get(0).argmax().item().toLong();
            double bMs = (System.nanoTime() - t2) / 1e6;

            // ---- 纯 graph 等待（只同步，不做 argmax）----
            long t3 = System.nanoTime();
            out.get(0).sum().item();          // 强制等 GPU 完成
            double gWaitMs = (System.nanoTime() - t3) / 1e6;

            tA += aMs; tB += bMs; tGraphWait += gWaitMs;
            tok = aB;

            if (s < 5 || s % 10 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  A(转float+argmax)=%.2f  "
                                + "B(bf16 argmax)=%.2f  graphWait=%.2f ms%n",
                        s, k[0].size(2), aMs, bMs, gWaitMs);
            }

            // 更新 KV
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);
        }

        System.out.println("=== 平均（去掉前 3 步预热）===");
        int warm = Math.max(1, steps - 3);
        System.out.printf("  变体A (转float + select + toLongArray): %.2f ms%n",
                (tA - tA * 3.0 / steps) / (warm - 1));
        System.out.printf("  变体B (bf16 argmax + item)          : %.2f ms%n",
                (tB - tB * 3.0 / steps) / (warm - 1));
        System.out.printf("  graph 纯等待 (sum+item)              : %.2f ms%n",
                (tGraphWait - tGraphWait * 3.0 / steps) / (warm - 1));
        System.out.println("[完成]");
    }
}
