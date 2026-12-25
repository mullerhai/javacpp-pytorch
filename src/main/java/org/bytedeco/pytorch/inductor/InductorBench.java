/*
 * ★ 纯编译图 decode 基准（不加载 eager 模型，排除内存干扰）★
 *
 * 目的：测量编译图在 KV 长度增长时的**每步耗时曲线**，
 * 判断是 O(n)（cat 拷贝历史导致）还是无规律抖动（内存/GC 压力）。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorBench {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 64;
        int startLen = args.length > 2 ? Integer.parseInt(args[2]) : 30;
        int L = 28, NH = 16, HD = 128;

        AOTIModelContainerRunner runner = AOTIPackageLoader.load(pt2.toAbsolutePath().toString(), modelName);
        

        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        // 起始 KV 长度
        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, startLen, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, startLen, HD}, kvOpts);
        }

        long tok = 151644L;
        double[] ms = new double[steps];
        System.out.println("=== 每步耗时曲线（KV 长度应逐步 +1）===");
        for (int s = 0; s < steps; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);

            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            // ★ 强制同步 ★
            // runner.run() 是异步的（GPU 上还在跑），Java 侧立刻返回。
            // 不做同步的话，测到的只是「发射耗时」，不是真实吞吐。
            // argmax 的 .item() 会读回结果，天然触发同步。
            long nextTok = argmaxLast(out.get(0));
            ms[s] = (System.nanoTime() - t0) / 1e6;

            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            k = nk;
            v = nv;
            tok = nextTok;

            if (s < 8 || s % 8 == 0) {
                System.out.printf("  step %3d: KVlen=%3d  %7.2f ms  (%.1f tok/s)%n",
                        s, k[0].size(2), ms[s], 1000.0 / ms[s]);
            }
        }

        // 统计
        double warm = 0;
        int warmN = 0;
        for (int s = 0; s < steps; s++) {
            if (s >= 4) { warm += ms[s]; warmN++; }
        }
        System.out.printf("=== 汇总（去掉前 4 步预热）===%n");
        System.out.printf("  平均 %.2f ms/step → %.1f tok/s%n",
                warm / warmN, warmN * 1000.0 / warm);
        System.out.printf("  目标 124 tok/s = %.2f ms/token%n", 1000.0 / 124);

        // 前 10 步 vs 后 10 步对比（看是否 O(n)）
        double first = 0, last = 0;
        for (int s = 0; s < 10; s++) first += ms[s];
        for (int s = steps - 10; s < steps; s++) last += ms[s];
        System.out.printf("  前 10 步平均 %.2f ms，后 10 步平均 %.2f ms（比值 %.2fx）%n",
                first / 10, last / 10, last / first);
        System.out.println("[完成]");
    }

    private static long argmaxLast(Tensor logits) {
        Tensor flat = logits.dim() == 3
                ? logits.view(new long[]{-1})
                : logits;
        return flat.argmax().item().toLong();
    }
}
