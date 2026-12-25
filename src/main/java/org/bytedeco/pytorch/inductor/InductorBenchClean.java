/*
 * ★ 干净的压测（多轮重复取最优 + 中位数）★
 *
 * ★ 为什么要多轮 ★
 * 单轮测量会被系统噪声（其它 java 进程、ANE 编译器、负载）严重干扰。
 * 实测同一份代码单轮 14.7ms vs 26.4ms —— 差 1.8 倍。
 * 多轮取中位数才可信。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;
import java.util.Arrays;

public final class InductorBenchClean {

    public static void main(String[] args) throws Exception {
        Path pt2 = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 1 ? Integer.parseInt(args[1]) : 50;
        int rounds = args.length > 2 ? Integer.parseInt(args[2]) : 5;
        int L = 28, NH = 16, HD = 128;

        AOTIModelContainerRunner runner = AOTIPackageLoader.load(pt2.toAbsolutePath().toString(), modelName);
        
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        double[] roundMs = new double[rounds];
        double[] roundTps = new double[rounds];

        for (int r = 0; r < rounds; r++) {
            Tensor[] k = new Tensor[L];
            Tensor[] v = new Tensor[L];
            for (int i = 0; i < L; i++) {
                k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
                v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            }
            long tok = 151644L;
            double[] ms = new double[steps];
            for (int s = 0; s < steps; s++) {
                TensorVector in = new TensorVector();
                in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
                for (int i = 0; i < L; i++) in.push_back(k[i]);
                for (int i = 0; i < L; i++) in.push_back(v[i]);

                long t0 = System.nanoTime();
                TensorVector out = runner.run(in);
                long next = argmaxLast(out.get(0));   // 强制同步
                ms[s] = (System.nanoTime() - t0) / 1e6;

                Tensor[] nk = new Tensor[L];
                Tensor[] nv = new Tensor[L];
                for (int i = 0; i < L; i++) {
                    nk[i] = out.get(1 + i);
                    nv[i] = out.get(1 + L + i);
                }
                System.arraycopy(nk, 0, k, 0, L);
                System.arraycopy(nv, 0, v, 0, L);
                tok = next;
            }
            // 去掉前 5 步预热
            double sum = 0;
            int n = 0;
            for (int s = 5; s < steps; s++) { sum += ms[s]; n++; }
            roundMs[r] = sum / n;
            roundTps[r] = 1000.0 / roundMs[r];
            System.out.printf("  第 %d 轮: %.2f ms/step → %.1f tok/s%n",
                    r + 1, roundMs[r], roundTps[r]);
        }

        double[] sorted = roundTps.clone();
        Arrays.sort(sorted);
        double median = sorted[sorted.length / 2];
        double best = sorted[sorted.length - 1];
        System.out.println("=== 汇总 ===");
        System.out.printf("  中位数: %.1f tok/s (%.2f ms/step)%n", median, 1000.0 / median);
        System.out.printf("  最优:   %.1f tok/s (%.2f ms/step)%n", best, 1000.0 / best);
        System.out.printf("  目标 124 tok/s = %.2f ms/token → %s%n",
                1000.0 / 124, median >= 124 ? "✓ 达标" : "✗ 未达标");
        System.out.println("[完成]");
    }

    private static long argmaxLast(Tensor logits) {
        Tensor flat = logits.dim() == 3 ? logits.view(new long[]{-1}) : logits;
        return flat.argmax().item().toLong();
    }
}
