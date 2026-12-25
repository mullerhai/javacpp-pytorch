/*
 * ★ 探针 8：逐段计时，定位纯编译图生成循环的额外开销 ★
 *
 * 分段测：
 *   A) 只调 runner.run()（不做 argmax）—— 纯图执行
 *   B) runner.run() + argmax（加 logits→float + argmax + 同步）
 *   C) runner.run() + argmax + 重建输入 ids 张量
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Path;

public final class InductorTimingProbe {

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

        // 从**空** KV 开始（跟真实 prefill 一致）
        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 0, HD}, kvOpts);
        }

        double tRun = 0, tArgmax = 0, tMakeIds = 0, tOut = 0;
        long tok = 151644L;

        System.out.println("=== 逐段计时（从空 KV 开始）===");
        for (int s = 0; s < steps; s++) {
            // --- C) 构造输入 ids ---
            long ta = System.nanoTime();
            Tensor idsT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
            tMakeIds += (System.nanoTime() - ta) / 1e6;

            // --- A) 跑图 ---
            long tb = System.nanoTime();
            TensorVector in = new TensorVector();
            in.push_back(idsT);
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);
            TensorVector out = runner.run(in);
            tRun += (System.nanoTime() - tb) / 1e6;

            // --- B) argmax ---
            long tc = System.nanoTime();
            Tensor f = out.get(0).to(torch.ScalarType.Float);
            long[] a = org.bytedeco.pytorch.llm.transformers.utils.T.toLongArray(
                    f.select(1, 0).select(0, 0).argmax());
            tok = a[0];
            tArgmax += (System.nanoTime() - tc) / 1e6;

            // --- 提取 present ---
            long td = System.nanoTime();
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            k = nk;
            v = nv;
            tOut += (System.nanoTime() - td) / 1e6;

            if (s < 6 || s % 10 == 0) {
                System.out.printf("  step %2d: KVlen=%2d%n", s, k[0].size(2));
            }
        }

        System.out.println("=== 分段汇总 ===");
        System.out.printf("  跑图 run       总 %.0f ms → 平均 %.2f ms/step (%.1f tok/s)%n",
                tRun, tRun / steps, steps * 1000.0 / tRun);
        System.out.printf("  argmax         总 %.0f ms → 平均 %.2f ms/step%n",
                tArgmax, tArgmax / steps);
        System.out.printf("  构造 ids       总 %.0f ms → 平均 %.2f ms/step%n",
                tMakeIds, tMakeIds / steps);
        System.out.printf("  提取 present   总 %.0f ms → 平均 %.2f ms/step%n",
                tOut, tOut / steps);
        double total = tRun + tArgmax + tMakeIds + tOut;
        System.out.printf("  合计           总 %.0f ms → 平均 %.2f ms/step (%.1f tok/s)%n",
                total, total / steps, steps * 1000.0 / total);
        System.out.println("[完成]");
    }
}
