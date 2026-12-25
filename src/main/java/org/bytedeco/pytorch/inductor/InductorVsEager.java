/*
 * ★ 探针 10：编译图 vs eager 单步耗时对比 ★
 *
 * 目的：编译图 14.7ms/step（68 tok/s），而据记录 eager 能到 190 tok/s。
 * 如果属实，说明编译图有 3 倍的优化空间（融合 / SDPA 实现 / 拷贝）。
 *
 * 同时测量「纯图耗时」：run 之后立刻 sync（不等 argmax）。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;
import org.bytedeco.pytorch.llm.transformers.PretrainedConfig;
import org.bytedeco.pytorch.nn.Module;
import org.bytedeco.pytorch.nn.ModuleAsHelper;

import java.nio.file.Path;

public final class InductorVsEager {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path pt2 = Path.of(args.length > 1 ? args[1]
                : "/Volumes/helen/tools/inductor-out/Qwen3InductorMps.pt2");
        String modelName = pt2.getFileName().toString().replace(".pt2", "");
        int steps = args.length > 2 ? Integer.parseInt(args[2]) : 30;
        final int L = 28, NH = 16, HD = 128;

        // ---- 编译图 ----
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toAbsolutePath().toString(), modelName, false, 1L, (byte) -1, false);
        AOTIModelContainerRunner runner = loader.get_runner();
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        Tensor[] k = new Tensor[L];
        Tensor[] v = new Tensor[L];
        for (int i = 0; i < L; i++) {
            k[i] = torch.zeros(new long[]{1, NH, 32, HD}, kvOpts);
            v[i] = torch.zeros(new long[]{1, NH, 32, HD}, kvOpts);
        }

        double tRun = 0, tSync = 0;
        long tok = 151644L;
        for (int s = 0; s < steps; s++) {
            TensorVector in = new TensorVector();
            in.push_back(torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong()));
            for (int i = 0; i < L; i++) in.push_back(k[i]);
            for (int i = 0; i < L; i++) in.push_back(v[i]);
            long t0 = System.nanoTime();
            TensorVector out = runner.run(in);
            long t1 = System.nanoTime();
            // 同步：读一个小结果（触发现有队列）
            long a = out.get(0).argmax().item().toLong();
            long t2 = System.nanoTime();
            tRun += (t1 - t0) / 1e6;
            tSync += (t2 - t1) / 1e6;
            tok = a;
            Tensor[] nk = new Tensor[L];
            Tensor[] nv = new Tensor[L];
            for (int i = 0; i < L; i++) {
                nk[i] = out.get(1 + i);
                nv[i] = out.get(1 + L + i);
            }
            System.arraycopy(nk, 0, k, 0, L);
            System.arraycopy(nv, 0, v, 0, L);
        }
        double warm = steps - 5;
        System.out.println("=== 编译图 ===");
        System.out.printf("  run(发射)   = %.2f ms%n", (tRun - tRun * 5 / steps) / warm);
        System.out.printf("  同步+argmax = %.2f ms%n", (tSync - tSync * 5 / steps) / warm);
        System.out.printf("  真实每步   = %.2f ms → %.1f tok/s%n",
                (tRun + tSync - (tRun + tSync) * 5 / steps) / warm,
                warm * 1000.0 / ((tRun + tSync - (tRun + tSync) * 5 / steps) / warm));

        // ---- eager 对照 ----
        System.out.println("=== eager 对照（加载权重）===");
        AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
        lopt.device = "mps";
        AutoModelForCausalLM.Bundle bundle =
                AutoModelForCausalLM.fromDirectory(modelDir, lopt);
        Module model = bundle.model();
        model.eval();
        ModuleAsHelper.remember(model);
        final Module typed = ModuleAsHelper.recoverTyped(model);

        // eager 的缓存长度 32
        Tensor[] ek = new Tensor[L];
        Tensor[] ev = new Tensor[L];
        for (int i = 0; i < L; i++) {
            ek[i] = torch.zeros(new long[]{1, NH, 32, HD}, kvOpts);
            ev[i] = torch.zeros(new long[]{1, NH, 32, HD}, kvOpts);
        }
        double tEager = 0;
        for (int s = 0; s < steps; s++) {
            Tensor idT = torch.tensor(new long[][]{{tok}}).to(dev, torch.kLong());
            long t0 = System.nanoTime();
            org.bytedeco.pytorch.llm.transformers.modeling.CachedForwardResult r =
                    ((org.bytedeco.pytorch.llm.transformers.modeling.Qwen3ForCausalLM) typed)
                            .forwardCached(idT, 32L, ek, ev);
            long a = r.logits().argmax().item().toLong();
            tEager += (System.nanoTime() - t0) / 1e6;
            tok = a;
            // eager 的 newK 只有新算的部分 → 需要自己 cat
            for (int i = 0; i < L; i++) {
                ek[i] = torch.cat(new TensorVector(ek[i], r.newKs[i]), 2);
                ev[i] = torch.cat(new TensorVector(ev[i], r.newVs[i]), 2);
            }
        }
        System.out.printf("  eager 每步 = %.2f ms → %.1f tok/s%n",
                (tEager - tEager * 5 / steps) / warm,
                warm * 1000.0 / ((tEager - tEager * 5 / steps) / warm));
        System.out.println("[完成]");
    }
}
