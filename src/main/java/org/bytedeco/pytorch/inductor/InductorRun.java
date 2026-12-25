/*
 * ★ Java Inductor 产物的加载 + 推理 + 压测 ★
 *
 * 复用已经编好的 .pt2，不重新编译（编译要 6.5s + 1.5GB blob）。
 * 用法：
 *   java ... InductorRun <modelDir> <outDir> [steps]
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.inductor.AOTIModelContainerRunner;
import org.bytedeco.pytorch.inductor.AOTIModelPackageLoader;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.DeviceOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

public final class InductorRun {

    public static void main(String[] args) throws Exception {
        Path modelDir = Path.of(args.length > 0 ? args[0]
                : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B");
        Path outDir = Path.of(args.length > 1 ? args[1] : "target/inductor-out");
        int steps = args.length > 2 ? Integer.parseInt(args[2]) : 30;
        String modelName = "Qwen3InductorMps";
        Path pt2 = outDir.resolve(modelName + ".pt2");

        System.out.println("=== 1) 加载 .pt2 ===");
        long t0 = System.currentTimeMillis();
        AOTIModelPackageLoader loader = new AOTIModelPackageLoader(
                pt2.toString(), modelName, false, 1L, (byte) -1, false);
        System.out.printf("  ✓ 加载完成 (%.1f s)%n",
                (System.currentTimeMillis() - t0) / 1000.0);

        AOTIModelContainerRunner runner = loader.get_runner();

        // ---- 2. 构造输入 ----
        System.out.println("=== 2) 构造 57 输入 ===");
        final int L = 28, NH = 16, HD = 128;
        Device dev = new Device(torch.DeviceType.MPS);
        TensorOptions kvOpts = new TensorOptions(torch.kBFloat16())
                .device(new DeviceOptional(dev));

        Tensor[] ex = new Tensor[1 + 2 * L];
        ex[0] = torch.tensor(new long[][]{{0L}}).to(dev, torch.kLong());
        for (int i = 0; i < L; i++) {
            ex[1 + i] = torch.zeros(new long[]{1, NH, 8, HD}, kvOpts);
            ex[1 + L + i] = torch.zeros(new long[]{1, NH, 8, HD}, kvOpts);
        }

        // ---- 3. 推理 ----
        System.out.println("=== 3) 首次推理（预热）===");
        t0 = System.currentTimeMillis();
        TensorVector out = runner.run(toVector(ex));
        System.out.printf("  ✓ 输出 %d 个张量 (%.2f s)%n", out.size(),
                (System.currentTimeMillis() - t0) / 1000.0);
        if (out.size() > 0) {
            Tensor logits = out.get(0);
            System.out.println("    logits: " + logits.sizes() + " dtype="
                    + logits.scalar_type());
            System.out.println("    logits[0][0][0..7]: "
                    + head(logits));
        }

        // ---- 4. 压测 ----
        System.out.println("=== 4) 压测 " + steps + " 步 ===");
        long tBench = System.nanoTime();
        for (int s = 0; s < steps; s++) {
            runner.run(toVector(ex));
        }
        double ms = (System.nanoTime() - tBench) / 1e6 / steps;
        System.out.printf("  ✓ 每步 %.2f ms → %.1f tok/s%n", ms, 1000.0 / ms);
        System.out.printf("  ★ 目标 124 tok/s = %.2f ms/token%n", 1000.0 / 124);
        System.out.println("[完成]");
    }

    private static TensorVector toVector(Tensor[] ts) {
        TensorVector v = new TensorVector();
        for (Tensor t : ts) v.push_back(t);
        return v;
    }

    private static String head(Tensor logits) {
        try {
            Tensor row = logits.select(1, logits.size(1) - 1).select(0, 0);
            org.bytedeco.javacpp.FloatPointer p = row.data_ptr_float();
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < Math.min(8, p.capacity()); i++) {
                sb.append(String.format("%.4f ", p.get(i)));
            }
            return sb.toString();
        } catch (Throwable e) {
            return "(读取失败: " + e + ")";
        }
    }
}
