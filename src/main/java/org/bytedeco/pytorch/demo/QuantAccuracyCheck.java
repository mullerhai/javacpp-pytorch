/*
 * 量化模型正确性验证：反量化后的权重 vs 原始权重的数值误差。
 *
 * <p><b>这是量化方案的第一道关卡</b>：如果反量化出来的权重跟原始权重
 * 差太多，后面的命中率测试就没有意义（因为模型已经坏了）。</p>
 *
 * <p>用法：<code>QuantAccuracyCheck &lt;原模型目录&gt; &lt;量化模型目录&gt;</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.data.safetensors.LoadOptions;
import org.bytedeco.pytorch.data.safetensors.SafeTensors;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.llm.quantization.GroupQuantizer;
import org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader;

import java.io.File;
import java.util.LinkedHashMap;
import java.util.Map;

public final class QuantAccuracyCheck {

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.out.println("用法: QuantAccuracyCheck <原模型目录> <量化模型目录>");
            System.exit(1);
        }
        File orig = new File(args[0], "model.safetensors");
        File quant = new File(args[1], "model.safetensors");

        System.out.println("=== 量化精度验证 ===");
        System.out.println("  原始: " + orig);
        System.out.println("  量化: " + quant);

        // ---- 读原始权重 ----
        Map<String, Tensor> origW = SafeTensors.loadFile(orig, LoadOptions.weightsOnlyLoad());
        System.out.println("  原始张量数: " + origW.size());

        // ---- 反量化 ----
        Device cpu = new Device(torch.kCPU());
        long t0 = System.nanoTime();
        QuantizedWeightLoader.Result res =
                QuantizedWeightLoader.load(quant, cpu, torch.kFloat());
        System.out.printf("  反量化耗时: %.1f s%n", (System.nanoTime() - t0) / 1e9);

        // ---- 逐个对比 ----
        int compared = 0;
        double worstRel = 0;
        String worstName = "";
        double sumRel = 0;

        for (Map.Entry<String, Tensor> e : res.dequantized.entrySet()) {
            String name = e.getKey();
            Tensor o = origW.get(name);
            if (o == null || !o.defined()) continue;
            Tensor d = e.getValue();
            if (!o.defined() || o.numel() != d.numel()) continue;

            Tensor of = o.to(torch.kFloat()).cpu().contiguous();
            Tensor df = d.to(torch.kFloat()).cpu().contiguous();
            org.bytedeco.javacpp.FloatPointer op = of.data_ptr_float();
            org.bytedeco.javacpp.FloatPointer dp = df.data_ptr_float();
            int n = (int) o.numel();

            double sumSqErr = 0, sumSqRef = 0;
            for (int i = 0; i < n; i++) {
                double diff = dp.get(i) - op.get(i);
                sumSqErr += diff * diff;
                sumSqRef += (double) op.get(i) * op.get(i);
            }
            double rel = Math.sqrt(sumSqErr / Math.max(1e-20, sumSqRef));
            sumRel += rel;
            if (rel > worstRel) {
                worstRel = rel;
                worstName = name;
            }
            compared++;
        }

        System.out.println();
        System.out.printf("  对比张量数: %d%n", compared);
        System.out.printf("  平均相对 RMS 误差: %.4f%n", compared > 0 ? sumRel / compared : 0);
        System.out.printf("  最差: %s  相对 RMS 误差 %.4f%n", worstName, worstRel);
        System.out.println();
        System.out.println("  参考判据: int8 < 0.02 优秀 | int4 < 0.06 可接受 | > 0.10 说明量化方案有问题");
    }
}
