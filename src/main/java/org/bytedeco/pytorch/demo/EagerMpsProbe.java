/*
 * 隔离诊断：eager(MPS) vs eager(CPU) vs traced-jit(MPS) 的 logits 对比。
 *
 * 目的：确定「乱码」来自
 *   (a) MPS 本身的数值问题，还是
 *   (b) trace 出来的图被动态形状改写破坏。
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.llm.transformers.AutoModelForCausalLM;

import java.util.Arrays;

public final class EagerMpsProbe {

    public static void main(String[] args) throws Exception {
        Path2 modelDir = null;
        String dir = args.length > 0 ? args[0] : "/Volumes/helen/tools/models/Qwen__Qwen3-0.6B";

        long[] ids = {151644, 872, 198, 1782, 3069, 1207, 29, 151645, 198, 151644, 77091, 198};

        for (String dev : new String[]{"cpu", "mps"}) {
            try {
                System.out.println("=== eager device=" + dev + " ===");
                AutoModelForCausalLM.LoadOptions lopt = new AutoModelForCausalLM.LoadOptions();
                lopt.device = dev;
                AutoModelForCausalLM.Bundle bundle = AutoModelForCausalLM.fromDirectory(
                        Path2.of(dir), lopt);
                org.bytedeco.pytorch.nn.Module model = bundle.model();
                model.eval();

                Device d = new Device(dev.equals("mps")
                        ? org.bytedeco.pytorch.global.torch.DeviceType.MPS
                        : org.bytedeco.pytorch.global.torch.DeviceType.CPU);
                Tensor t = org.bytedeco.pytorch.global.torch.tensor(ids)
                        .reshape(new long[]{1, ids.length})
                        .to(d, org.bytedeco.pytorch.global.torch.ScalarType.Long);
                Tensor logits = model.forward(t);
                System.out.println("  shape=" + Arrays.toString(logits.sizes().vec().get())
                        + " dtype=" + logits.scalar_type());
                Tensor row = logits.select(1, ids.length - 1).select(0, 0);
                if (row.scalar_type() != org.bytedeco.pytorch.global.torch.ScalarType.Float) {
                    row = row.to(org.bytedeco.pytorch.global.torch.ScalarType.Float);
                }
                float[] v = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(row);
                Integer[] idx = new Integer[v.length];
                for (int i = 0; i < v.length; i++) idx[i] = i;
                Arrays.sort(idx, (a, b) -> Float.compare(v[b], v[a]));
                StringBuilder sb = new StringBuilder("  top5:");
                for (int k = 0; k < 5; k++) sb.append("  ").append(idx[k]).append("(").append(v[idx[k]]).append(")");
                System.out.println(sb);
                float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
                for (float x : v) {
                    if (x < mn) mn = x;
                    if (x > mx) mx = x;
                }
                System.out.println("  min=" + mn + " max=" + mx);
            } catch (Throwable t) {
                System.out.println("  失败: " + t.getMessage());
            }
        }
    }

    /** 避免额外 import 的小工具。 */
    static final class Path2 {
        static java.nio.file.Path of(String s) { return java.nio.file.Path.of(s); }
    }
}
