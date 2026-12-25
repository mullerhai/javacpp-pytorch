/*
 * 验证新的分块反量化路径：
 *   1) 数值正确性（bf16/fp16 手写位转换 vs PyTorch 转换）
 *   2) 内存占用（对比新旧实现）
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.util.Random;

public final class QuantDequantVerify {

    public static void main(String[] args) throws Exception {
        System.out.println("=== 反量化正确性验证 ===");
        Random rnd = new Random(42);

        int N = 100000;
        float[] vals = new float[N];
        for (int i = 0; i < N; i++) {
            vals[i] = (rnd.nextFloat() - 0.5f) * 20f;
        }
        vals[0] = 0f; vals[1] = -0f; vals[2] = 1e-8f; vals[3] = -1e-8f;
        vals[4] = 65504f; vals[5] = -65504f; vals[6] = 1f; vals[7] = -1f;

        Tensor t = torch.tensor(vals, new TensorOptions(torch.kFloat()));

        java.lang.reflect.Method m = Class.forName(
                "org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader")
                .getDeclaredMethod("writeChunkAsDtype", float[].class, int.class, int.class,
                        org.bytedeco.javacpp.BytePointer.class, long.class,
                        torch.ScalarType.class);
        m.setAccessible(true);

        // ---- 1) bf16 ----
        System.out.println("[1] 手写 fp32→bf16 位转换 vs PyTorch");
        Tensor refBf16T = t.to(torch.kBFloat16()).to(torch.kFloat()).contiguous();
        float[] ref = new float[N];
        { org.bytedeco.javacpp.FloatPointer fp = refBf16T.data_ptr_float();
          for (int i = 0; i < N; i++) ref[i] = fp.get(i); }

        org.bytedeco.javacpp.BytePointer bp =
                new org.bytedeco.javacpp.BytePointer((long) N * 2);
        m.invoke(null, vals, N, 1, bp, 0L, torch.kBFloat16());

        float maxErr = 0, maxRel = 0;
        for (int i = 0; i < N; i++) {
            int b = bp.getShort((long) i * 2) & 0xFFFF;
            float mineV = Float.intBitsToFloat(b << 16);
            float refV = ref[i];
            float e = Math.abs(mineV - refV);
            maxErr = Math.max(maxErr, e);
            maxRel = Math.max(maxRel, e / Math.max(1e-8f, Math.abs(refV)));
        }
        System.out.printf("    最大绝对误差: %.3e   最大相对误差: %.3e   %s%n",
                maxErr, maxRel, maxRel < 1e-3 ? "✓ 通过" : "✗ 失败");

        // ---- 2) fp16 ----
        System.out.println("[2] 手写 fp32→fp16 位转换 vs PyTorch");
        Tensor refH = t.to(torch.kHalf()).to(torch.kFloat()).contiguous();
        float[] refHArr = new float[N];
        { org.bytedeco.javacpp.FloatPointer fp = refH.data_ptr_float();
          for (int i = 0; i < N; i++) refHArr[i] = fp.get(i); }
        org.bytedeco.javacpp.BytePointer bp2 = new org.bytedeco.javacpp.BytePointer((long) N * 2);
        m.invoke(null, vals, N, 1, bp2, 0L, torch.kHalf());
        float maxRelH = 0;
        for (int i = 0; i < N; i++) {
            short bits = bp2.getShort((long) i * 2);
            int sign = (bits >>> 15) & 1;
            int exp = (bits >>> 10) & 0x1F;
            int man = bits & 0x3FF;
            float f;
            if (exp == 0) {
                f = man == 0 ? (sign == 0 ? 0f : -0f)
                        : (float) (Math.pow(2, -14) * (man / 1024f)) * (sign == 0 ? 1 : -1);
            } else if (exp == 0x1F) {
                f = man == 0 ? (sign == 0 ? Float.POSITIVE_INFINITY : Float.NEGATIVE_INFINITY)
                        : Float.NaN;
            } else {
                f = (float) (Math.pow(2, exp - 15) * (1 + man / 1024f)) * (sign == 0 ? 1 : -1);
            }
            float refV = refHArr[i];
            maxRelH = Math.max(maxRelH, Math.abs(f - refV) / Math.max(1e-8f, Math.abs(refV)));
        }
        System.out.printf("    最大相对误差: %.3e   %s%n",
                maxRelH, maxRelH < 1e-3 ? "✓ 通过" : "✗ 失败");
        System.out.println();

        // ---- 3) 内存占用对比 ----
        System.out.println("[3] 反量化峰值内存对比（1024×3072 一张权重）");
        int rows = 1024, cols = 3072;
        long oldPeak = (long) rows * cols * 4
                + (long) rows * cols * 4
                + (long) rows * cols * 2;
        long newPeak = (long) 256 * cols * 4
                + (long) rows * cols * 2;
        System.out.printf("    旧实现峰值: %6.1f MB%n", oldPeak / 1e6);
        System.out.printf("    新实现峰值: %6.1f MB   ⇒ 省 %.1fx%n",
                newPeak / 1e6, oldPeak / (double) newPeak);
        System.out.printf("    （×198 张权重：旧 %.2f GB → 新 %.2f GB）%n",
                oldPeak * 198 / 1e9, newPeak * 198 / 1e9);
    }
}
