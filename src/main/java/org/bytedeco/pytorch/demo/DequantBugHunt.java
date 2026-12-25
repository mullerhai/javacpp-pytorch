/*
 * 定位新的分块反量化路径的 bug。
 *
 * <p>症状：新路径反量化出来的权重相对 RMS = 4e38（完全是垃圾），
 * 而旧路径（{@code dequantizeCpu}）是 0.0043（正常）。</p>
 *
 * <p>逐步对比两条路径的输出，找出第一个产生差异的环节：</p>
 * <ol>
 *   <li>量化值读取（int8 字节 / int4 半字节）；</li>
 *   <li>scale 读取；</li>
 *   <li>fp32 乘法；</li>
 *   <li>写目标 dtype（bf16）；</li>
 *   <li>{@code from_blob} 读回。</li>
 * </ol>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;

import java.lang.reflect.Method;

public final class DequantBugHunt {

    public static void main(String[] args) throws Exception {
        // ---- 构造一小块量化数据（int8, group=4）----
        int rows = 3, cols = 8, nGroups = 2, g = 4;
        byte[] qBytes = new byte[rows * cols];
        float[] scales = new float[rows * nGroups];
        for (int i = 0; i < qBytes.length; i++) qBytes[i] = (byte) (i * 3 - 20);
        for (int i = 0; i < scales.length; i++) scales[i] = 0.01f * (i + 1);

        Tensor q = torch.tensor(qBytes, new TensorOptions(torch.kByte()));
        Tensor s = torch.tensor(scales, new TensorOptions(torch.kFloat()));

        System.out.println("=== 分块反量化 bug 定位 ===");
        System.out.println("  量化值 (int8): ");
        for (int i = 0; i < qBytes.length; i++) {
            System.out.printf("%4d ", qBytes[i]);
        }
        System.out.println("\n  scale: ");
        for (float v : scales) System.out.printf("%.4f ", v);
        System.out.println();

        // ---- 旧路径（dequantizeCpu，反射调用）----
        Class<?> cls = Class.forName(
                "org.bytedeco.pytorch.llm.transformers.loading.QuantizedWeightLoader");
        Method old = cls.getDeclaredMethod("dequantizeCpu", Tensor.class, Tensor.class,
                org.bytedeco.pytorch.llm.quantization.GroupQuantizer.Scheme.class,
                int.class, int.class, int.class, int.class);
        old.setAccessible(true);
        float[] ref = (float[]) old.invoke(null, q, s,
                org.bytedeco.pytorch.llm.quantization.GroupQuantizer.Scheme.INT8,
                rows, cols, nGroups, g);

        System.out.println("  旧路径结果:");
        for (float v : ref) System.out.printf("%8.4f ", v);
        System.out.println();

        // ---- 新路径（dequantizeToDevice）----
        Method neu = cls.getDeclaredMethod("dequantizeToDevice", Tensor.class, Tensor.class,
                org.bytedeco.pytorch.llm.quantization.GroupQuantizer.Scheme.class,
                int.class, int.class, int.class, int.class,
                org.bytedeco.pytorch.Device.class, torch.ScalarType.class);
        neu.setAccessible(true);
        Tensor out = (Tensor) neu.invoke(null, q, s,
                org.bytedeco.pytorch.llm.quantization.GroupQuantizer.Scheme.INT8,
                rows, cols, nGroups, g,
                new org.bytedeco.pytorch.Device(torch.kCPU()), torch.kBFloat16());

        float[] got = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(
                out.to(torch.kFloat()).contiguous());

        System.out.println("  新路径结果:");
        for (float v : got) System.out.printf("%8.4f ", v);
        System.out.println();

        // ---- 差异 ----
        System.out.println("  差异:");
        int bad = 0;
        for (int i = 0; i < Math.min(ref.length, got.length); i++) {
            float d = Math.abs(ref[i] - got[i]);
            if (d > 1e-6f) {
                bad++;
                System.out.printf("    [%d] 期望 %.5f 实际 %.5f  差 %.5f%n",
                        i, ref[i], got[i], d);
            }
        }
        System.out.printf("  不一致元素: %d / %d%n", bad, Math.min(ref.length, got.length));

        // ---- 逐环节检查 ----
        System.out.println();
        System.out.println("  [检查 1] fp32 阶段（writeChunkAsDtype 之前）");
        // 手动复刻新路径的 fp32 计算
        float[] buf = new float[rows * cols];
        org.bytedeco.javacpp.BytePointer qp = q.to(torch.kByte()).cpu().data_ptr_byte();
        org.bytedeco.javacpp.FloatPointer sp = s.to(torch.kFloat()).cpu().data_ptr_float();
        for (int r = 0; r < rows; r++) {
            for (int gi = 0; gi < nGroups; gi++) {
                int c0 = gi * g, c1 = Math.min(cols, c0 + g);
                float scale = sp.get(r * nGroups + gi);
                for (int c = c0; c < c1; c++) {
                    int b = qp.get(r * cols + c) & 0xff;
                    int sv = (b > 127) ? (b - 256) : b;
                    buf[r * cols + c] = sv * scale;
                }
            }
        }
        boolean fp32Ok = true;
        for (int i = 0; i < ref.length; i++) {
            if (Math.abs(ref[i] - buf[i]) > 1e-6f) {
                fp32Ok = false;
                System.out.printf("    fp32 不一致 [%d]: 旧 %.5f 新 %.5f%n", i, ref[i], buf[i]);
            }
        }
        System.out.println("    fp32 阶段: " + (fp32Ok ? "✓ 一致" : "✗ 不一致"));

        System.out.println();
        System.out.println("  [检查 2] bf16 写入阶段");
        org.bytedeco.javacpp.BytePointer bp =
                new org.bytedeco.javacpp.BytePointer((long) rows * cols * 2);
        Method wc = cls.getDeclaredMethod("writeChunkAsDtype", float[].class, int.class,
                int.class, org.bytedeco.javacpp.BytePointer.class, long.class,
                torch.ScalarType.class);
        wc.setAccessible(true);
        wc.invoke(null, buf, rows, cols, bp, 0L, torch.kBFloat16());
        float[] fromBuf = new float[rows * cols];
        for (int i = 0; i < fromBuf.length; i++) {
            fromBuf[i] = Float.intBitsToFloat((bp.getShort((long) i * 2) & 0xFFFF) << 16);
        }
        boolean bf16Ok = true;
        for (int i = 0; i < ref.length; i++) {
            if (Math.abs(ref[i] - fromBuf[i]) > 1e-3f) {
                bf16Ok = false;
                System.out.printf("    bf16 不一致 [%d]: 期望 %.5f 实际 %.5f%n",
                        i, ref[i], fromBuf[i]);
            }
        }
        System.out.println("    bf16 写入: " + (bf16Ok ? "✓ 一致" : "✗ 不一致"));

        System.out.println();
        System.out.println("  [检查 3] from_blob 读回");
        Tensor fb = torch.from_blob(bp, new long[]{rows, cols},
                new TensorOptions(torch.kBFloat16())).clone();
        float[] viaBlob = org.bytedeco.pytorch.llm.transformers.utils.T.toFloatArray(
                fb.to(torch.kFloat()).contiguous());
        boolean blobOk = true;
        for (int i = 0; i < fromBuf.length; i++) {
            if (Math.abs(fromBuf[i] - viaBlob[i]) > 1e-6f) {
                blobOk = false;
                System.out.printf("    from_blob 不一致 [%d]: 缓冲 %.5f 读回 %.5f%n",
                        i, fromBuf[i], viaBlob[i]);
            }
        }
        System.out.println("    from_blob: " + (blobOk ? "✓ 一致" : "✗ 不一致"));
        if (!blobOk) {
            System.out.println("    ⇒ ★ 根因：from_blob 对 BytePointer + BFloat16 的解释有问题 ★");
        }
    }
}
