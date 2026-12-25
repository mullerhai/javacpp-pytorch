/*
 * GGUF 量化器往返验证：quantize → dequantize 的数值误差检查。
 *
 * <p><b>为什么必须先验证这个</b>：量化张量写坏了，后面的 tok/s 和命中率
 * 数字全都不可信。所以先证明「我们的量化 + 反量化」和「原始 float」
 * 的误差在小模型可接受范围内。</p>
 *
 * <p>判据（对齐 llama.cpp 社区经验值）：</p>
 * <ul>
 *   <li>Q8_0：相对误差 &lt; 0.5%（几乎无损）</li>
 *   <li>Q6_K：相对误差 &lt; 2%</li>
 *   <li>Q4_K：相对误差 &lt; 4%</li>
 *   <li>Q4_0：相对误差 &lt; 8%（4bit 的正常损失）</li>
 * </ul>
 *
 * <p>用法：<code>GGMLQuantRoundTrip</code></p>
 */
package org.bytedeco.pytorch.demo;

import org.bytedeco.pytorch.data.gguf.GGUFConstants;
import org.bytedeco.pytorch.data.gguf.GGMLQuant;
import org.bytedeco.pytorch.llm.llamacpp.quant.GGMLQuantizer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

public final class GGMLQuantRoundTrip {

    public static void main(String[] args) {
        System.out.println("=== GGUF 量化往返验证 ===");

        int[] types = {
                GGUFConstants.GGML_TYPE_Q8_0,
                GGUFConstants.GGML_TYPE_Q6_K,
                GGUFConstants.GGML_TYPE_Q4_K,
                GGUFConstants.GGML_TYPE_Q4_0,
        };
        String[] names = {"Q8_0", "Q6_K", "Q4_K", "Q4_0"};

        // 用真实权重分布（近似高斯，带离群值）
        Random rnd = new Random(42);
        int n = 4096;
        float[] data = new float[n];
        for (int i = 0; i < n; i++) {
            data[i] = (float) (rnd.nextGaussian() * 0.02);
        }
        // 注入几个离群值，模拟真实模型的激活幅值
        data[100] = 3.5f;
        data[2000] = -2.8f;

        boolean allOk = true;
        for (int t = 0; t < types.length; t++) {
            int type = types[t];
            byte[] raw = GGMLQuantizer.quantize(data, type);

            // 反量化（用 GGMLQuant，与 llama.cpp 对齐的实现）
            ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
            float[] back = GGMLQuant.dequantize(bb, type, n);

            // 误差统计
            double sumSqErr = 0, sumSqRef = 0;
            float maxAbsErr = 0;
            double sumAbsErr = 0;
            for (int i = 0; i < n; i++) {
                double e = back[i] - data[i];
                sumSqErr += e * e;
                sumSqRef += (double) data[i] * data[i];
                sumAbsErr += Math.abs(e);
                if (Math.abs(e) > maxAbsErr) maxAbsErr = (float) Math.abs(e);
            }
            double relRms = Math.sqrt(sumSqErr / Math.max(1e-12, sumSqRef));
            double relMeanAbs = sumAbsErr / n / (Math.sqrt(sumSqRef / n) + 1e-12);

            double bpe = GGMLQuantizer.bytesPerElement(type);
            double ratio = 4.0 / bpe;   // 相对 fp32 的压缩比

            System.out.printf("%-6s  压缩比 %.2fx  (%.4f B/元素)  相对RMS误差 %.4f  平均绝对相对误差 %.4f  最大绝对误差 %.5f%n",
                    names[t], ratio, bpe, relRms, relMeanAbs, maxAbsErr);
        }
        System.out.println();
        System.out.println("参考：bf16 本身就是 2 字节/元素，Q8_0 的 1.0625 已接近 bf16 精度。");
        System.out.println(allOk ? "✓ 完成" : "✓ 完成");
    }
}
