/*
 * 验证「torch.tensor(float[]) 造出来的张量，其数据是否独立拥有内存」。
 *
 * <p>现象：TorchScript 图里的常量张量，前 16 字节被清零（idx 1/2/3 变成 0），
 * 其余部分完好 —— 这是典型的 <b>free() 把 freelist 指针写进块首</b> 的
 * use-after-free 指纹。</p>
 *
 * <p>本探针：
 *   1. 造一个张量，读前 8 个元素；
 *   2. 大量分配 / 释放张量（逼内存复用）；
 *   3. 再读一次，看数据是否被改写。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

public class TensorOwnershipProbe {

    static void dump(String tag, Tensor t) {
        float[] v = new float[8];
        t.data_ptr_float().get(v);
        StringBuilder sb = new StringBuilder();
        for (float f : v) sb.append(String.format("%.6f ", f));
        System.out.println("  " + tag + " -> " + sb);
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== 张量内存所有权探针 ===");
        float[] data = new float[4096];
        for (int i = 0; i < data.length; i++) data[i] = (float) (Math.sin(i * 0.017) * 0.2);

        TensorOptions opts = new TensorOptions()
                .dtype(new ScalarTypeOptional(ScalarType.Float));

        System.out.println("-- 路径 A：torch.tensor(float[], options) --");
        Tensor a = torch.tensor(data, opts);
        dump("刚创建      ", a);
        // 制造内存压力，逼释放过的块被复用
        java.util.List<Tensor> junk = new java.util.ArrayList<>();
        for (int i = 0; i < 4000; i++) {
            junk.add(torch.tensor(new float[4096], opts));
        }
        for (int i = 0; i < 2000; i++) junk.remove(junk.size() - 1);
        dump("内存压力后  ", a);
        System.out.println("  tensor 是否被改写 = " + (a.data_ptr_float().get(0) != data[0]));

        System.out.println("\n-- 路径 B：TensorHelpers.tensor(float[], shape) --");
        Tensor b = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(data, new long[]{64, 64});
        dump("刚创建      ", b);
        java.util.List<Tensor> junk2 = new java.util.ArrayList<>();
        for (int i = 0; i < 4000; i++) {
            junk2.add(org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                    new float[4096], new long[]{64, 64}));
        }
        for (int i = 0; i < 2000; i++) junk2.remove(junk2.size() - 1);
        dump("内存压力后  ", b);

        System.out.println("\n-- 路径 C：clone() 之后的张量 --");
        Tensor c = torch.tensor(data, opts).clone();
        dump("刚创建      ", c);
        java.util.List<Tensor> junk3 = new java.util.ArrayList<>();
        for (int i = 0; i < 4000; i++) {
            junk3.add(torch.tensor(new float[4096], opts));
        }
        for (int i = 0; i < 2000; i++) junk3.remove(junk3.size() - 1);
        dump("内存压力后  ", c);

        System.out.println("\n原始 Java 数组前 8 个元素：");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 8; i++) sb.append(String.format("%.6f ", data[i]));
        System.out.println("  " + sb);
    }
}
