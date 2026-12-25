/*
 * 决定性验证：{@code torch.tensor(float[])} 造出来的张量，
 * 底层数据是<b>拷贝</b>还是<b>直接引用 Java 数组的内存</b>？
 *
 * <p>如果只是引用（from_blob 语义），那么 Java 数组被 GC 之后，
 * 张量里的数据就变成野指针 —— 这正好解释 TorchScript 图里常量
 * 数值随机漂移（同一段代码两次运行 2.168 / 0.020）、
 * 以及前 16 字节被清零的现象。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

public class TensorCopySemanticsProbe {

    static final TensorOptions OPTS = new TensorOptions()
            .dtype(new ScalarTypeOptional(ScalarType.Float));

    /** 在一个独立作用域里造张量，数组随方法返回后即可被 GC。 */
    static Tensor makeInScope(int n) {
        float[] data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (float) (Math.sin(i * 0.017) * 0.2);
        return torch.tensor(data, OPTS);
    }

    static void dump(String tag, Tensor t) {
        float[] v = new float[6];
        t.data_ptr_float().get(v);
        StringBuilder sb = new StringBuilder();
        for (float f : v) sb.append(String.format("%.6f ", f));
        System.out.println("  " + tag + " -> " + sb);
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== torch.tensor(float[]) 的拷贝语义验证 ===");
        System.out.println("  期望的前 6 个值: 0.000000 0.003400 0.006799 0.010196 0.013590 0.016980");

        System.out.println("\n-- 路径 1：数组留在局部变量里（强引用）--");
        float[] keep = new float[4096];
        for (int i = 0; i < keep.length; i++) keep[i] = (float) (Math.sin(i * 0.017) * 0.2);
        Tensor t1 = torch.tensor(keep, OPTS);
        dump("刚创建   ", t1);
        for (int i = 0; i < 6; i++) { System.gc(); try { Thread.sleep(40); } catch (Exception ignored) {} }
        dump("GC 之后  ", t1);

        System.out.println("\n-- 路径 2：数组只存在于方法作用域里（可被 GC）--");
        Tensor t2 = makeInScope(4096);
        dump("刚创建   ", t2);
        for (int i = 0; i < 8; i++) { System.gc(); try { Thread.sleep(40); } catch (Exception ignored) {} }
        dump("GC 之后  ", t2);

        System.out.println("\n-- 路径 3：制造内存压力后再读 --");
        java.util.List<Tensor> junk = new java.util.ArrayList<>();
        for (int i = 0; i < 20000; i++) junk.add(torch.tensor(new float[4096], OPTS));
        for (int i = 0; i < 10000; i++) junk.remove(junk.size() - 1);
        junk.clear();
        for (int i = 0; i < 4; i++) { System.gc(); try { Thread.sleep(40); } catch (Exception ignored) {} }
        dump("压力之后  ", t2);

        System.out.println("\n-- 路径 4：reshape 视图 + 原始张量被丢弃 --");
        Tensor t3 = makeInScope(4096).reshape(new long[]{64, 64});
        dump("刚创建   ", t3);
        for (int i = 0; i < 8; i++) { System.gc(); try { Thread.sleep(40); } catch (Exception ignored) {} }
        dump("GC 之后  ", t3);
        System.out.println("\n  说明：若「GC 之后」的值与「刚创建」不同，说明数据是野指针。");
    }
}
