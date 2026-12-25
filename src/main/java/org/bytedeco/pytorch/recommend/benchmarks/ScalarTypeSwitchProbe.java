/*
 * 验证 ScalarType 枚举 switch 的行为：
 * input_ids 是 Long 张量，但 writeTensorBytes 的 switch 落到了 default(Float) 分支。
 *
 * <p>本探针打印：
 *   1. Long 张量的 scalar_type() 到底是哪个枚举值；
 *   2. switch 的各个分支分别能否命中；
 *   3. enum.ordinal() 与 $SwitchMap 是否一致（枚举顺序错位会静默走 default）。</p>
 */
package org.bytedeco.pytorch.recommend.benchmarks;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorOptions;
import org.bytedeco.pytorch.ScalarTypeOptional;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch.ScalarType;

public class ScalarTypeSwitchProbe {

    static String branchOf(ScalarType st) {
        switch (st) {
            case Long: return "Long";
            case Int: return "Int";
            case Double: return "Double";
            case Float: return "Float";
            default: return "default";
        }
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== ScalarType switch 行为探针 ===");
        System.out.println("枚举常量顺序（ordinal / name）：");
        ScalarType[] all = ScalarType.values();
        for (ScalarType s : all) {
            if (s.ordinal() < 10) {
                System.out.println("  ordinal=" + s.ordinal() + "  " + s.name()
                        + "  -> switch 分支 = " + branchOf(s));
            }
        }

        System.out.println("\n-- Long 张量 --");
        Tensor tLong = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                new long[]{1L, 2L, 3L}, new long[]{1, 3});
        ScalarType st = tLong.scalar_type();
        System.out.println("  scalar_type() = " + st + "  ordinal=" + st.ordinal());
        System.out.println("  == ScalarType.Long ? " + (st == ScalarType.Long));
        System.out.println("  switch 分支 = " + branchOf(st));

        System.out.println("\n-- Float 张量 --");
        Tensor tFloat = org.bytedeco.pytorch.recommend.TensorHelpers.tensor(
                new float[]{1f, 2f, 3f}, new long[]{1, 3});
        ScalarType sf = tFloat.scalar_type();
        System.out.println("  scalar_type() = " + sf + "  ordinal=" + sf.ordinal());
        System.out.println("  switch 分支 = " + branchOf(sf));

        System.out.println("\n-- 经 .cpu() 之后再测（模拟 writeTensorBytes 的路径）--");
        Tensor c = tLong.contiguous().cpu();
        ScalarType sc = c.scalar_type();
        System.out.println("  scalar_type() = " + sc + "  ordinal=" + sc.ordinal());
        System.out.println("  switch 分支 = " + branchOf(sc));
    }
}
