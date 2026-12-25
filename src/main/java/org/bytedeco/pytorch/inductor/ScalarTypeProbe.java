/*
 * 探针：常量张量的 scalar_type() 到底返回什么。
 *
 * 症状：生成的常量表里 dtype 全部是 0（= at::kByte / uint8），
 * 运行期报 "Failed to create function state object for: rms_norm_uchar"。
 *
 * 怀疑：JavaCPP 的 ScalarType 枚举与 libtorch 的 ScalarType 数值不一致
 *       —— BFloat16 在两边 ordinal 不同，或者枚举比较用了 ==。
 */
package org.bytedeco.pytorch.inductor;

import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

public final class ScalarTypeProbe {

    public static void main(String[] args) {
        System.out.println("=== JavaCPP torch.ScalarType 枚举对照 ===");
        for (torch.ScalarType st : torch.ScalarType.values()) {
            System.out.printf("  %-18s ordinal=%d%n", st.name(), (int) st.ordinal());
        }
        System.out.println();
        System.out.println("=== 实测张量的 scalar_type() ===");
        Tensor bf = torch.zeros(new long[]{4}, new org.bytedeco.pytorch.TensorOptions(torch.kBFloat16()));
        Tensor f32 = torch.zeros(new long[]{4}, new org.bytedeco.pytorch.TensorOptions(torch.kFloat()));
        Tensor f16 = torch.zeros(new long[]{4}, new org.bytedeco.pytorch.TensorOptions(torch.kHalf()));
        Tensor i64 = torch.zeros(new long[]{4}, new org.bytedeco.pytorch.TensorOptions(torch.kLong()));
        Tensor b = torch.zeros(new long[]{4}, new org.bytedeco.pytorch.TensorOptions(torch.kBool()));
        for (Tensor t : new Tensor[]{bf, f32, f16, i64, b}) {
            torch.ScalarType st = t.scalar_type();
            System.out.printf("  期望=%-10s 实测=%-18s ordinal=%d  ==BFloat16? %s%n",
                    t.scalar_type().name(), st.name(), (int) st.ordinal(),
                    st == torch.ScalarType.BFloat16);
        }
        System.out.println();
        System.out.println("=== intern() 后 ===");
        for (Tensor t : new Tensor[]{bf, f32, f16, i64, b}) {
            torch.ScalarType st = t.scalar_type().intern();
            System.out.printf("  %-12s intern=%-12s ordinal=%d%n",
                    t.scalar_type().name(), st.name(), (int) st.ordinal());
        }
    }
}
